#!/usr/bin/env python3
"""Optimised dense-attention baseline for Benchmark B (kvx-attn-bench), on the same GPU.

Times torch.nn.functional.scaled_dot_product_attention (PyTorch picks its fastest available
backend: FlashAttention, memory-efficient or math) for single-query decode and 16-query chunks
at the shapes kvx-attn-bench uses, with CUDA events around `iters` back-to-back calls, median
and quartiles over rounds. K/V are dense and contiguous (the best case for the library kernel):
the comparison says how far the KVCacheX paged kernels are from an optimised dense kernel,
not how a paged library kernel would do.

  python3 scripts/attn_baseline_torch.py --json results/gpu-validation/<run>/attn_baseline_torch.json

Needs a CUDA build of PyTorch. Writes nothing if no CUDA device is present (exit 2).
"""
import argparse
import json
import os
import statistics
import sys


def shapes(quick):
    lens = [128, 1024, 4096, 12288] if quick else [128, 512, 1024, 2048, 4096, 8192, 12288, 32768]
    heads = [(32, 8)] if quick else [(32, 32), (32, 8), (32, 1)]
    dims = [128] if quick else [64, 128]
    out = [(h, kv, d, L, 1) for (h, kv) in heads for d in dims for L in lens]
    for h, kv in [(15, 5), (32, 8)]:
        for L in ([513, 1985] if quick else [513, 1025, 1985, 4096, 8192, 16384]):
            out.append((h, kv, 64, L, 1))
    for L in ([1024] if quick else [512, 2048]):
        out.append((32, 8, 128, L, 16))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--dtypes", default="float32,float16")
    ap.add_argument("--json")
    a = ap.parse_args()
    import torch
    import torch.nn.functional as F

    if not torch.cuda.is_available():
        print("no CUDA device: nothing measured", file=sys.stderr)
        return 2
    if a.json and os.path.exists(a.json):
        print(f"{a.json} exists; refusing to overwrite", file=sys.stderr)
        return 1
    dev = torch.device("cuda")
    rows = []
    for (h, kv, d, L, n) in shapes(a.quick):
        for dt in a.dtypes.split(","):
            dtype = getattr(torch, dt)
            g = torch.Generator(device=dev).manual_seed(L * 131 + h)
            q = torch.randn(1, h, n, d, device=dev, dtype=dtype, generator=g)
            k = torch.randn(1, kv, L, d, device=dev, dtype=dtype, generator=g)
            v = torch.randn(1, kv, L, d, device=dev, dtype=dtype, generator=g)
            # Causal for the last n positions of a length-L context: an explicit bottom-right mask
            # (is_causal in SDPA is top-left aligned). Decode (n == 1) needs no mask.
            mask = None
            if n > 1:
                i = torch.arange(n, device=dev)[:, None] + (L - n)
                t = torch.arange(L, device=dev)[None, :]
                mask = (t <= i)

            def call():
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=(kv != h))

            for _ in range(a.warmup):
                call()
            times = []
            for _ in range(a.rounds):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(a.iters):
                    call()
                e.record()
                torch.cuda.synchronize()
                times.append(s.elapsed_time(e) * 1e3 / a.iters)
            times.sort()
            q1 = times[len(times) // 4]
            q3 = times[(3 * len(times)) // 4]
            med = statistics.median(times)
            rows.append(dict(n_heads=h, kv_heads=kv, head_dim=d, positions=L, queries=n, dtype=dt,
                             median_us=med, q1_us=q1, q3_us=q3, per_round_us=times))
            print(f"{h}/{kv} d{d} L{L} n{n} {dt}: {med:.2f} µs (IQR {q3 - q1:.2f})", file=sys.stderr)
    report = dict(kind="dense SDPA baseline for Benchmark B", torch=torch.__version__,
                  cuda=torch.version.cuda, device=torch.cuda.get_device_name(0),
                  capability=".".join(map(str, torch.cuda.get_device_capability(0))),
                  timing="CUDA events around iters back-to-back calls; median and quartiles over rounds",
                  rounds=a.rounds, iters=a.iters, warmup=a.warmup, results=rows)
    if a.json:
        os.makedirs(os.path.dirname(a.json) or ".", exist_ok=True)
        with open(a.json, "w") as f:
            json.dump(report, f, indent=1)
        print(f"wrote {a.json}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
