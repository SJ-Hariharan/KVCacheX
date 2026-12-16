#!/usr/bin/env python3
"""Summarise one GPU validation run directory (Python 3 standard library only).

    python3 scripts/gpu_summary.py RUN_DIR [--mode quick|full]

Reads RUN_DIR/steps.jsonl, logs/, environment.json, bench/*.json, kernel-accuracy.jsonl and
real-model.json (as written by scripts/run_gpu_validation.sh) and writes, without overwriting:

  test-summary.json      machine-readable status of every step and test binary
  benchmark-raw.json     every benchmark JSON of the run, merged (raw samples included)
  benchmark-summary.md   human-readable report: environment, tests, accuracy, benchmarks A/B/C

Exit status 0 if the run passed (or is incomplete only by request), 1 otherwise.
"""

import glob
import json
import os
import re
import sys
from statistics import median


def load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def write_new(path, text):
    if os.path.exists(path):
        sys.exit(f"{path} exists; refusing to overwrite")
    with open(path, "w") as f:
        f.write(text)


def quartiles(xs):
    s = sorted(xs)
    if not s:
        return (float("nan"),) * 3

    def q(p):
        x = p * (len(s) - 1)
        lo, hi = int(x), min(int(x) + 1, len(s) - 1)
        return s[lo] + (s[hi] - s[lo]) * (x - lo)

    return q(0.25), q(0.5), q(0.75)


def parse_test_log(path):
    """Counts from libtest output: passed/failed/ignored and the names of failing tests."""
    res = {"passed": 0, "failed": 0, "ignored": 0, "binaries": 0, "failing_tests": []}
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return res
    for m in re.finditer(r"test result: \w+\. (\d+) passed; (\d+) failed; (\d+) ignored", text):
        res["binaries"] += 1
        res["passed"] += int(m.group(1))
        res["failed"] += int(m.group(2))
        res["ignored"] += int(m.group(3))
    res["failing_tests"] = sorted(set(re.findall(r"^test (\S+) \.\.\. FAILED", text, re.M)))
    return res


def f(x, nd=1):
    return "n/a" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    run = sys.argv[1]
    mode = sys.argv[sys.argv.index("--mode") + 1] if "--mode" in sys.argv else "quick"
    steps = [json.loads(l) for l in open(os.path.join(run, "steps.jsonl")) if l.strip()]
    env = load(os.path.join(run, "environment.json"), {}) or {}

    problems = []
    for s in steps:
        if s.get("not_run"):
            continue
        if s["kind"] == "test":
            s["tests"] = parse_test_log(os.path.join(run, "logs", s["log"]))
            if s["exit_code"] == 0 and s["tests"]["binaries"] == 0 and s["step"] != "kvx-gpu-info":
                problems.append(f"{s['step']}: exit 0 but no test results found in its log")
            if s["exit_code"] == 0 and s["tests"]["failed"]:
                problems.append(f"{s['step']}: failed tests despite exit 0")
        if s["exit_code"] != 0:
            why = "timed out" if s.get("timed_out") else f"exit {s['exit_code']}"
            problems.append(f"{s['step']}: {why} (logs/{s['log']})")
    # GPU tests that pass with zero tests executed would mean nothing ran on the GPU.
    for name in ["cuda-storage-tests", "kernel-gpu-tests", "candle-cuda-tests"]:
        s = next((x for x in steps if x["step"] == name), None)
        if s and not s.get("not_run") and s["exit_code"] == 0 and s["tests"]["passed"] == 0:
            problems.append(f"{name}: no GPU test passed")

    accuracy = []
    acc_path = os.path.join(run, "kernel-accuracy.jsonl")
    if os.path.exists(acc_path):
        accuracy = [json.loads(l) for l in open(acc_path) if l.strip()]
    acc_by_test = {}
    for a in accuracy:
        t = acc_by_test.setdefault(a["test"], {"cases": 0, "failed": 0, "worst_max_abs": 0.0, "worst_case": None,
                                               "max_positions": 0})
        t["cases"] += 1
        t["failed"] += 0 if a["pass"] else 1
        t["max_positions"] = max(t["max_positions"], a["positions"])
        if a["max_abs"] >= t["worst_max_abs"]:
            t["worst_max_abs"], t["worst_case"] = a["max_abs"], a["case"]
    real_model = load(os.path.join(run, "real-model.json"))

    # Benchmarks.
    bench = {"storage": load(os.path.join(run, "bench", "storage.json")),
             "attention": load(os.path.join(run, "bench", "attention.json")),
             "e2e": {}}
    for p in sorted(glob.glob(os.path.join(run, "bench", "e2e_*.json"))):
        bench["e2e"][os.path.basename(p)[4:-5]] = load(p)
    for name, d in bench["e2e"].items():
        for arm, m in (d or {}).get("summary_median", {}).items():
            if not m.get("outputs_identical_to_native", True):
                problems.append(f"bench e2e {name}: {arm} greedy outputs differ from candle-native")

    not_run = [s for s in steps if s.get("not_run")]
    model_skipped = any(s["step"].startswith(("fetch-models", "candle-cuda-real-model", "bench-e2e")) for s in not_run)
    status = "fail" if problems else ("incomplete" if model_skipped else "pass")
    gpus = env.get("gpus", [])
    sel = next((g for g in gpus if g.get("index") == env.get("selected_device", 0)), gpus[0] if gpus else {})
    summary = {
        "schema": "kvcachex-gpu-validation-summary/1",
        "status": status,
        "mode": mode,
        "problems": problems,
        "commit": (env.get("git") or {}).get("commit"),
        "gpu": sel,
        "gpu_count": env.get("gpu_count"),
        "driver_version": env.get("driver_version"),
        "driver_cuda_version": env.get("driver_cuda_version"),
        "cuda_toolkit_version": env.get("cuda_toolkit_version"),
        "environment_warnings": env.get("warnings", []),
        "steps": steps,
        "kernel_accuracy": acc_by_test,
        "real_model": real_model,
        "benchmarks_present": {k: bool(v) for k, v in bench.items()},
    }
    write_new(os.path.join(run, "test-summary.json"), json.dumps(summary, indent=2) + "\n")
    if any(bench.values()):
        write_new(os.path.join(run, "benchmark-raw.json"), json.dumps(bench, indent=1) + "\n")

    # ---- Markdown report ----
    L = [f"# KVCacheX GPU validation — {sel.get('name', 'unknown GPU')}", ""]
    L += [f"**Status: {status.upper()}** (mode `{mode}`). Commit `{summary['commit']}`.", ""]
    if problems:
        L += ["Problems:", ""] + [f"* {p}" for p in problems] + [""]
    L += ["## Environment", "",
          "| GPU | cc | memory (MiB) | driver | driver CUDA | toolkit (nvcc) |", "|---|---|---:|---|---|---|"]
    for g in gpus:
        L.append(f"| [{g['index']}] {g['name']} | {g['compute_capability']} | {g['memory_total_mib']} | "
                 f"{g['driver_version']} | {env.get('driver_cuda_version')} | {env.get('cuda_toolkit_version')} |")
    L += ["", f"Rust: `{(env.get('rustc') or '').splitlines()[0] if env.get('rustc') else '?'}`; OS: "
          f"`{(env.get('os_release') or {}).get('PRETTY_NAME', env.get('platform'))}`. Each GPU is listed "
          "separately; results below are for the selected device only.", ""]
    for w in env.get("warnings", []):
        L.append(f"* warning: {w}")
    L += ["", "## Steps", "", "| step | kind | exit | time (s) | tests passed / failed / ignored |",
          "|---|---|---:|---:|---|"]
    for s in steps:
        if s.get("not_run"):
            L.append(f"| {s['step']} | {s['kind']} | not run | | {s['not_run']} |")
            continue
        t = s.get("tests")
        tt = f"{t['passed']} / {t['failed']} / {t['ignored']}" if t else ""
        if t and t["failing_tests"]:
            tt += " — failing: " + ", ".join(t["failing_tests"])
        L.append(f"| {s['step']} | {s['kind']} | {s['exit_code']} | {s['seconds']} | {tt} |")
    if acc_by_test:
        L += ["", "## Paged-attention numerical agreement (GPU kernel vs f64 CPU reference)", "",
              "Pass: every element within `atol + rtol·|ref|` (rtol 1e-4; atol 1e-5·max(1, √(L/256))), "
              "no NaN/Inf.", "",
              "| test | cases | failed | longest context | worst max abs err | worst case |", "|---|---:|---:|---:|---:|---|"]
        for name, t in acc_by_test.items():
            L.append(f"| {name} | {t['cases']} | {t['failed']} | {t['max_positions']} | {t['worst_max_abs']:.2e} | {t['worst_case']} |")
    if real_model:
        L += ["", "## Real model (stories15M, f32)", "", "```json", json.dumps(real_model, indent=1), "```"]

    st = bench["storage"]
    if st:
        L += ["", "## Benchmark A — storage transfers (wall clock incl. stream sync)", "",
              f"{st.get('model_geometry')} f32 layout, block size {st.get('block_size')}, {st.get('blocks')} blocks, "
              f"{st.get('rounds')} rounds × {st.get('reps')} reps. Median / IQR of per-round medians.", "",
              "| backend | operation | movement | bytes | median µs | IQR µs | GB/s |", "|---|---|---|---:|---:|---:|---:|"]
        for backend in ["cuda", "cpu"]:
            for o in st.get(backend, []):
                med = o.get("median_of_round_p50_ns", o["latency_ns"]["p50"])
                L.append(f"| {backend} | {o['name']} | {o['direction']} | {o['bytes']} | {f(med / 1e3, 2)} | "
                         f"{f(o.get('iqr_of_round_p50_ns', float('nan')) / 1e3, 2)} | {f(o['bytes'] / med, 2)} |")
    at = bench["attention"]
    if at:
        L += ["", "## Benchmark B — attention kernel (CUDA events)", "",
              "Same kernel, same data; `contiguous` = one block holding the whole context (dense layout). "
              "Ratio > 1 means the paged layout is slower than the dense layout. This isolates paging overhead; "
              "it is **not** a comparison with an optimised dense kernel.", "",
              "| heads/kv | d | L | q | scattered µs (IQR) | sequential µs (IQR) | contiguous µs (IQR) | scattered / contiguous |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
        rows = {}
        for r in at.get("results", []):
            rows.setdefault((r["n_heads"], r["kv_heads"], r["head_dim"], r["positions"], r["queries"]), {})[r["arm"]] = r
        for key, arms in rows.items():
            def cell(a):
                r = arms.get(a)
                return f"{f(r['median_us'], 2)} ({f(r['q3_us'] - r['q1_us'], 2)})" if r else "n/a"
            ratio = (arms["paged_scattered"]["median_us"] / arms["contiguous"]["median_us"]
                     if "paged_scattered" in arms and "contiguous" in arms else None)
            L.append(f"| {key[0]}/{key[1]} | {key[2]} | {key[3]} | {key[4]} | {cell('paged_scattered')} | "
                     f"{cell('paged_sequential')} | {cell('contiguous')} | {f(ratio, 3)} |")
    if bench["e2e"]:
        L += ["", "## Benchmark C — end-to-end Candle integration (stories15M, f32, batch 1 per forward)", "",
              "Closed-loop interleaved workload; median over repetitions (IQR in parentheses). The baseline "
              "`candle-native` is Candle's llama2.c example cache (`Tensor::cat`, unfused attention): a gain here "
              "mostly reflects kernel fusion on a launch-bound 15M model, not paging. Memory columns are "
              "block bookkeeping, not measured device memory.", "",
              "| run | arm | tok/s (IQR) | ITL p50 ms | TTFT p50 ms (queue-incl.) | prompt computed / cached | "
              "KV peak / alloc (MiB) | outputs = native |", "|---|---|---:|---:|---:|---|---|:---:|"]
        for name, d in bench["e2e"].items():
            for arm, m in (d or {}).get("summary_median", {}).items():
                L.append(f"| {name} | {arm} | {f(m['throughput_tok_s'])} ({f(m.get('throughput_tok_s_iqr'))}) | "
                         f"{f(m['itl_p50_ms'], 3)} | {f(m['ttft_queue_incl_p50_ms'], 1)} | "
                         f"{m['computed_prompt_tokens']:.0f} / {m['cached_prompt_tokens']:.0f} | "
                         f"{f(m['peak_kv_in_use_bytes'] / 2**20, 2)} / {f(m['kv_allocated_bytes'] / 2**20, 2)} | "
                         f"{'yes' if m.get('outputs_identical_to_native') else '**NO**'} |")
            nat = (d or {}).get("summary_median", {}).get("candle-native")
            kv = (d or {}).get("summary_median", {}).get("kvcachex")
            if nat and kv:
                L.append(f"| {name} | kvcachex / native tok/s | {kv['throughput_tok_s'] / nat['throughput_tok_s']:.3f}× | | | | | |")
    if mode == "quick":
        L += ["", "_Quick mode: no benchmarks were run (use `--full`)._"]
    L += ["", "Raw data: `benchmark-raw.json`, `bench/`, `kernel-accuracy.jsonl`, `logs/`. One session on one GPU "
          "is one data point; compare across sessions before drawing conclusions."]
    write_new(os.path.join(run, "benchmark-summary.md"), "\n".join(L) + "\n")
    print(f"status: {status}" + (f" ({len(problems)} problem(s))" if problems else ""))
    for p in problems:
        print(f"  - {p}")
    sys.exit(0 if status in ("pass", "incomplete") else 1)


if __name__ == "__main__":
    main()
