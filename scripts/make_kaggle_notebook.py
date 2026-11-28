#!/usr/bin/env python3
"""Generate notebooks/kvcachex_kaggle.ipynb: GPU validation + benchmark of the Candle integration on a
free Kaggle GPU notebook (CUDA). Standard library only.

  python3 scripts/make_kaggle_notebook.py                       # committed notebook (clones REF)
  python3 scripts/make_kaggle_notebook.py --ref <sha> --patch p.diff --out run.ipynb
      # run variant: clone <sha>, then apply an embedded patch (used to validate uncommitted work)
"""
import argparse
import base64
import gzip
import hashlib
import json
import pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="main")
ap.add_argument("--patch", default=None)
ap.add_argument("--out", default="notebooks/kvcachex_kaggle.ipynb")
a = ap.parse_args()

patch_b64, patch_sha = "", ""
if a.patch:
    raw = pathlib.Path(a.patch).read_bytes()
    patch_sha = hashlib.sha256(raw).hexdigest()
    patch_b64 = base64.b64encode(gzip.compress(raw, 9, mtime=0)).decode()

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(True)})


md("""
# KVCacheX + Candle on a Kaggle GPU

Runs Candle's llama2.c model (`stories15M`, f32) on **CUDA** with its K/V in KVCacheX device storage, checks it
against Candle's native CUDA cache and the CPU reference, and benchmarks native vs KVCacheX on the same GPU.

Settings: **Accelerator: GPU** (T4 or P100), **Internet: on** (rustup, crates.io, GitHub, Hugging Face).
Uses no secrets, no Drive, no datasets, no background workers. Run all cells top to bottom; every cell fails
loudly on error. Results are printed at the end (and written under `/kaggle/working/kvx_out`).
""")

code(r'''
import base64, datetime, gzip, hashlib, io, json, os, pathlib, platform, re, shutil, subprocess, sys, tarfile, time

WORK = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").exists() else pathlib.Path.cwd()
SRC = WORK / "kvcachex"
OUT = WORK / "kvx_out"
LOGS = OUT / "logs"
LOGS.mkdir(parents=True, exist_ok=True)
os.environ["PATH"] = f"{pathlib.Path.home() / '.cargo' / 'bin'}:/usr/local/cuda/bin:{os.environ['PATH']}"
os.environ["CARGO_TERM_COLOR"] = "never"
RUN = {"started_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
       "python": platform.python_version(), "os": platform.platform(), "env": {}, "checks": []}
TEST_RE = re.compile(r"test result: (ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored")

def test_counts(out):
    rows = TEST_RE.findall(out)
    return {"suites": len(rows), "passed": sum(int(r[1]) for r in rows),
            "failed": sum(int(r[2]) for r in rows), "ignored": sum(int(r[3]) for r in rows)}

def sh(cmd, name=None, cwd=None, check=True, tail=20, env=None):
    name = name or cmd
    t0 = time.time()
    p = subprocess.run(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                       env={**os.environ, **(env or {})})
    secs = round(time.time() - t0, 1)
    log = LOGS / (re.sub(r"[^A-Za-z0-9_.-]+", "_", name)[:60] + ".log")
    log.write_text(f"$ {cmd}\n{p.stdout}\n[exit {p.returncode}]\n")
    lines = p.stdout.rstrip().splitlines()
    print(f"$ {cmd}\n" + ("\n".join(lines[-tail:]) if tail else "") + f"\n[{name}] exit {p.returncode} in {secs}s\n")
    RUN["checks"].append({"name": name, "cmd": cmd, "rc": p.returncode, "seconds": secs, "tests": test_counts(p.stdout)})
    if check and p.returncode != 0:
        raise RuntimeError(f"{name} failed (exit {p.returncode}); see {log}")
    return p.stdout
print("work dir", WORK)
''')

md("## 1. Minimal GPU capability check (cheap; stop here if it fails)")
code(r'''
gpu = {}
if shutil.which("nvidia-smi") is None:
    raise RuntimeError("No nvidia-smi: this session has no GPU. Settings > Accelerator > GPU, then restart.")
full = sh("nvidia-smi", "nvidia-smi", tail=15)
m = re.search(r"Driver Version:\s*([\d.]+).*CUDA Version:\s*([\d.]+)", full)
gpu["driver"], gpu["driver_cuda"] = (m.group(1), m.group(2)) if m else (None, None)
q = sh("nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader", "gpu query", tail=4)
gpu["devices"] = [l.strip() for l in q.splitlines() if "," in l]
gpu["compute_cap"] = gpu["devices"][0].split(",")[-1].strip().replace(".", "") if gpu["devices"] else None
nv = sh("nvcc --version", "nvcc", check=False, tail=2)
m = re.search(r"release ([\d.]+)", nv)
gpu["nvcc"] = m.group(1) if m else None
net = sh("curl -sSfI https://github.com -o /dev/null && curl -sSf https://index.crates.io/config.json -o /dev/null && echo NET_OK",
         "internet check", check=False, tail=2)
gpu["internet"] = "NET_OK" in net
sh("nproc; free -g | head -2; df -h /kaggle/working | tail -1", "host", check=False, tail=4)
RUN["env"]["gpu"] = gpu
print(json.dumps(gpu, indent=2))
if not gpu["devices"]:
    raise RuntimeError("nvidia-smi lists no GPU")
if not gpu["nvcc"]:
    raise RuntimeError("nvcc not found: Candle's CUDA kernels cannot be built in this image")
if not gpu["internet"]:
    raise RuntimeError("No internet: Settings > Internet on (may need a phone-verified Kaggle account)")
print("GPU capability check passed")
''')

md("## 2. Source (public repository; optional embedded patch for uncommitted work)")
code(f'''
REPO_URL = "https://github.com/SJ-Hariharan/KVCacheX.git"
REF = {json.dumps(a.ref)}
PATCH_SHA256 = {json.dumps(patch_sha)}
PATCH_B64 = {json.dumps(patch_b64)}
''' + r'''
if not (SRC / ".git").exists():
    sh(f"git clone --quiet {REPO_URL} {SRC}", "git clone", tail=3)
sh(f"git checkout --quiet {REF}", "git checkout", cwd=SRC, tail=3)
RUN["source"] = {"repo": REPO_URL, "ref": REF, "commit": sh("git rev-parse HEAD", "rev-parse", cwd=SRC, tail=1).strip()}
if PATCH_B64:
    raw = gzip.decompress(base64.b64decode(PATCH_B64))
    assert hashlib.sha256(raw).hexdigest() == PATCH_SHA256, "embedded patch corrupted"
    (WORK / "work.patch").write_bytes(raw)
    # Idempotent: a re-run of this cell finds the patch already applied and only verifies it.
    applied = subprocess.run(f"git apply --reverse --check {WORK / 'work.patch'}", shell=True, cwd=SRC,
                             capture_output=True).returncode == 0
    if not applied:
        sh(f"git apply --whitespace=nowarn {WORK / 'work.patch'}", "git apply patch", cwd=SRC, tail=3)
    sh(f"git apply --reverse --check {WORK / 'work.patch'}", "verify patch fully applied", cwd=SRC, tail=3)
    RUN["source"]["patch_sha256"] = PATCH_SHA256
# Fingerprint of the code actually built: the diff of crates/, integrations/ and scripts/ against
# REF, new files included. Compare with the same command in a local checkout of the tested tree.
RUN["source"]["code_diff_sha256"] = sh("git add -A -N . && git diff HEAD -- crates integrations scripts | sha256sum",
                                       "code diff sha256", cwd=SRC, tail=2).split()[0]
sh("git status --short | head -30", "git status", cwd=SRC, tail=30)
print(json.dumps(RUN["source"], indent=2))
''')

md("## 3. Rust toolchain (pinned by rust-toolchain.toml) and model files")
code(r'''
if shutil.which("rustup") is None:
    sh("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o /tmp/rustup-init.sh && "
       "sh /tmp/rustup-init.sh -y --profile minimal --default-toolchain none", "install rustup", tail=3)
sh("rustup toolchain install || rustup show", "pinned toolchain", cwd=SRC, tail=4)
RUN["env"]["rustc"] = sh("rustc --version", "rustc", cwd=SRC, tail=1).strip()
sh("./scripts/fetch_tiny_models.sh", "fetch models", cwd=SRC, tail=4)
''')

md("""
## 4. CUDA library paths, then build (Candle CUDA kernels compile here; this takes a while)

Candle links `libcuda` at build time and loads `libcuda.so.1` at run time; Kaggle's image puts neither on the
default search paths. The link step needs a directory with an unversioned `libcuda.so` (the toolkit's
forward-compat or stub library is enough, since only symbols are resolved). At run time the **host driver's**
library must win (`/usr/local/nvidia/lib64` on Kaggle): loading the compat library against a different
driver fails. The paths found are recorded in the run record.
""")
code(r'''
def first_dir_with(name, dirs):
    return next((d for d in dirs if (pathlib.Path(d) / name).exists()), None)

link_dir = first_dir_with("libcuda.so", ["/usr/local/cuda/compat", "/usr/local/cuda/lib64/stubs",
                                         "/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu"])
driver_dir = first_dir_with("libcuda.so.1", ["/usr/local/nvidia/lib64", "/usr/lib/x86_64-linux-gnu",
                                             "/usr/lib64"])
if link_dir is None or driver_dir is None:
    raise RuntimeError(f"libcuda not found (link: {link_dir}, driver: {driver_dir}); "
                       "run `find / -name 'libcuda.so*' 2>/dev/null` and adjust the candidate lists")
def prepend(var, d):
    parts = [p for p in os.environ.get(var, "").split(":") if p and p != d]
    os.environ[var] = ":".join([d] + parts)
prepend("LIBRARY_PATH", link_dir)          # linker search path only; not used at run time
prepend("LD_LIBRARY_PATH", driver_dir)     # host driver first, so it beats any compat copy
RUN["env"]["cuda_paths"] = {"link_libcuda_dir": link_dir, "runtime_libcuda_dir": driver_dir,
                            "LIBRARY_PATH": os.environ["LIBRARY_PATH"], "LD_LIBRARY_PATH": os.environ["LD_LIBRARY_PATH"]}
print(json.dumps(RUN["env"]["cuda_paths"], indent=2))

BUILD_ENV = {"CUDA_COMPUTE_CAP": gpu["compute_cap"] or ""}
INT = SRC / "integrations" / "candle"
sh("cargo build --locked --release --features cuda --bin kvx-candle", "build kvx-candle (cuda)", cwd=INT, tail=15, env=BUILD_ENV)
sh("cargo test --locked --release --features cuda --no-run", "build tests (cuda)", cwd=INT, tail=8, env=BUILD_ENV)
resolved = sh("ldd target/release/kvx-candle | grep -i -E 'libcuda|not found' || true", "ldd libcuda", cwd=INT, tail=6)
if "not found" in resolved or driver_dir not in resolved:
    raise RuntimeError(f"kvx-candle does not resolve libcuda from the host driver dir {driver_dir}:\n{resolved}")
''')

md("## 5. Correctness on the GPU")
code(r'''
RUN["gpu_validated"] = False
st = sh("cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1",
        "kvcachex storage gpu tests", cwd=SRC, tail=8)
cpu = sh("cargo test --locked --release", "integration cpu tests", cwd=INT, tail=6)
g = sh("cargo test --locked --release --features cuda --test gpu -- --test-threads=1 --nocapture",
       "integration gpu tests", cwd=INT, tail=20, env=BUILD_ENV)
gr = sh("cargo test --locked --release --features cuda --test gpu -- --ignored --test-threads=1 --nocapture",
        "integration gpu real-model test", cwd=INT, tail=12, env=BUILD_ENV)
counts = {k: test_counts(v) for k, v in [("storage", st), ("integration_cpu", cpu), ("integration_gpu", g), ("integration_gpu_real", gr)]}
RUN["tests"] = counts
RUN["logit_diffs"] = re.findall(r"max \|logit diff\|.*", g + gr)
print(json.dumps(counts, indent=2)); print("\n".join(RUN["logit_diffs"]))
assert counts["integration_gpu"]["passed"] >= 3 and counts["integration_gpu"]["failed"] == 0
assert counts["integration_gpu_real"]["passed"] == 1
RUN["gpu_validated"] = True
''')

md("""
## 5b. The GPU validation suite (`scripts/run_gpu_validation.sh --quick`)

The same correctness suite a local GPU machine runs (GPU_VALIDATION.md): CUDA storage, the standalone
paged-attention kernel tests against the CPU reference, the Candle integration and the real model. It writes a
new run directory under `/kaggle/working/gpu-validation/`. Kaggle is a secondary environment: a pass here is a
compatibility check, not the primary benchmark. On "T4 x2" sessions only device 0 is used; each GPU is listed
separately in `environment.json`.
""")
code(r'''
# NVRTC (libnvrtc) for the standalone kernel tests: after the host driver dir, so the driver still wins.
for d in ["/usr/local/cuda/lib64", "/usr/local/cuda/targets/x86_64-linux/lib"]:
    if pathlib.Path(d).is_dir() and d not in os.environ["LD_LIBRARY_PATH"].split(":"):
        os.environ["LD_LIBRARY_PATH"] += ":" + d
VAL_OUT = pathlib.Path("/kaggle/working/gpu-validation")
flags = "--quick --out " + str(VAL_OUT) + (" --allow-dirty" if PATCH_B64 else "")
v = sh(f"./scripts/run_gpu_validation.sh {flags}", "gpu validation suite", cwd=SRC, check=False, tail=25, env=BUILD_ENV)
RUN["validation_suite"] = {"status_line": next((l for l in v.splitlines() if l.startswith("STATUS:")), None),
                           "run_dirs": sorted(str(p) for p in VAL_OUT.glob("*"))}
print(json.dumps(RUN["validation_suite"], indent=2))
''')

md("## 6. Benchmark: native CUDA cache vs KVCacheX on the same GPU (and the same VM's CPU for context)")
code(r'''
BIN = INT / "target" / "release" / "kvx-candle"
RES = OUT / "results"
for sub in ["cuda/raw", "cuda-gather/raw", "cpu/raw"]:
    (RES / sub).mkdir(parents=True, exist_ok=True)
env = {"KVX_HW": f"{gpu['devices'][0]}; host {platform.processor() or platform.machine()} x{os.cpu_count()}",
       "KVX_RUSTC": RUN["env"]["rustc"], "RAYON_NUM_THREADS": str(os.cpu_count())}
# KVCacheX's CUDA engine with paged attention (the default) and, for comparison, with the dense
# gather path (`--attention gather`); the native arm runs in both, under identical settings.
for att, sub in [("paged", "cuda"), ("gather", "cuda-gather")]:
    for wl in ["shared-prefix", "unique"]:
        for c in [1, 4]:
            sh(f"{BIN} bench --device cuda --attention {att} --workload {wl} --concurrency {c} --requests 16 --gen 48 "
               f"--warmup 1 --reps 5 --json {RES}/{sub}/raw/{wl}_c{c}.json", f"bench {sub} {wl} c{c}", cwd=INT,
               tail=6, env=env)
for c in [1, 4]:
    sh(f"{BIN} bench --device cpu --workload shared-prefix --concurrency {c} --requests 16 --gen 48 --warmup 1 --reps 5 "
       f"--json {RES}/cpu/raw/shared-prefix_c{c}.json", f"bench cpu shared-prefix c{c}", cwd=INT, tail=6, env=env)
sh(f"python3 scripts/candle_report.py {RES}/cuda", "report cuda", cwd=SRC, tail=2)
sh(f"python3 scripts/candle_report.py {RES}/cuda-gather", "report cuda-gather", cwd=SRC, tail=2)
sh(f"python3 scripts/candle_report.py {RES}/cpu", "report cpu", cwd=SRC, tail=2)
''')

md("## 7. Run record and export")
code(r'''
RUN["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
(OUT / "kaggle_run.json").write_text(json.dumps(RUN, indent=2))
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as t:
    t.add(OUT, arcname="kvx_out")
    if VAL_OUT.exists():
        t.add(VAL_OUT, arcname="kvx_out/gpu-validation")
data = buf.getvalue()
print("EXPORT sha256", hashlib.sha256(data).hexdigest(), "bytes", len(data))
print("EXPORT-BEGIN"); print(base64.b64encode(data).decode()); print("EXPORT-END")
''')

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
pathlib.Path(a.out).write_text(json.dumps(nb, indent=1) + "\n")
print(f"wrote {a.out} ({len(cells)} cells; ref {a.ref}; patch {patch_sha[:12] or 'none'})")
