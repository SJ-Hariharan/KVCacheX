#!/usr/bin/env python3
"""Record the GPU validation environment as JSON (Python 3 standard library only).

    python3 scripts/gpu_env.py OUT.json [--device N]

Captures GPUs (every device separately), driver, CUDA toolkit / NVRTC, Rust toolchain, OS, the exact
source commit and git state, pinned crate versions and relevant environment variables. Nothing is
uploaded anywhere. Missing tools are recorded as such (null + an error string), never guessed.

Compatibility checks (see GPU_VALIDATION.md, "Driver and toolkit"):
  * the kernel is compiled at run time by NVRTC to PTX, which the driver JIT-compiles. NVIDIA's
    minor-version-compatibility notes say applications that compile device code to PTX need a driver
    at least as new as the toolkit, so the toolkit (nvcc/NVRTC) version must not exceed the CUDA
    version the driver reports (nvidia-smi "CUDA Version");
  * CUDA 12.x needs driver >= 525 (12.0 GA Linux: >= 525.60.13); CUDA 13.x needs driver >= 580;
  * Candle 0.11.1's CUDA build uses cudarc 0.19.10, which accepts toolkits up to 13.4.
"""

import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, cwd=ROOT):
    """(stdout, error) for a command; error is None when it succeeded."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=120)
    except FileNotFoundError:
        return None, f"{cmd[0]}: not found"
    except subprocess.TimeoutExpired:
        return None, f"{' '.join(cmd)}: timed out"
    if p.returncode != 0:
        return p.stdout, f"{' '.join(cmd)}: exit {p.returncode}: {p.stderr.strip()[:500]}"
    return p.stdout, None


def lock_version(lock_path, name):
    try:
        text = open(lock_path).read()
    except OSError:
        return None
    m = re.search(r'\[\[package\]\]\nname = "' + re.escape(name) + r'"\nversion = "([^"]+)"', text)
    return m.group(1) if m else None


def parse_version(s):
    m = re.search(r"(\d+)\.(\d+)", s or "")
    return (int(m.group(1)), int(m.group(2))) if m else None


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: gpu_env.py OUT.json [--device N]")
    out = sys.argv[1]
    device = 0
    if "--device" in sys.argv:
        device = int(sys.argv[sys.argv.index("--device") + 1])
    env = {"schema": "kvcachex-gpu-environment/1", "recorded_utc": datetime.now(timezone.utc).isoformat()}
    warnings, errors = [], []

    # GPUs: one entry per device (a multi-GPU machine is never reported as one big GPU).
    q = "index,name,compute_cap,memory.total,driver_version,pci.bus_id,uuid"
    smi, err = run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"])
    gpus = []
    if err:
        errors.append(err)
    else:
        for line in smi.strip().splitlines():
            f = [x.strip() for x in line.split(",")]
            if len(f) >= 7:
                gpus.append({
                    "index": int(f[0]), "name": f[1], "compute_capability": f[2],
                    "memory_total_mib": int(f[3]) if f[3].isdigit() else f[3],
                    "driver_version": f[4], "pci_bus_id": f[5], "uuid": f[6],
                })
    env["gpus"] = gpus
    env["gpu_count"] = len(gpus)
    env["selected_device"] = device
    full_smi, err = run(["nvidia-smi"])
    env["nvidia_smi"] = full_smi
    m = re.search(r"CUDA Version:\s*([\d.]+)", full_smi or "")
    env["driver_cuda_version"] = m.group(1) if m else None
    env["driver_version"] = gpus[0]["driver_version"] if gpus else None

    nvcc, err = run(["nvcc", "--version"])
    env["nvcc_version_output"] = nvcc
    m = re.search(r"release ([\d.]+)", nvcc or "")
    env["cuda_toolkit_version"] = m.group(1) if m else None
    if err:
        warnings.append("nvcc not found: Candle's CUDA build (integration tests, Benchmark C) needs the CUDA toolkit")
    nvrtc, _ = run(["sh", "-c", "ldconfig -p 2>/dev/null | grep -i libnvrtc || true"])
    env["libnvrtc"] = [l.strip() for l in (nvrtc or "").splitlines() if l.strip()]
    env["cuda_path_candidates"] = [p for p in ["/usr/local/cuda", os.environ.get("CUDA_PATH", ""),
                                               os.environ.get("CUDA_HOME", "")] if p and os.path.isdir(p)]

    # Compatibility checks.
    tk, drv = parse_version(env["cuda_toolkit_version"]), parse_version(env["driver_cuda_version"])
    if tk and drv and tk > drv:
        warnings.append(
            f"CUDA toolkit {env['cuda_toolkit_version']} is newer than the driver's CUDA {env['driver_cuda_version']}: "
            "PTX produced by this NVRTC may fail to load (upgrade the driver or use an older toolkit)")
    dv = parse_version(env["driver_version"])
    if tk and dv:
        need = 580 if tk[0] >= 13 else 525 if tk[0] == 12 else None
        if need and dv[0] < need:
            warnings.append(f"driver {env['driver_version']} is below NVIDIA's minimum ({need}) for CUDA {tk[0]}.x")
    if tk and tk > (13, 4):
        warnings.append(
            f"CUDA toolkit {env['cuda_toolkit_version']} is newer than cudarc 0.19.10 supports (<= 13.4): "
            "Candle's CUDA build will fail; see GPU_VALIDATION.md troubleshooting (CUDARC_CUDA_VERSION)")
    if tk and tk < (12, 0):
        warnings.append("CUDA toolkit older than 12.0: the CUDA storage bindings target the CUDA 12 driver API")
    for g in gpus:
        cc = parse_version(g["compute_capability"])
        if cc and tk and tk[0] >= 13 and cc < (7, 5):
            warnings.append(f"GPU {g['index']} ({g['name']}, cc {g['compute_capability']}) may be unsupported by CUDA 13.x")

    # Toolchain, OS, source.
    for key, cmd in {"rustc": ["rustc", "-Vv"], "cargo": ["cargo", "-V"], "rustup": ["rustup", "show", "active-toolchain"],
                     "python": [sys.executable, "--version"], "uname": ["uname", "-a"]}.items():
        o, e = run(cmd)
        env[key] = (o or "").strip() or None
        if e:
            errors.append(e)
    try:
        env["os_release"] = dict(
            l.split("=", 1) for l in open("/etc/os-release").read().splitlines() if "=" in l)
    except OSError:
        env["os_release"] = None
    env["platform"] = platform.platform()
    env["cpu"] = platform.processor() or platform.machine()
    env["cpu_count"] = os.cpu_count()

    head, err = run(["git", "rev-parse", "HEAD"])
    env["git"] = {
        "commit": (head or "").strip() or None,
        "branch": (run(["git", "rev-parse", "--abbrev-ref", "HEAD"])[0] or "").strip() or None,
        "describe": (run(["git", "describe", "--always", "--dirty", "--tags"])[0] or "").strip() or None,
        "remote_origin": (run(["git", "remote", "get-url", "origin"])[0] or "").strip() or None,
        "status_porcelain": run(["git", "status", "--porcelain", "--untracked-files=no"])[0],
    }
    env["crates"] = {
        "cudarc_kvcachex_workspace": lock_version(os.path.join(ROOT, "Cargo.lock"), "cudarc"),
        "cudarc_candle_workspace": lock_version(os.path.join(ROOT, "integrations/candle/Cargo.lock"), "cudarc"),
        "candle_core": lock_version(os.path.join(ROOT, "integrations/candle/Cargo.lock"), "candle-core"),
    }
    keep = re.compile(r"^(CUDA|NVIDIA|CUDARC|KVX_|CARGO|RUST|LD_LIBRARY_PATH$|PATH$|NVCC)")
    env["env_vars"] = {k: v for k, v in sorted(os.environ.items())
                       if keep.match(k) and "TOKEN" not in k and "SECRET" not in k and "PASSWORD" not in k}
    env["tools_found"] = {t: shutil.which(t) for t in ["nvidia-smi", "nvcc", "cargo", "rustc", "git", "curl"]}
    env["warnings"] = warnings
    env["errors"] = errors
    if os.path.exists(out):
        sys.exit(f"{out} exists; refusing to overwrite")
    with open(out, "w") as f:
        json.dump(env, f, indent=2)
        f.write("\n")
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    for e in errors:
        print(f"note: {e}", file=sys.stderr)
    gpu_names = ", ".join(f"[{g['index']}] {g['name']} cc {g['compute_capability']} {g['memory_total_mib']} MiB" for g in gpus)
    print(f"GPUs: {gpu_names or 'none detected'}; driver {env['driver_version']} (CUDA {env['driver_cuda_version']}); "
          f"toolkit {env['cuda_toolkit_version']}; commit {env['git']['commit']}")
    # Exit 1 when no NVIDIA GPU is visible: callers must not continue as if one were.
    sys.exit(0 if gpus else 1)


if __name__ == "__main__":
    main()
