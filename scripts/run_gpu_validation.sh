#!/usr/bin/env bash
# KVCacheX GPU validation: one entry point for an NVIDIA machine. See GPU_VALIDATION.md.
#
#   scripts/run_gpu_validation.sh --quick    # environment + every correctness test (~10-20 min incl. builds)
#   scripts/run_gpu_validation.sh --full     # --quick, then benchmarks A (storage), B (attention), C (end-to-end)
#
# Options:
#   --device N        CUDA device ordinal (default 0; also sets KVX_CUDA_DEVICE)
#   --skip-model      do not download/run the real stories15M model test (run is then "incomplete")
#   --allow-dirty     run with uncommitted source changes (recorded; results are then not tied to a commit)
#   --out DIR         parent directory for run directories (default results/gpu-validation)
#
# Every run writes a NEW directory <out>/<gpu>-<utc time>-<commit>/ and never overwrites an earlier one.
# Each step's command, exit status, duration and log are recorded. The run's status is "pass" only if
# every step ran and passed; a missing GPU, toolkit or model file makes steps FAIL, never skip silently.
# Exit status: 0 = pass, 1 = some step failed, 2 = usage/prerequisite error, 3 = incomplete (--skip-model).
set -uo pipefail

usage() { sed -n '2,16p' "$0" | sed 's/^# \{0,1\}//'; }

mode="quick"; device=0; skip_model=0; allow_dirty=0; out_parent=""
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) mode="quick" ;;
    --full) mode="full" ;;
    --device) device="${2:?--device needs a value}"; shift ;;
    --skip-model) skip_model=1 ;;
    --allow-dirty) allow_dirty=1 ;;
    --out) out_parent="${2:?--out needs a value}"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
  esac
  shift
done
case "$device" in ''|*[!0-9]*) echo "error: --device must be a number" >&2; exit 2 ;; esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f env.sh ] && . ./env.sh
out_parent="${out_parent:-$ROOT/results/gpu-validation}"
export KVX_CUDA_DEVICE="$device"

# ---- prerequisites (fail clearly) -------------------------------------------------------------
missing=()
for t in git python3 cargo rustc nvidia-smi; do command -v "$t" >/dev/null 2>&1 || missing+=("$t"); done
if [ ${#missing[@]} -gt 0 ]; then
  echo "error: required tools not found: ${missing[*]}" >&2
  echo "       install them (see GPU_VALIDATION.md, section 2) and run again." >&2
  exit 2
fi
if ! nvidia-smi -L >/dev/null 2>&1; then
  echo "error: nvidia-smi cannot talk to an NVIDIA driver/GPU. This script needs an NVIDIA GPU." >&2
  exit 2
fi
# Source state: results must be tied to a commit. Earlier run directories do not count as changes.
dirty="$(git status --porcelain --untracked-files=no -- . ':(exclude)results/gpu-validation' 2>/dev/null)"
if [ -n "$dirty" ] && [ "$allow_dirty" -eq 0 ]; then
  echo "error: the working tree has uncommitted changes to tracked files:" >&2
  echo "$dirty" >&2
  echo "       commit or revert them, or pass --allow-dirty (recorded in the results)." >&2
  exit 2
fi

# ---- run directory (unique, never reused) -----------------------------------------------------
sha="$(git rev-parse --short=12 HEAD)"
gpu_name="$(nvidia-smi --query-gpu=name --format=csv,noheader -i "$device" 2>/dev/null | head -1)"
slug="$(printf '%s' "${gpu_name:-unknown-gpu}" | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia //; s/[^a-z0-9]+/-/g; s/^-+|-+$//g')"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$out_parent"
RUN="$out_parent/${slug}-${stamp}-${sha}"
if ! mkdir "$RUN" 2>/dev/null; then
  RUN="$RUN-$$"
  mkdir "$RUN" || { echo "error: cannot create a new run directory under $out_parent" >&2; exit 2; }
fi
mkdir -p "$RUN/logs" "$RUN/bench"
STEPS="$RUN/steps.jsonl"
: > "$STEPS"
echo "run directory: $RUN"
{
  echo "mode=$mode device=$device skip_model=$skip_model allow_dirty=$allow_dirty"
  echo "commit=$(git rev-parse HEAD)"
  echo "branch=$(git rev-parse --abbrev-ref HEAD)"
  echo "started_utc=$stamp"
  echo "--- git status (tracked) ---"; git status --porcelain --untracked-files=no
  echo "--- git diff --stat ---"; git diff --stat
} > "$RUN/run-info.txt"
[ -n "$dirty" ] && git diff > "$RUN/uncommitted.patch"

# ---- step runner ------------------------------------------------------------------------------
failures=0
# Every step runs under `timeout` (when the host has it) so a hung kernel or test cannot stall the
# run: KVX_STEP_TIMEOUT seconds (default 2400), then SIGTERM, then SIGKILL 30 s later. A step that
# times out is recorded with exit code 124 and "timed_out": true, and counts as failed; its log ends
# where it hung (the GPU test steps run with --test-threads=1, so libtest has printed the name of the
# test that was running).
STEP_TIMEOUT="${KVX_STEP_TIMEOUT:-2400}"
TIMEOUT=()
command -v timeout >/dev/null 2>&1 && TIMEOUT=(timeout -k 30 "$STEP_TIMEOUT")
# step <name> <kind: test|bench|setup> <workdir> <command...>
step() {
  local name="$1" kind="$2" dir="$3"; shift 3
  local log="$RUN/logs/$name.log" t0 t1 rc
  echo "==> [$kind] $name: (cd ${dir#$ROOT/} && $*) [$(date -u +%H:%M:%S)]"
  t0="$(date +%s)"
  ( cd "$dir" && { echo "\$ (cd ${dir#$ROOT/} && $*)"; "${TIMEOUT[@]}" "$@"; } ) > "$log" 2>&1
  rc=$?
  t1="$(date +%s)"
  python3 - "$STEPS" "$name" "$kind" "$rc" "$((t1 - t0))" "${dir#$ROOT/}" "$log" "$*" "${#TIMEOUT[@]}" <<'PY'
import json, sys
path, name, kind, rc, secs, wd, log, cmd, bounded = sys.argv[1:10]
rec = {"step": name, "kind": kind, "exit_code": int(rc), "seconds": int(secs),
       "workdir": wd, "command": cmd, "log": log.split("/logs/", 1)[-1]}
if int(bounded) and int(rc) in (124, 137):
    rec["timed_out"] = True
with open(path, "a") as f:
    f.write(json.dumps(rec) + "\n")
PY
  if [ "$rc" -eq 0 ]; then echo "    ok (${name}, $((t1 - t0)) s)"; else
    if [ "${#TIMEOUT[@]}" -gt 0 ] && { [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; }; then
      echo "    TIMED OUT (${name}, limit ${STEP_TIMEOUT} s) — see logs/$name.log"
    else
      echo "    FAILED (${name}, exit $rc) — see logs/$name.log"
    fi
    tail -n 15 "$log" | sed 's/^/    | /'
    failures=$((failures + 1))
  fi
  return 0
}
# A step that was deliberately not run (recorded so the summary can say so).
not_run() {
  python3 - "$STEPS" "$1" "$2" "$3" <<'PY'
import json, sys
with open(sys.argv[1], "a") as f:
    f.write(json.dumps({"step": sys.argv[2], "kind": sys.argv[3], "exit_code": None, "not_run": sys.argv[4]}) + "\n")
PY
  echo "==> [$2] $1: NOT RUN ($3)"
}

CANDLE="$ROOT/integrations/candle"
export KVX_RESULTS_DIR="$RUN"

# ---- 1. environment ---------------------------------------------------------------------------
step environment setup "$ROOT" python3 scripts/gpu_env.py "$RUN/environment.json" --device "$device"

# ---- 2. correctness tests ---------------------------------------------------------------------
# A. KVCacheX core on CPU (sanity: the same commit passes the CPU suite on this machine).
step core-cpu-tests test "$ROOT" cargo test --locked --workspace --release
# B. CUDA storage (H2D/D2H/D2D, device write/gather, COW, ordering, lifecycle, model-based ops).
step cuda-storage-tests test "$ROOT" cargo test --locked -p kvcachex --release --features cuda --test gpu -- --test-threads=1
step kvx-gpu-info test "$ROOT" cargo run --locked --release -p kvx --features cuda -- gpu-info --device "$device"
# C. Paged-attention kernel vs the CPU reference (no Candle needed; NVRTC at run time).
step kernel-reference-cpu-tests test "$CANDLE" cargo test --locked --release -p kvx-paged-attention --features standalone
step kernel-gpu-tests test "$CANDLE" cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1 --nocapture
step batch-gpu-tests test "$CANDLE" cargo test --locked --release -p kvx-paged-attention --features gpu-tests --test batch_gpu -- --test-threads=1 --nocapture
# D. Candle integration: CPU reference, then CUDA (needs nvcc to build Candle's kernels).
step candle-cpu-tests test "$CANDLE" cargo test --locked --release
step candle-cuda-tests test "$CANDLE" cargo test --locked --release --features cuda --test gpu -- --test-threads=1
# E. Real model (stories15M, ~61 MB download, SHA-256 pinned): CUDA paged vs native CUDA/CPU and KVCacheX CPU.
if [ "$skip_model" -eq 1 ]; then
  not_run fetch-models setup "--skip-model"
  not_run candle-cuda-real-model test "--skip-model"
else
  step fetch-models setup "$ROOT" ./scripts/fetch_tiny_models.sh
  step candle-cuda-real-model test "$CANDLE" cargo test --locked --release --features cuda --test gpu -- --ignored --test-threads=1 --nocapture
fi

# ---- 3. benchmarks (--full) -------------------------------------------------------------------
if [ "$mode" = "full" ]; then
  # A. Storage microbenchmarks: H2D/D2H/D2D, device write/gather, allocation (wall clock + sync).
  step bench-storage bench "$ROOT" cargo run --locked --release -p kvx --features cuda -- \
    gpu-bench --device "$device" --rounds 5 --json "$RUN/bench/storage.json"
  # B. Attention kernel: paged (scattered / sequential) vs the same kernel on a contiguous layout (CUDA events).
  step bench-attention bench "$CANDLE" cargo run --locked --release -p kvx-paged-attention --features standalone \
    --bin kvx-attn-bench -- --device "$device" --rounds 7 --json "$RUN/bench/attention.json"
  # B2. KV formats (kernel time only): split-K decode over f32/f16/int8 pools at 4K-64K and a
  # 512-row prefill chunk through split-K vs the paged flash kernel, Llama-3.x attention shapes.
  step bench-formats bench "$CANDLE" cargo run --locked --release -p kvx-paged-attention --features standalone \
    --bin kvx-format-bench -- --device "$device" --rounds 5 --json "$RUN/bench/formats.json"
  # B3. Batched vs per-sequence paged decode (attention part of a decode step, host cost included).
  step bench-batch bench "$CANDLE" cargo run --locked --release -p kvx-paged-attention --features standalone \
    --bin kvx-batch-bench -- --device "$device" --rounds 5 --json "$RUN/bench/batch.json"
  # C. End-to-end Candle integration (stories15M, f32): native CUDA vs KVCacheX CUDA, paged and gather.
  if [ "$skip_model" -eq 1 ]; then
    not_run bench-e2e bench "--skip-model"
  else
    step build-kvx-candle-cuda setup "$CANDLE" cargo build --locked --release --features cuda --bin kvx-candle
    for att in paged gather; do
      for wl in shared-prefix unique; do
        for c in 1 4; do
          step "bench-e2e-$att-$wl-c$c" bench "$CANDLE" cargo run --locked --release --features cuda --bin kvx-candle -- \
            bench --device cuda \
            --attention "$att" --workload "$wl" --concurrency "$c" --warmup 1 --reps 5 \
            --json "$RUN/bench/e2e_${att}_${wl}_c${c}.json"
        done
      done
    done
  fi
else
  not_run benchmarks bench "--quick mode (use --full)"
fi

# ---- 4. summary -------------------------------------------------------------------------------
cat "$RUN"/logs/*tests*.log "$RUN"/logs/kvx-gpu-info.log "$RUN"/logs/candle-cuda-real-model.log > "$RUN/test.log" 2>/dev/null
ls "$RUN"/logs/bench-*.log >/dev/null 2>&1 && cat "$RUN"/logs/bench-*.log > "$RUN/benchmark.log"
python3 scripts/gpu_summary.py "$RUN" --mode "$mode"
summary_rc=$?
echo
echo "results: $RUN"
echo "  test-summary.json, benchmark-summary.md, environment.json, logs/"
if [ "$summary_rc" -ne 0 ] && [ "$failures" -eq 0 ]; then failures=1; fi
if [ "$failures" -gt 0 ]; then echo "STATUS: FAIL ($failures step(s) failed)"; exit 1; fi
if [ "$skip_model" -eq 1 ]; then echo "STATUS: INCOMPLETE (real-model steps not run)"; exit 3; fi
echo "STATUS: PASS (mode $mode)"
exit 0
