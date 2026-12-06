#!/usr/bin/env bash
# Short first-hour lab sequence. Writes independent logs/statuses and continues after failures.
set -uo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
stamp="$(date -u +%Y%m%dT%H%M%SZ)"; sha="$(git rev-parse --short=12 HEAD)"
gpu="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"; slug="$(printf '%s' "$gpu" | tr '[:upper:]' '[:lower:]' | sed -E 's/nvidia //; s/[^a-z0-9]+/-/g; s/^-+|-+$//g')"
run="results/gpu-validation/${slug:-unknown-gpu}-${stamp}-${sha}"; mkdir -p "$run/logs"
export KVX_CUDA_DEVICE="${DEVICE:-0}" CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-75}" KVX_RESULTS_DIR="$run"
{
 echo "source_sha=$(git rev-parse HEAD)"; echo "branch=$(git branch --show-current)"; echo "gpu=$(nvidia-smi -L)"; echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"
 echo "nvcc=$(nvcc --version)"; echo "rustc=$(rustc -V)"; echo "flags=--locked --offline; KVX_CUDA_DEVICE=$KVX_CUDA_DEVICE; CUDA_COMPUTE_CAP=$CUDA_COMPUTE_CAP"
} > "$run/environment.txt"
steps="$run/steps.tsv"; printf 'step\texit_code\tcommand\tlog\n' > "$steps"; failures=0
step() { local name="$1" dir="$2"; shift 2; local log="$run/logs/$name.log" rc; { printf '$'; printf ' %q' "$@"; printf '\n'; } > "$log"; (cd "$dir" && "$@") >> "$log" 2>&1; rc=$?; printf 'exit_code=%s\n' "$rc" >> "$log"; printf '%s\t%s\t%s\tlogs/%s.log\n' "$name" "$rc" "$*" "$name" >> "$steps"; echo "[$name] exit $rc"; ((rc == 0)) || failures=$((failures+1)); }
step cuda-host-tier-correctness "$PWD" cargo test --locked --offline -p kvcachex --features cuda --test gpu random_ops_on_device_with_host_tier_match_model -- --exact --test-threads=1
step cuda-storage-tests "$PWD" cargo test --locked --offline -p kvcachex --features cuda --test gpu -- --test-threads=1
step paged-attention-cpu-reference "$PWD/integrations/candle" cargo test --locked --offline -p kvx-paged-attention --features standalone
step paged-attention-cuda-reference "$PWD/integrations/candle" cargo test --locked --offline -p kvx-paged-attention --features gpu-tests --test kernel_gpu -- --test-threads=1 --nocapture
step candle-real-model-cuda "$PWD/integrations/candle" cargo test --locked --offline --features cuda --test gpu -- --ignored --test-threads=1 --nocapture
echo "results: $run"; ((failures == 0))
