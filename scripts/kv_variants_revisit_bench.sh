#!/usr/bin/env bash
# Paired ABBA host-tier revisit benchmark; each invocation gets a unique result directory.
set -uo pipefail
cd "$(dirname "$0")/.."
[ -f env.sh ] && source ./env.sh
reps="${REPS:-4}"; device="${DEVICE:-cuda}"; att="${ATTENTION:-paged}"
out="${OUT:-results/candle-kv-revisit-$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$out/logs" "$out/raw"
sha="$(git rev-parse HEAD)"
{
  echo "source_sha=$sha"; echo "gpu=$(nvidia-smi -L 2>&1)"; echo "driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>&1)"
  echo "nvcc=$(nvcc --version 2>&1)"; echo "rustc=$(rustc -V)"; echo "flags=--release --features cuda; attention=$att; device=$device"
  echo "model=stories15M.bin; requests=24; concurrency=4; gen=48; seed=deterministic fixed prompt trace; pool=min; order=ABBA x $reps"
} > "$out/environment.txt"
(cd integrations/candle && cargo build --locked --offline --release --features cuda --bin kvx-candle) > "$out/logs/build.log" 2>&1
rc=$?; echo "exit_code=$rc" >> "$out/logs/build.log"; [ "$rc" -eq 0 ] || exit "$rc"
bin=integrations/candle/target/release/kvx-candle
# ABBA is rotated per repetition; preserve one raw JSON and log per arm and slot.
for ((r=1;r<=reps;r++)); do
  if (( r % 2 )); then seq=(0 64 64 0); else seq=(64 0 0 64); fi
  for j in 0 1 2 3; do
    tier="${seq[$j]}"; tag="r${r}_slot${j}_tier${tier}"; cmd=("$bin" bench --device "$device" --attention "$att" --workload revisit --requests 24 --concurrency 4 --gen 48 --warmup 0 --reps 1 --kv-blocks min --host-tier "$tier" --json "$out/raw/$tag.json")
    printf '%q ' "${cmd[@]}" > "$out/logs/$tag.log"; printf '\n' >> "$out/logs/$tag.log"
    "${cmd[@]}" >> "$out/logs/$tag.log" 2>&1; rc=$?; echo "exit_code=$rc" >> "$out/logs/$tag.log"
    echo "$tag exit=$rc"
  done
done
