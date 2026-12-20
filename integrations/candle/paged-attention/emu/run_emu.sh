#!/usr/bin/env bash
# Compiles src/kernel_splitk.cu as C++ with emu/cuda_emu.hpp and runs it against a dense reference
# on the CPU. Correctness evidence for the kernel source only; no GPU, no timing.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${TMPDIR:-/tmp}/kvx_emu_splitk
${CXX:-clang++} -std=c++20 -O2 -pthread -Wall -Wno-unknown-pragmas -o "$out" "$here/emu_splitk.cpp"
"$out"
# f16 / int8 pools: write kernels bit-exact against the host codecs, split-K over decoded values.
out2=${TMPDIR:-/tmp}/kvx_emu_formats
${CXX:-clang++} -std=c++20 -O2 -pthread -Wall -Wno-unknown-pragmas -o "$out2" "$here/emu_formats.cpp"
"$out2"
# Paged flash prefill (kernel_flash.cu) over f32 / f16 / int8 pools.
out3=${TMPDIR:-/tmp}/kvx_emu_flash
${CXX:-clang++} -std=c++20 -O2 -pthread -Wall -Wno-unknown-pragmas -o "$out3" "$here/emu_flash.cpp"
"$out3"
# Batched paged decode + batched writes (kernel_batch.cu), differential vs the split-K kernel.
out4=${TMPDIR:-/tmp}/kvx_emu_batch
${CXX:-clang++} -std=c++20 -O2 -pthread -Wall -Wno-unknown-pragmas -o "$out4" "$here/emu_batch.cpp"
"$out4"
