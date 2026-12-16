// Minimal CPU emulation of the CUDA features used by src/kernel_splitk.cu, so the kernel SOURCE
// (not a port of it) can be compiled as C++ and executed with real thread semantics on a machine
// without an NVIDIA GPU. One OS thread per CUDA thread; thread blocks run one after another;
// __syncthreads is a block-wide barrier; __shfl_xor_sync exchanges through a per-warp buffer
// between two warp barriers. This checks indexing, partitioning, synchronization and the math.
// It says nothing about GPU performance, NVRTC acceptance, or behaviour that depends on the GPU
// memory model beyond barrier ordering. Correctness evidence only.
#pragma once
#include <algorithm>
#include <barrier>
#include <cmath>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
};
inline thread_local dim3 threadIdx, blockIdx;
inline dim3 blockDim, gridDim;

#define __global__
#define __device__
#define __forceinline__ inline
#define __restrict__
#define __shared__ static

using std::min;
using std::max;

#define KVX_EMULATION 1

// binary16 conversions for the emulated kernels, through the host compiler's _Float16 (IEEE
// round-to-nearest-even; hardware conversion on Apple Silicon). Independent of the PTX `cvt`
// instructions the GPU build uses; bit-exactness of those is checked by the GPU tests.
inline float kvx_emu_h2f(unsigned short h) {
    _Float16 x;
    std::memcpy(&x, &h, 2);
    return (float)x;
}
inline unsigned short kvx_emu_f2h(float f) {
    _Float16 x = (_Float16)f;
    unsigned short h;
    std::memcpy(&h, &x, 2);
    return h;
}

inline float __int_as_float(unsigned x) {
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

namespace emu {
inline std::unique_ptr<std::barrier<>> block_bar;
inline std::vector<std::unique_ptr<std::barrier<>>> warp_bar;
inline std::vector<float> shfl;  // [warp][32]
}  // namespace emu

inline void __syncthreads() { emu::block_bar->arrive_and_wait(); }

inline float __shfl_xor_sync(unsigned /*mask: all lanes take part in these kernels*/, float v, unsigned o) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    emu::shfl[warp * 32 + lane] = v;
    emu::warp_bar[warp]->arrive_and_wait();
    const float r = emu::shfl[warp * 32 + (lane ^ o)];
    emu::warp_bar[warp]->arrive_and_wait();
    return r;
}

template <typename F, typename... A>
void emu_launch(dim3 grid, dim3 block, F kernel, A... args) {
    gridDim = grid;
    blockDim = block;
    const unsigned nt = block.x;  // 1-D blocks only
    const unsigned warps = (nt + 31) / 32;
    for (unsigned by = 0; by < grid.y; ++by) {
        for (unsigned bx = 0; bx < grid.x; ++bx) {
            emu::block_bar = std::make_unique<std::barrier<>>(nt);
            emu::warp_bar.clear();
            for (unsigned w = 0; w < warps; ++w) {
                emu::warp_bar.push_back(std::make_unique<std::barrier<>>(std::min(32u, nt - 32 * w)));
            }
            emu::shfl.assign(warps * 32, 0.0f);
            std::vector<std::thread> ts;
            ts.reserve(nt);
            for (unsigned t = 0; t < nt; ++t) {
                ts.emplace_back([=] {
                    threadIdx = dim3{t, 0, 0};
                    blockIdx = dim3{bx, by, 0};
                    kernel(args...);
                });
            }
            for (auto& th : ts) th.join();
        }
    }
}
