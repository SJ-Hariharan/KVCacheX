// CPU emulation test of src/kernel_flash.cu: the kernel SOURCE compiled as C++ with cuda_emu.hpp
// (one OS thread per CUDA thread; mma.sync.m16n8k8 emulated as a warp collective from the PTX ISA
// fragment layout, as in MiniInfer's emu_flash.cpp). For f32, f16 and int8 pools it checks the
// block-table addressing (shuffled tables, block sizes 1/16/32, layer 1 of 2), causal masking with
// index_pos offsets, GQA/MHA/MQA head mapping, partial tiles, and that nothing outside the
// sequence's slots is read (every other pool element is NaN / an int8 NaN scale).
// Reference: double attention over the values the kernel's tiles hold (stored values decoded and
// rounded to f16, Q * scale * log2 e rounded to f16). Bound 2e-3 x max|V|, MiniInfer's emu_flash
// bound (the kernel's f16 probabilities add ~2^-11 relative error per term).
// Not covered: NVRTC acceptance, real tensor cores, timing.
//
//   clang++ -std=c++20 -O2 -pthread emu/emu_flash.cpp -o $TMPDIR/kvx_emu_flash && $TMPDIR/kvx_emu_flash
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>

#include "cuda_emu.hpp"
#define __align__(n) __attribute__((aligned(n)))
inline void __trap() { std::abort(); }
inline float kvx_emu_f2h_f(unsigned short h) { return kvx_emu_h2f(h); }

namespace mma_emu {
inline unsigned frag[4][32][3];
}
inline void kvx_emu_mma_m16n8k8(float* c, unsigned a0, unsigned a1, unsigned b) {
    const unsigned lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    mma_emu::frag[warp][lane][0] = a0;
    mma_emu::frag[warp][lane][1] = a1;
    mma_emu::frag[warp][lane][2] = b;
    emu::warp_bar[warp]->arrive_and_wait();
    auto half = [](unsigned reg, unsigned k) { return kvx_emu_h2f((unsigned short)(k & 1 ? reg >> 16 : reg & 0xffffu)); };
    auto A = [&](unsigned r, unsigned k) {
        const unsigned src = (r % 8) * 4 + k / 2;
        return half(mma_emu::frag[warp][src][r < 8 ? 0 : 1], k);
    };
    auto B = [&](unsigned k, unsigned n) { return half(mma_emu::frag[warp][n * 4 + k / 2][2], k); };
    const unsigned g = lane / 4, t = lane % 4;
    float d[4];
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned r = g + (i >= 2 ? 8 : 0), n = 2 * t + (i & 1);
        float acc = 0.0f;
        for (unsigned k = 0; k < 8; ++k) acc += A(r, k) * B(k, n);
        d[i] = c[i] + acc;
    }
    emu::warp_bar[warp]->arrive_and_wait();
    for (unsigned i = 0; i < 4; ++i) c[i] = d[i];
}

#include "../src/kernel_flash.cu"

static double h16(double x) { return (double)kvx_emu_h2f(kvx_emu_f2h((float)x)); }

// kvcachex encode_int8, restated.
static void quant_ref(const float* x, unsigned D, signed char* q, float* s) {
    float amax = 0.0f;
    for (unsigned i = 0; i < D; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax < 127.0f * 1.17549435e-38f) {
        *s = 0.0f;
        for (unsigned i = 0; i < D; ++i) q[i] = 0;
        return;
    }
    const float inv = 127.0f / amax;
    *s = amax / 127.0f;
    for (unsigned i = 0; i < D; ++i) q[i] = (signed char)std::clamp(std::round(x[i] * inv), -127.0f, 127.0f);
}

struct Case {
    unsigned n_heads, kv_heads, D, bs, index_pos, n;
};

static double run(const Case& c, int fmt, unsigned seed) {
    const unsigned D = c.D, kvh = c.kv_heads, layers = 2, layer = 1;
    const unsigned L = c.index_pos + c.n, nblk_seq = (L + c.bs - 1) / c.bs, num_blocks = nblk_seq + 3;
    const unsigned long long width = (unsigned long long)kvh * D, plane = c.bs * width,
                             block_elems = 2ull * layers * plane, total = block_elems * num_blocks;
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dk(-3.0f, 3.0f), dv(-1.0f, 1.0f), dq(-3.0f, 3.0f);
    // Logical K/V (L, kvh, D), then a shuffled table of distinct blocks.
    std::vector<float> k((size_t)L * width), v(k.size());
    for (auto& x : k) x = dk(rng);
    for (auto& x : v) x = dv(rng);
    for (unsigned d = 0; d < D; ++d) k[d] = 0.0f;  // a zero vector (int8 scale 0)
    std::vector<unsigned> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<unsigned> table(perm.begin(), perm.begin() + nblk_seq);

    std::vector<float> pf(fmt == 0 ? total : 1, NAN);
    std::vector<unsigned short> ph(fmt == 1 ? total : 1, 0x7e00);
    std::vector<signed char> pq(fmt == 2 ? total : 1, -128);
    std::vector<float> ps(fmt == 2 ? total / D : 1, NAN);
    // Decoded-and-f16-rounded logical K/V: what the tiles must hold.
    std::vector<double> kt(k.size()), vt(v.size());
    for (unsigned p = 0; p < L; ++p)
        for (unsigned plane_i = 0; plane_i < 2; ++plane_i) {
            const std::vector<float>& src = plane_i ? v : k;
            std::vector<double>& dec = plane_i ? vt : kt;
            const unsigned long long base =
                (unsigned long long)table[p / c.bs] * block_elems + (2ull * layer + plane_i) * plane + (p % c.bs) * width;
            for (unsigned h = 0; h < kvh; ++h) {
                const float* x = src.data() + ((size_t)p * kvh + h) * D;
                const unsigned long long e0 = base + (unsigned long long)h * D;
                if (fmt == 0) {
                    for (unsigned d = 0; d < D; ++d) pf[e0 + d] = x[d], dec[((size_t)p * kvh + h) * D + d] = h16(x[d]);
                } else if (fmt == 1) {
                    for (unsigned d = 0; d < D; ++d) {
                        ph[e0 + d] = kvx_emu_f2h(x[d]);
                        dec[((size_t)p * kvh + h) * D + d] = kvx_emu_h2f(ph[e0 + d]);
                    }
                } else {
                    quant_ref(x, D, pq.data() + e0, ps.data() + e0 / D);
                    for (unsigned d = 0; d < D; ++d)
                        dec[((size_t)p * kvh + h) * D + d] = h16((double)((float)pq[e0 + d] * ps[e0 / D]));
                }
            }
        }
    std::vector<float> q((size_t)c.n * c.n_heads * D);
    for (auto& x : q) x = dq(rng);
    const float scale = 1.0f / std::sqrt((float)D), scale_log2 = scale * 1.4426950408889634f;
    std::vector<float> out(q.size(), -12345.0f);
    const void* pool = fmt == 0 ? (const void*)pf.data() : fmt == 1 ? (const void*)ph.data() : (const void*)pq.data();
    using K = void (*)(const float*, const void*, const float*, const unsigned*, float*, unsigned, unsigned, unsigned,
                       unsigned, unsigned, unsigned long long, unsigned long long, unsigned, float);
    const K ks[3][2] = {{kvx_flash_prefill_f32_d64, kvx_flash_prefill_f32_d128},
                        {kvx_flash_prefill_f16_d64, kvx_flash_prefill_f16_d128},
                        {kvx_flash_prefill_i8_d64, kvx_flash_prefill_i8_d128}};
    emu_launch(dim3{(c.n + KVX_FL_BQ - 1) / KVX_FL_BQ, c.n_heads, 1}, dim3{KVX_FL_THREADS}, ks[fmt][D == 128],
               (const float*)q.data(), pool, (const float*)ps.data(), (const unsigned*)table.data(), out.data(),
               c.n_heads, kvh, c.n, c.index_pos, c.bs, block_elems, plane, layer, scale_log2);
    double vmax = 0.0;
    for (double x : vt) vmax = std::max(vmax, std::fabs(x));
    double worst = 0.0;
    const unsigned G = c.n_heads / kvh;
    std::vector<double> sc(L);
    for (unsigned hh = 0; hh < c.n_heads; ++hh) {
        const unsigned kh = hh / G;
        for (unsigned i = 0; i < c.n; ++i) {
            const unsigned vis = c.index_pos + i + 1;
            double mx = -INFINITY;
            for (unsigned p = 0; p < vis; ++p) {
                double a = 0.0;
                for (unsigned d = 0; d < D; ++d)
                    a += h16(q[((size_t)i * c.n_heads + hh) * D + d] * scale_log2) * kt[((size_t)p * kvh + kh) * D + d];
                sc[p] = a;
                mx = std::max(mx, a);
            }
            double sum = 0.0;
            for (unsigned p = 0; p < vis; ++p) sum += (sc[p] = std::exp2(sc[p] - mx));
            for (unsigned d = 0; d < D; ++d) {
                double want = 0.0;
                for (unsigned p = 0; p < vis; ++p) want += sc[p] * vt[((size_t)p * kvh + kh) * D + d];
                want /= sum;
                const double e = std::fabs(out[((size_t)i * c.n_heads + hh) * D + d] - want) / vmax;
                if (!(e <= worst)) worst = std::isnan(e) ? 1e30 : e;
            }
        }
    }
    return worst;
}

int main() {
    const Case cases[] = {
        {15, 5, 64, 16, 0, 1},   {15, 5, 64, 16, 0, 65},  {15, 5, 64, 16, 37, 100}, {32, 8, 64, 16, 70, 96},
        {32, 8, 64, 1, 0, 33},   {24, 8, 128, 16, 0, 80}, {24, 8, 128, 32, 45, 70}, {32, 8, 128, 16, 3, 129},
        {4, 4, 128, 16, 64, 64}, {8, 1, 128, 16, 300, 40}, {2, 1, 64, 32, 300, 200},
    };
    const char* names[3] = {"f32", "f16", "i8 "};
    int fails = 0, n = 0;
    double worst = 0.0;
    for (const auto& c : cases)
        for (int fmt = 0; fmt < 3; ++fmt) {
            const double e = run(c, fmt, 7000 + n);
            const bool ok = e <= 2e-3;
            fails += !ok;
            worst = std::max(worst, e);
            ++n;
            std::printf("%s heads %2u/%u D %3u bs %2u index_pos %3u n %3u: max err / max|V| %.3g %s\n", names[fmt],
                        c.n_heads, c.kv_heads, c.D, c.bs, c.index_pos, c.n, e, ok ? "ok" : "FAIL");
        }
    std::printf("%d cases, %d failed; worst %.3g (bound 2e-3 x max|V|)\n", n, fails, worst);
    return fails ? 1 : 0;
}
