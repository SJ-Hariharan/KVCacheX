// Runs the f16 and int8 paths of src/kernel_splitk.cu under emu/cuda_emu.hpp:
//  1. the binary16 conversion helpers over every bit pattern;
//  2. kvx_write_kv_f16 / kvx_write_kv_i8 against an independent C++ statement of KVCacheX's host
//     codecs (format.rs round-to-nearest-even; quant.rs int8-absmax-token-head), bit for bit, with
//     every pool element outside the written slots left untouched (poisoned and checked);
//  3. kvx_paged_attention_splitk_{f16,i8} (+ combine) against a double-precision dense reference
//     computed from the DECODED pool values, with the f32 emulation's tolerance.
// Build and run: emu/run_emu.sh. Exit status 0 only if every check passes.
#include "cuda_emu.hpp"
#include "../src/kernel_splitk.cu"

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>

struct Case {
    unsigned n_heads, kv_heads, head_dim, block_size, layers, layer, index_pos, n, chunk;
    float mag;
};

static unsigned hpb_for(unsigned g) {
    for (unsigned h = KVX_SK_MAX_HPB; h > 1; --h)
        if (g % h == 0) return h;
    return 1;
}

static const unsigned short H_POISON = 0x7e00;  // a binary16 NaN
static const signed char Q_POISON = -128;       // never produced by the codec (clamp to -127)

// The host int8 codec (crates/kvcachex/src/storage/format.rs, encode_int8), restated.
static void quant_ref(const float* x, unsigned d, signed char* q, float* s) {
    float amax = 0.0f;
    for (unsigned i = 0; i < d; ++i) amax = std::max(amax, std::fabs(x[i]));
    if (amax < 127.0f * 1.17549435e-38f) {
        for (unsigned i = 0; i < d; ++i) q[i] = 0;
        *s = 0.0f;
        return;
    }
    *s = amax / 127.0f;
    const float inv = 127.0f / amax;
    for (unsigned i = 0; i < d; ++i) q[i] = (signed char)std::clamp(std::round(x[i] * inv), -127.0f, 127.0f);
}

template <int FMT>
static bool run(const Case& c, std::mt19937& rng, double* worst) {
    const unsigned positions = c.index_pos + c.n;
    const unsigned blocks = (positions + c.block_size - 1) / c.block_size;
    const unsigned num_blocks = blocks + blocks / 3 + 2;
    const uint64_t width = (uint64_t)c.kv_heads * c.head_dim;
    const uint64_t plane = (uint64_t)c.block_size * width;
    const uint64_t block_elems = 2ull * c.layers * plane;
    const uint64_t total = num_blocks * block_elems;
    std::uniform_real_distribution<float> u(-c.mag, c.mag);
    std::vector<float> k(positions * width), v(positions * width), q((size_t)c.n * c.n_heads * c.head_dim);
    for (auto& x : k) x = u(rng);
    for (auto& x : v) x = u(rng);
    for (auto& x : q) x = u(rng);
    // An all-zero head vector and a tiny one exercise the int8 zero rule.
    for (unsigned e = 0; e < c.head_dim; ++e) k[e] = 0.0f, v[e] *= 1e-37f;
    std::vector<unsigned> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<unsigned> table(perm.begin(), perm.begin() + blocks);

    std::vector<unsigned short> ph(FMT == KVX_FMT_F16 ? total : 0, H_POISON);
    std::vector<signed char> pq(FMT == KVX_FMT_I8 ? total : 0, Q_POISON);
    std::vector<float> ps(FMT == KVX_FMT_I8 ? total / c.head_dim : 0, std::nanf(""));
    // Write positions in two calls (prefix, then the rest) as a runtime appending would.
    const unsigned cut = positions / 2;
    for (auto [p0, cnt] : {std::pair<unsigned, unsigned>{0, cut}, {cut, positions - cut}}) {
        if (cnt == 0) continue;
        const float* kk = &k[(size_t)p0 * width];
        const float* vv = &v[(size_t)p0 * width];
        if (FMT == KVX_FMT_F16) {
            emu_launch(dim3{3, 1, 1}, dim3{64, 1, 1}, kvx_write_kv_f16, kk, vv, ph.data(), (const unsigned*)table.data(),
                       cnt, p0, (unsigned)width, c.block_size, (unsigned long long)block_elems,
                       (unsigned long long)plane, c.layer);
        } else {
            emu_launch(dim3{2, 1, 1}, dim3{KVX_WR_THREADS, 1, 1}, kvx_write_kv_i8, kk, vv, pq.data(), ps.data(),
                       (const unsigned*)table.data(), cnt, p0, c.kv_heads, c.head_dim, c.block_size,
                       (unsigned long long)block_elems, (unsigned long long)plane, c.layer);
        }
    }
    // ---- write kernels vs the host codec, and nothing written outside the slots ----
    std::vector<char> written(total, 0);
    bool ok = true;
    std::vector<float> kd(k.size()), vd(v.size());  // decoded values for the attention reference
    for (unsigned t = 0; t < positions; ++t) {
        const uint64_t base = table[t / c.block_size] * block_elems + (t % c.block_size) * width;
        for (unsigned which = 0; which < 2; ++which) {
            const uint64_t pbase = base + (2ull * c.layer + which) * plane;
            const float* src = (which ? v.data() : k.data()) + (size_t)t * width;
            float* dec = (which ? vd.data() : kd.data()) + (size_t)t * width;
            for (unsigned h = 0; h < c.kv_heads; ++h) {
                const uint64_t vb = pbase + (uint64_t)h * c.head_dim;
                if (FMT == KVX_FMT_F16) {
                    for (unsigned e = 0; e < c.head_dim; ++e) {
                        const unsigned short want = kvx_emu_f2h(src[h * c.head_dim + e]);
                        if (ph[vb + e] != want) ok = false;
                        dec[h * c.head_dim + e] = kvx_emu_h2f(ph[vb + e]);
                        written[vb + e] = 1;
                    }
                } else {
                    std::vector<signed char> wq(c.head_dim);
                    float ws;
                    quant_ref(src + h * c.head_dim, c.head_dim, wq.data(), &ws);
                    if (std::memcmp(&ps[vb / c.head_dim], &ws, 4) != 0) ok = false;
                    for (unsigned e = 0; e < c.head_dim; ++e) {
                        if (pq[vb + e] != wq[e]) ok = false;
                        dec[h * c.head_dim + e] = (float)pq[vb + e] * ps[vb / c.head_dim];
                        written[vb + e] = 1;
                    }
                }
            }
        }
    }
    for (uint64_t i = 0; i < total; ++i) {
        if (written[i]) continue;
        if (FMT == KVX_FMT_F16 && ph[i] != H_POISON) ok = false;
        if (FMT == KVX_FMT_I8 && pq[i] != Q_POISON) ok = false;
    }
    if (FMT == KVX_FMT_I8)
        for (uint64_t i = 0; i < ps.size(); ++i)
            if (!written[i * c.head_dim] && !std::isnan(ps[i])) ok = false;
    if (!ok) {
        std::printf("FAIL write %s heads %u/%u hd %u bs %u positions %u\n", FMT == KVX_FMT_F16 ? "f16" : "i8",
                    c.n_heads, c.kv_heads, c.head_dim, c.block_size, positions);
        return false;
    }

    // ---- split-K attention over the encoded pool ----
    const float scale = 1.0f / std::sqrt((float)c.head_dim);
    const unsigned hpb = hpb_for(c.n_heads / c.kv_heads);
    const unsigned chunk = std::max(1u, std::min(c.chunk, positions));
    const unsigned splits = (positions + chunk - 1) / chunk;
    std::vector<float> out(q.size(), std::nanf(""));
    std::vector<float> pacc((size_t)c.n * c.n_heads * splits * c.head_dim, std::nanf(""));
    std::vector<float> pml((size_t)c.n * c.n_heads * splits * 2, std::nanf(""));
    std::vector<float> out_direct(q.size(), std::nanf(""));
    float* o = splits == 1 ? out.data() : out_direct.data();
    const dim3 grid{c.n * (c.n_heads / hpb), splits, 1}, blk{KVX_SK_THREADS, 1, 1};
    if (FMT == KVX_FMT_F16) {
        emu_launch(grid, blk, kvx_paged_attention_splitk_f16, (const float*)q.data(),
                   (const unsigned short*)ph.data(), (const unsigned*)table.data(), o, pacc.data(), pml.data(),
                   c.n_heads, c.kv_heads, c.head_dim, c.block_size, (unsigned long long)block_elems,
                   (unsigned long long)plane, c.layer, c.index_pos, hpb, chunk, splits, scale);
    } else {
        emu_launch(grid, blk, kvx_paged_attention_splitk_i8, (const float*)q.data(), (const signed char*)pq.data(),
                   (const float*)ps.data(), (const unsigned*)table.data(), o, pacc.data(), pml.data(), c.n_heads,
                   c.kv_heads, c.head_dim, c.block_size, (unsigned long long)block_elems,
                   (unsigned long long)plane, c.layer, c.index_pos, hpb, chunk, splits, scale);
    }
    if (splits > 1) {
        emu_launch(dim3{c.n * c.n_heads, 1, 1}, blk, kvx_splitk_combine_f32, (const float*)pacc.data(),
                   (const float*)pml.data(), out.data(), c.head_dim, splits);
        for (float x : out_direct)
            if (!std::isnan(x)) { std::printf("FAIL: out written directly with splits > 1\n"); return false; }
    }
    const unsigned g = c.n_heads / c.kv_heads;
    double max_err = 0;
    for (unsigned i = 0; i < c.n; ++i)
        for (unsigned h = 0; h < c.n_heads; ++h) {
            const unsigned kvh = h / g, len = c.index_pos + i + 1;
            const float* qv = &q[((size_t)i * c.n_heads + h) * c.head_dim];
            std::vector<double> s(len);
            double m = -INFINITY;
            for (unsigned t = 0; t < len; ++t) {
                double d = 0;
                for (unsigned e = 0; e < c.head_dim; ++e) d += (double)qv[e] * kd[t * width + kvh * c.head_dim + e];
                s[t] = d * scale;
                m = std::max(m, s[t]);
            }
            double sum = 0;
            for (auto& x : s) sum += (x = std::exp(x - m));
            for (unsigned e = 0; e < c.head_dim; ++e) {
                double a = 0;
                for (unsigned t = 0; t < len; ++t) a += s[t] * vd[t * width + kvh * c.head_dim + e];
                a /= sum;
                const double got = out[((size_t)i * c.n_heads + h) * c.head_dim + e];
                const double err = std::fabs(got - a);
                max_err = std::max(max_err, std::isnan(got) ? INFINITY : err);
                if (!(err <= 1e-4 * c.mag + 1e-3 * std::fabs(a))) ok = false;
            }
        }
    *worst = std::max(*worst, max_err / c.mag);
    std::printf("%s %s heads %u/%u hd %u bs %u layer %u/%u index_pos %u n %u chunk %u splits %u hpb %u mag %g: max abs err %.3g\n",
                ok ? "ok  " : "FAIL", FMT == KVX_FMT_F16 ? "f16" : "i8 ", c.n_heads, c.kv_heads, c.head_dim,
                c.block_size, c.layer, c.layers, c.index_pos, c.n, chunk, splits, hpb, c.mag, max_err);
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    bool all = true;
    // 1. binary16 helpers: every non-NaN pattern round-trips; NaN stays NaN.
    unsigned bad = 0;
    for (unsigned h = 0; h < 65536; ++h) {
        const float f = kvx_emu_h2f((unsigned short)h);
        if (std::isnan(f)) { bad += !std::isnan(kvx_emu_h2f(kvx_emu_f2h(f))); continue; }
        bad += kvx_emu_f2h(f) != h;
    }
    std::printf("%s binary16 round trip over 65536 patterns (%u mismatches)\n", bad ? "FAIL" : "ok  ", bad);
    all = all && bad == 0;

    std::mt19937 rng(20261216);
    std::vector<Case> cases;
    const unsigned heads[][3] = {{4, 4, 64}, {15, 5, 64}, {32, 8, 64}, {8, 1, 128}, {24, 8, 128}, {6, 2, 80}, {4, 2, 256}, {7, 7, 48}};
    for (auto& h : heads)
        for (unsigned bs : {1u, 16u})
            for (unsigned len : {1u, bs + 1, 129u})
                for (unsigned chunk : {1000000u, 7u, 64u})
                    cases.push_back({h[0], h[1], h[2], bs, 2, 1, len - 1, 1, chunk, 1.0f});
    for (unsigned chunk : {1000000u, 16u}) {
        cases.push_back({15, 5, 64, 16, 2, 1, 0, 37, chunk, 1.0f});
        cases.push_back({32, 8, 64, 16, 2, 0, 50, 20, chunk, 1.0f});
        cases.push_back({24, 8, 128, 16, 3, 2, 7, 9, chunk, 1.0f});
    }
    cases.push_back({15, 5, 64, 16, 1, 0, 300, 1, 64, 30.0f});
    cases.push_back({4, 4, 64, 16, 1, 0, 0, 33, 7, 30.0f});
    cases.push_back({32, 8, 128, 16, 1, 0, 4500, 1, 512, 1.0f});
    cases.push_back({15, 5, 64, 16, 1, 0, 33000, 1, 2048, 1.0f});  // beyond 32K positions
    double worst16 = 0, worst8 = 0;
    for (auto& c : cases) all = run<KVX_FMT_F16>(c, rng, &worst16) && all;
    for (auto& c : cases) all = run<KVX_FMT_I8>(c, rng, &worst8) && all;
    std::printf("%zu cases x 2 formats, %s; worst max abs err / magnitude: f16 %.3g, i8 %.3g\n", cases.size(),
                all ? "all passed" : "FAILURES", worst16, worst8);
    return all ? 0 : 1;
}
