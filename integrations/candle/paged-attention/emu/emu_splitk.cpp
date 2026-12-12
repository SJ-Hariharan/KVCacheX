// Runs src/kernel_splitk.cu under emu/cuda_emu.hpp against a double-precision dense reference.
// Build and run: emu/run_emu.sh. Exit status 0 only if every case is within tolerance.
#include "cuda_emu.hpp"
#include "../src/kernel_splitk.cu"

#include <cstdio>
#include <cstdint>
#include <numeric>
#include <random>

struct Case {
    unsigned n_heads, kv_heads, head_dim, block_size, layers, layer, index_pos, n, chunk;
    float mag;  // input magnitude (large values stress the online softmax)
};

static unsigned hpb_for(unsigned g) {  // largest divisor of g that is <= KVX_SK_MAX_HPB (as the host does)
    for (unsigned h = KVX_SK_MAX_HPB; h > 1; --h)
        if (g % h == 0) return h;
    return 1;
}

static bool run(const Case& c, std::mt19937& rng, double* worst) {
    const unsigned positions = c.index_pos + c.n;
    const unsigned blocks = (positions + c.block_size - 1) / c.block_size;
    const unsigned num_blocks = blocks + blocks / 3 + 2;
    const uint64_t width = (uint64_t)c.kv_heads * c.head_dim;
    const uint64_t plane = (uint64_t)c.block_size * width;
    const uint64_t block_elems = 2ull * c.layers * plane;
    std::uniform_real_distribution<float> u(-c.mag, c.mag);
    std::vector<float> k(positions * width), v(positions * width), q((size_t)c.n * c.n_heads * c.head_dim);
    for (auto& x : k) x = u(rng);
    for (auto& x : v) x = u(rng);
    for (auto& x : q) x = u(rng);
    // Scattered table; unused pool memory is NaN so a stray read poisons the output.
    std::vector<unsigned> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<unsigned> table(perm.begin(), perm.begin() + blocks);
    std::vector<float> pool(num_blocks * block_elems, std::nanf(""));
    for (unsigned t = 0; t < positions; ++t) {
        const uint64_t base = table[t / c.block_size] * block_elems + (t % c.block_size) * width;
        for (uint64_t e = 0; e < width; ++e) {
            pool[base + 2ull * c.layer * plane + e] = k[t * width + e];
            pool[base + (2ull * c.layer + 1) * plane + e] = v[t * width + e];
        }
    }
    const float scale = 1.0f / std::sqrt((float)c.head_dim);
    const unsigned hpb = hpb_for(c.n_heads / c.kv_heads);
    const unsigned chunk = std::max(1u, std::min(c.chunk, positions));
    const unsigned splits = (positions + chunk - 1) / chunk;
    std::vector<float> out(q.size(), std::nanf(""));
    std::vector<float> pacc((size_t)c.n * c.n_heads * splits * c.head_dim, std::nanf(""));
    std::vector<float> pml((size_t)c.n * c.n_heads * splits * 2, std::nanf(""));
    std::vector<float> out_direct(q.size(), std::nanf(""));
    emu_launch(dim3{c.n * (c.n_heads / hpb), splits, 1}, dim3{KVX_SK_THREADS, 1, 1}, kvx_paged_attention_splitk_f32,
               (const float*)q.data(), (const float*)pool.data(), (const unsigned*)table.data(),
               splits == 1 ? out.data() : out_direct.data(), pacc.data(), pml.data(), c.n_heads, c.kv_heads,
               c.head_dim, c.block_size, (unsigned long long)block_elems, (unsigned long long)plane, c.layer,
               c.index_pos, hpb, chunk, splits, scale);
    if (splits > 1) {
        emu_launch(dim3{c.n * c.n_heads, 1, 1}, dim3{KVX_SK_THREADS, 1, 1}, kvx_splitk_combine_f32,
                   (const float*)pacc.data(), (const float*)pml.data(), out.data(), c.head_dim, splits);
        for (float x : out_direct)  // with splits > 1 the direct output must stay untouched
            if (!std::isnan(x)) { std::printf("FAIL: out written directly with splits > 1\n"); return false; }
    }
    const unsigned g = c.n_heads / c.kv_heads;
    double max_err = 0;
    bool ok = true;
    for (unsigned i = 0; i < c.n; ++i)
        for (unsigned h = 0; h < c.n_heads; ++h) {
            const unsigned kvh = h / g, len = c.index_pos + i + 1;
            const float* qv = &q[((size_t)i * c.n_heads + h) * c.head_dim];
            std::vector<double> s(len);
            double m = -INFINITY;
            for (unsigned t = 0; t < len; ++t) {
                double d = 0;
                for (unsigned e = 0; e < c.head_dim; ++e) d += (double)qv[e] * k[t * width + kvh * c.head_dim + e];
                s[t] = d * scale;
                m = std::max(m, s[t]);
            }
            double sum = 0;
            for (auto& x : s) sum += (x = std::exp(x - m));
            for (unsigned e = 0; e < c.head_dim; ++e) {
                double a = 0;
                for (unsigned t = 0; t < len; ++t) a += s[t] * v[t * width + kvh * c.head_dim + e];
                a /= sum;
                const double got = out[((size_t)i * c.n_heads + h) * c.head_dim + e];
                const double err = std::fabs(got - a);
                max_err = std::max(max_err, std::isnan(got) ? INFINITY : err);
                if (!(err <= 1e-4 * c.mag + 1e-3 * std::fabs(a))) ok = false;
            }
        }
    *worst = std::max(*worst, max_err / c.mag);
    std::printf("%s heads %u/%u hd %u bs %u layer %u/%u index_pos %u n %u chunk %u splits %u hpb %u mag %g: max abs err %.3g\n",
                ok ? "ok  " : "FAIL", c.n_heads, c.kv_heads, c.head_dim, c.block_size, c.layer, c.layers, c.index_pos,
                c.n, chunk, splits, hpb, c.mag, max_err);
    return ok;
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::mt19937 rng(20261208);
    std::vector<Case> cases;
    const unsigned heads[][3] = {{4, 4, 64}, {15, 5, 64}, {32, 8, 64}, {8, 1, 128}, {6, 2, 80}, {4, 2, 256}, {7, 7, 48}, {6, 3, 32}};
    for (auto& h : heads)
        for (unsigned bs : {1u, 16u, 32u})
            for (unsigned len : {1u, bs + 1, 2 * bs + 3, 129u})
                for (unsigned chunk : {1000000u, 7u, 64u})
                    cases.push_back({h[0], h[1], h[2], bs, 1, 0, len - 1, 1, chunk, 1.0f});
    // Prefill from 0 and chunked prefill (causal; later splits are empty for early queries).
    for (unsigned chunk : {1000000u, 5u, 16u}) {
        cases.push_back({15, 5, 64, 16, 2, 1, 0, 37, chunk, 1.0f});
        cases.push_back({32, 8, 64, 16, 2, 0, 50, 20, chunk, 1.0f});
        cases.push_back({8, 1, 128, 4, 1, 0, 3, 9, chunk, 1.0f});
    }
    // Large scores: the online softmax must not overflow.
    cases.push_back({15, 5, 64, 16, 1, 0, 300, 1, 64, 30.0f});
    cases.push_back({4, 4, 64, 16, 1, 0, 0, 33, 7, 30.0f});
    // Long decode beyond the reference kernel's 12,288-position ceiling (split), and a long
    // single-split walk (each emulated shuffle is two OS-thread barriers, so kept moderate).
    cases.push_back({15, 5, 64, 16, 1, 0, 13000, 1, 1024, 1.0f});
    cases.push_back({32, 8, 64, 32, 1, 0, 3000, 1, 1000000, 1.0f});
    bool all = true;
    double worst = 0;
    for (auto& c : cases) all = run(c, rng, &worst) && all;
    std::printf("%zu cases, %s; worst max abs err / magnitude %.3g\n", cases.size(), all ? "all passed" : "FAILURES", worst);
    return all ? 0 : 1;
}
