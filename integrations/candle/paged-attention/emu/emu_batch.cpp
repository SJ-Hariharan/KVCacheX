// Runs src/kernel_batch.cu (batched paged decode + batched writes) under emu/cuda_emu.hpp:
//  1. kvx_batch_write_{f32,f16,i8}: every written slot bit-exact against the host codecs (f16 round
//     to nearest even, int8-absmax-token-head as quant.rs), rows marked "no write" untouched, and
//     every other pool element unchanged (snapshot compare);
//  2. kvx_batch_decode_{f32,f16,i8}_d{64,128,256} (+ kvx_batch_combine_f32) against a
//     double-precision dense reference over the DECODED pool values, read through each sequence's
//     own page list (shared prefix pages, shuffled block ids, 15/16/17 boundaries, ragged lengths);
//  3. differential: the same rows through the single-sequence kernel kvx_paged_attention_splitk_*
//     of src/kernel_splitk.cu (the oracle the runtime falls back to).
// Build and run: emu/run_emu.sh. Exit status 0 only if every check passes.
#include "cuda_emu.hpp"
#include "../src/kernel_splitk.cu"
#include "../src/kernel_batch.cu"

#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>

struct BCase {
    unsigned n_heads, kv_heads, head_dim, block_size, layers, layer;
    std::vector<unsigned> lens;   // attended positions per sequence (new row included)
    unsigned shared_pages;        // leading pages shared by every sequence
    unsigned chunk;               // positions per split
    bool skip_odd_writes;         // odd sequences: position already stored (wpos = NO_WRITE)
    float mag;
};

static unsigned hpb_for(unsigned g) {
    for (unsigned h = KVX_B_MAX_HPB; h > 1; --h)
        if (g % h == 0) return h;
    return 1;
}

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
struct Pool {
    unsigned head_dim;
    std::vector<float> f32;
    std::vector<unsigned short> f16;
    std::vector<signed char> q;
    std::vector<float> s;
    Pool(uint64_t total, unsigned hd) : head_dim(hd) {
        if (FMT == KVX_B_F32) f32.assign(total, std::nanf(""));
        if (FMT == KVX_B_F16) f16.assign(total, 0x7e00);
        if (FMT == KVX_B_I8) { q.assign(total, -128); s.assign(total / hd, std::nanf("")); }
    }
    // Host codec write of one head vector at element offset `vb` (a multiple of head_dim).
    void put(uint64_t vb, const float* x) {
        if (FMT == KVX_B_F32) for (unsigned e = 0; e < head_dim; ++e) f32[vb + e] = x[e];
        if (FMT == KVX_B_F16) for (unsigned e = 0; e < head_dim; ++e) f16[vb + e] = kvx_emu_f2h(x[e]);
        if (FMT == KVX_B_I8) quant_ref(x, head_dim, &q[vb], &s[vb / head_dim]);
    }
    double get(uint64_t i) const {
        if (FMT == KVX_B_F32) return f32[i];
        if (FMT == KVX_B_F16) return kvx_emu_h2f(f16[i]);
        return (double)q[i] * s[i / head_dim];
    }
    bool same(const Pool& o) const {
        auto eqf = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
        };
        return eqf(f32, o.f32) && f16 == o.f16 && q == o.q && eqf(s, o.s);
    }
};

static const char* fmt_name(int f) { return f == KVX_B_F32 ? "f32" : f == KVX_B_F16 ? "f16" : "i8 "; }

template <int FMT, int DPL>
static bool run(const BCase& c, std::mt19937& rng, double* worst, double* worst_diff) {
    const unsigned B = (unsigned)c.lens.size();
    const unsigned bs = c.block_size, hd = c.head_dim;
    const uint64_t width = (uint64_t)c.kv_heads * hd;
    const uint64_t plane = (uint64_t)bs * width;
    const uint64_t block_elems = 2ull * c.layers * plane;
    // ---- page tables: `shared_pages` common pages, then private pages, shuffled ids ----
    unsigned private_total = 0;
    std::vector<unsigned> need(B);
    for (unsigned b = 0; b < B; ++b) {
        need[b] = (c.lens[b] + bs - 1) / bs;
        if (need[b] <= c.shared_pages || c.lens[b] <= c.shared_pages * bs) {
            std::printf("bad case: sequence %u does not extend past the shared pages\n", b);
            return false;
        }
        private_total += need[b] - c.shared_pages;
    }
    const unsigned num_blocks = c.shared_pages + private_total + 3;
    const uint64_t total = num_blocks * block_elems;
    std::vector<unsigned> perm(num_blocks);
    std::iota(perm.begin(), perm.end(), 0u);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<unsigned> plan(3 * B + 1, 0);
    unsigned next = c.shared_pages;
    std::vector<std::vector<unsigned>> tables(B);
    for (unsigned b = 0; b < B; ++b) {
        for (unsigned p = 0; p < c.shared_pages; ++p) tables[b].push_back(perm[p]);
        for (unsigned p = c.shared_pages; p < need[b]; ++p) tables[b].push_back(perm[next++]);
        // One spare trailing entry the kernels must not need: the plan may cover more than lens.
        if (b % 3 == 2) tables[b].push_back(perm[num_blocks - 1]);
    }
    for (unsigned b = 0; b < B; ++b) plan[b + 1] = plan[b] + (unsigned)tables[b].size();
    for (unsigned b = 0; b < B; ++b) {
        plan[B + 1 + b] = c.lens[b];
        plan[2 * B + 1 + b] = (c.skip_odd_writes && b % 2) ? KVX_B_NO_WRITE : c.lens[b] - 1;
    }
    for (unsigned b = 0; b < B; ++b) plan.insert(plan.end(), tables[b].begin(), tables[b].end());

    // ---- pool: past positions written with the host codec (shared pages once) ----
    std::uniform_real_distribution<float> u(-c.mag, c.mag);
    Pool<FMT> pool(total, hd);
    std::vector<float> x(hd);
    auto slot = [&](unsigned b, unsigned t, unsigned which, unsigned h) {
        return (uint64_t)tables[b][t / bs] * block_elems + (uint64_t)(t % bs) * width
            + (2ull * c.layer + which) * plane + (uint64_t)h * hd;
    };
    for (unsigned b = 0; b < B; ++b)
        for (unsigned t = (b == 0 ? 0 : c.shared_pages * bs); t + 1 < c.lens[b]; ++t)
            for (unsigned which = 0; which < 2; ++which)
                for (unsigned h = 0; h < c.kv_heads; ++h) {
                    for (auto& e : x) e = u(rng);
                    if (t == 0 && h == 0 && which == 0) std::fill(x.begin(), x.end(), 0.0f);  // int8 zero rule
                    pool.put(slot(b, t, which, h), x.data());
                }
    // Other layers' planes hold noise the kernels must not read.
    for (unsigned b = 0; b < B; ++b)
        for (unsigned l = 0; l < c.layers; ++l) {
            if (l == c.layer) continue;
            for (unsigned h = 0; h < c.kv_heads; ++h) {
                for (auto& e : x) e = 1e6f;
                pool.put((uint64_t)tables[b][0] * block_elems + 2ull * l * plane + (uint64_t)h * hd, x.data());
            }
        }

    // ---- new rows; skipped rows are already stored (written by the host codec here) ----
    std::vector<float> kn(B * width), vn(B * width), q((size_t)B * c.n_heads * hd);
    for (auto& e : kn) e = u(rng);
    for (unsigned e = 0; e < hd; ++e) kn[e] *= 1e-37f;  // int8 and f16 store zeros
    for (auto& e : vn) e = u(rng);
    for (auto& e : q) e = u(rng);
    for (unsigned b = 0; b < B; ++b) {
        if (plan[2 * B + 1 + b] != KVX_B_NO_WRITE) continue;
        for (unsigned h = 0; h < c.kv_heads; ++h) {
            pool.put(slot(b, c.lens[b] - 1, 0, h), &kn[b * width + h * hd]);
            pool.put(slot(b, c.lens[b] - 1, 1, h), &vn[b * width + h * hd]);
        }
    }
    Pool<FMT> before = pool;
    const unsigned w32 = (unsigned)width;
    if (FMT == KVX_B_I8) {
        emu_launch(dim3{2, 1, 1}, dim3{128, 1, 1}, kvx_batch_write_i8, (const float*)kn.data(), (const float*)vn.data(),
                   pool.q.data(), pool.s.data(), hd, (const unsigned*)plan.data(), B, w32, bs,
                   (unsigned long long)block_elems, (unsigned long long)plane, c.layer);
    } else if (FMT == KVX_B_F16) {
        emu_launch(dim3{3, 1, 1}, dim3{64, 1, 1}, kvx_batch_write_f16, (const float*)kn.data(), (const float*)vn.data(),
                   pool.f16.data(), (const unsigned*)plan.data(), B, w32, bs, (unsigned long long)block_elems,
                   (unsigned long long)plane, c.layer);
    } else {
        emu_launch(dim3{3, 1, 1}, dim3{64, 1, 1}, kvx_batch_write_f32, (const float*)kn.data(), (const float*)vn.data(),
                   pool.f32.data(), (const unsigned*)plan.data(), B, w32, bs, (unsigned long long)block_elems,
                   (unsigned long long)plane, c.layer);
    }
    // Expected pool = before + host-codec writes of the written rows; everything else identical.
    Pool<FMT> want = before;
    for (unsigned b = 0; b < B; ++b) {
        if (plan[2 * B + 1 + b] == KVX_B_NO_WRITE) continue;
        for (unsigned h = 0; h < c.kv_heads; ++h) {
            want.put(slot(b, c.lens[b] - 1, 0, h), &kn[b * width + h * hd]);
            want.put(slot(b, c.lens[b] - 1, 1, h), &vn[b * width + h * hd]);
        }
    }
    bool ok = pool.same(want);
    if (!ok) {
        std::printf("FAIL write %s B %u heads %u/%u hd %u bs %u\n", fmt_name(FMT), B, c.n_heads, c.kv_heads, hd, bs);
        return false;
    }

    // ---- batched decode ----
    const float scale = 1.0f / std::sqrt((float)hd);
    const unsigned hpb = hpb_for(c.n_heads / c.kv_heads);
    const unsigned max_len = *std::max_element(c.lens.begin(), c.lens.end());
    const unsigned chunk = std::max(1u, std::min(c.chunk, max_len));
    const unsigned splits = (max_len + chunk - 1) / chunk;
    std::vector<float> out(q.size(), std::nanf("")), direct(q.size(), std::nanf(""));
    std::vector<float> pacc((size_t)B * c.n_heads * splits * hd, std::nanf(""));
    std::vector<float> pml((size_t)B * c.n_heads * splits * 2, std::nanf(""));
    float* o = splits == 1 ? out.data() : direct.data();
    const dim3 grid{B * (c.n_heads / hpb), splits, 1}, blk{KVX_B_THREADS, 1, 1};
    const void* pp = FMT == KVX_B_F32 ? (const void*)pool.f32.data()
                   : FMT == KVX_B_F16 ? (const void*)pool.f16.data() : (const void*)pool.q.data();
    auto launch = [&](auto kernel, auto ptr) {
        emu_launch(grid, blk, kernel, (const float*)q.data(), ptr, (const float*)pool.s.data(),
                   (const unsigned*)plan.data(), o, pacc.data(), pml.data(), B, c.n_heads, c.kv_heads, bs,
                   (unsigned long long)block_elems, (unsigned long long)plane, c.layer, hpb, chunk, splits, scale,
                   (unsigned)((c.lens.size() + c.chunk) % 2));  // about half the cases: sequence-fastest order
    };
    if (FMT == KVX_B_F32) {
        auto k = DPL == 2 ? kvx_batch_decode_f32_d64 : DPL == 4 ? kvx_batch_decode_f32_d128 : kvx_batch_decode_f32_d256;
        launch(k, (const float*)pp);
    } else if (FMT == KVX_B_F16) {
        auto k = DPL == 2 ? kvx_batch_decode_f16_d64 : DPL == 4 ? kvx_batch_decode_f16_d128 : kvx_batch_decode_f16_d256;
        launch(k, (const unsigned short*)pp);
    } else {
        auto k = DPL == 2 ? kvx_batch_decode_i8_d64 : DPL == 4 ? kvx_batch_decode_i8_d128 : kvx_batch_decode_i8_d256;
        launch(k, (const signed char*)pp);
    }
    if (splits > 1) {
        emu_launch(dim3{B * c.n_heads, 1, 1}, blk, kvx_batch_combine_f32, (const float*)pacc.data(),
                   (const float*)pml.data(), out.data(), hd, splits);
        for (float e : direct)
            if (!std::isnan(e)) { std::printf("FAIL: out written directly with splits > 1\n"); return false; }
    }

    // ---- reference over decoded values + differential vs the single-sequence kernel ----
    const unsigned g = c.n_heads / c.kv_heads;
    double max_err = 0, max_diff = 0;
    for (unsigned b = 0; b < B; ++b) {
        const unsigned len = c.lens[b];
        // Single-sequence split-K kernel (oracle) for this row.
        std::vector<float> o1((size_t)c.n_heads * hd, std::nanf(""));
        const unsigned shpb = std::min(hpb_for(g), (unsigned)KVX_SK_MAX_HPB);
        const unsigned sch = std::max(1u, std::min(c.chunk, len));
        const unsigned ssp = (len + sch - 1) / sch;
        std::vector<float> sacc((size_t)c.n_heads * ssp * hd), sml((size_t)c.n_heads * ssp * 2), sdir(o1.size());
        float* so = ssp == 1 ? o1.data() : sdir.data();
        const dim3 sgrid{c.n_heads / shpb, ssp, 1}, sblk{KVX_SK_THREADS, 1, 1};
        const float* qb = &q[(size_t)b * c.n_heads * hd];
        const unsigned* tb = tables[b].data();
        if (FMT == KVX_B_F32)
            emu_launch(sgrid, sblk, kvx_paged_attention_splitk_f32, qb, (const float*)pp, tb, so, sacc.data(), sml.data(),
                       c.n_heads, c.kv_heads, hd, bs, (unsigned long long)block_elems, (unsigned long long)plane,
                       c.layer, len - 1, shpb, sch, ssp, scale);
        else if (FMT == KVX_B_F16)
            emu_launch(sgrid, sblk, kvx_paged_attention_splitk_f16, qb, (const unsigned short*)pp, tb, so, sacc.data(),
                       sml.data(), c.n_heads, c.kv_heads, hd, bs, (unsigned long long)block_elems,
                       (unsigned long long)plane, c.layer, len - 1, shpb, sch, ssp, scale);
        else
            emu_launch(sgrid, sblk, kvx_paged_attention_splitk_i8, qb, (const signed char*)pp, (const float*)pool.s.data(),
                       tb, so, sacc.data(), sml.data(), c.n_heads, c.kv_heads, hd, bs, (unsigned long long)block_elems,
                       (unsigned long long)plane, c.layer, len - 1, shpb, sch, ssp, scale);
        if (ssp > 1)
            emu_launch(dim3{c.n_heads, 1, 1}, sblk, kvx_splitk_combine_f32, (const float*)sacc.data(),
                       (const float*)sml.data(), o1.data(), hd, ssp);
        for (unsigned h = 0; h < c.n_heads; ++h) {
            const unsigned kvh = h / g;
            const float* qv = &q[((size_t)b * c.n_heads + h) * hd];
            std::vector<double> s(len);
            double m = -INFINITY;
            for (unsigned t = 0; t < len; ++t) {
                double d = 0;
                const uint64_t kb = slot(b, t, 0, kvh);
                for (unsigned e = 0; e < hd; ++e) d += (double)qv[e] * pool.get(kb + e);
                s[t] = d * scale;
                m = std::max(m, s[t]);
            }
            double sum = 0;
            for (auto& e : s) sum += (e = std::exp(e - m));
            for (unsigned e = 0; e < hd; ++e) {
                double a = 0;
                for (unsigned t = 0; t < len; ++t) a += s[t] * pool.get(slot(b, t, 1, kvh) + e);
                a /= sum;
                const double got = out[((size_t)b * c.n_heads + h) * hd + e];
                const double err = std::isnan(got) ? INFINITY : std::fabs(got - a);
                max_err = std::max(max_err, err);
                if (!(err <= 1e-4 * c.mag + 1e-3 * std::fabs(a))) ok = false;
                const double other = o1[(size_t)h * hd + e];
                const double diff = std::isnan(other) ? INFINITY : std::fabs(got - other);
                max_diff = std::max(max_diff, diff);
                if (!(diff <= 1e-4 * c.mag + 1e-4 * std::fabs(other))) ok = false;
            }
        }
    }
    *worst = std::max(*worst, max_err / c.mag);
    *worst_diff = std::max(*worst_diff, max_diff / c.mag);
    std::printf("%s %s B %2u heads %2u/%u hd %3u bs %2u layer %u/%u shared %u chunk %5u splits %3u hpb %u max_len %5u: "
                "ref err %.3g, vs single-seq %.3g\n",
                ok ? "ok  " : "FAIL", fmt_name(FMT), B, c.n_heads, c.kv_heads, hd, bs, c.layer, c.layers, c.shared_pages,
                chunk, splits, hpb, max_len, max_err, max_diff);
    return ok;
}

template <int FMT>
static bool run_any(const BCase& c, std::mt19937& rng, double* w, double* wd) {
    if (c.head_dim == 64) return run<FMT, 2>(c, rng, w, wd);
    if (c.head_dim == 128) return run<FMT, 4>(c, rng, w, wd);
    return run<FMT, 8>(c, rng, w, wd);
}

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::mt19937 rng(20261221);
    std::vector<BCase> cases;
    const unsigned geo[][3] = {{4, 4, 64}, {32, 8, 64}, {32, 8, 128}, {8, 1, 128}, {16, 2, 128}, {4, 2, 256}, {12, 4, 64}};
    for (auto& h : geo) {
        // Batch sizes 1/2/4/8/16; 15/16/17 boundaries; ragged lengths; one split and several.
        cases.push_back({h[0], h[1], h[2], 16, 2, 1, {17}, 0, 1000000, false, 1.0f});
        cases.push_back({h[0], h[1], h[2], 16, 2, 1, {15, 16, 17, 1}, 0, 1000000, true, 1.0f});
        cases.push_back({h[0], h[1], h[2], 16, 2, 0, {33, 48, 49, 100, 17, 64, 65, 2}, 0, 16, false, 1.0f});
        cases.push_back({h[0], h[1], h[2], 16, 3, 2, {40, 41, 47, 48, 49, 33, 120, 35, 36, 37, 38, 39, 50, 51, 52, 64}, 2, 7, true, 1.0f});
        cases.push_back({h[0], h[1], h[2], 1, 2, 1, {5, 9}, 3, 3, false, 1.0f});
    }
    cases.push_back({32, 8, 128, 16, 1, 0, {700, 530, 1200, 513}, 32, 128, false, 1.0f});    // long shared prefix
    cases.push_back({32, 8, 64, 16, 1, 0, {300, 301, 302}, 0, 64, true, 30.0f});            // large magnitude
    cases.push_back({8, 1, 128, 16, 1, 0, {4500, 17}, 0, 512, false, 1.0f});                // very ragged
    double w[3] = {0, 0, 0}, wd[3] = {0, 0, 0};
    bool all = true;
    for (auto& c : cases) all = run_any<KVX_B_F32>(c, rng, &w[0], &wd[0]) && all;
    for (auto& c : cases) all = run_any<KVX_B_F16>(c, rng, &w[1], &wd[1]) && all;
    for (auto& c : cases) all = run_any<KVX_B_I8>(c, rng, &w[2], &wd[2]) && all;
    std::printf("%zu cases x 3 formats, %s; worst err/mag vs f64 ref: f32 %.3g f16 %.3g i8 %.3g; "
                "vs single-seq kernel: f32 %.3g f16 %.3g i8 %.3g\n",
                cases.size(), all ? "all passed" : "FAILURES", w[0], w[1], w[2], wd[0], wd[1], wd[2]);
    return all ? 0 : 1;
}
