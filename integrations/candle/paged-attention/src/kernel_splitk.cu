// Paged attention, split-K with online softmax ("split-K" algorithm), for f32, f16 and int8 pools
// (entry points kvx_paged_attention_splitk_{f32,f16,i8}; one templated body, dequantization in
// registers at load time: f16 -> f32 conversion, int8 q * scale with one f32 scale per (slot, kv
// head) vector as in KVCacheX's int8-absmax-token-head format). Same contract as
// kernel.cu (the reference kernel, kept as the oracle): for query position i (absolute position
// index_pos + i) and head h,
//   out[i, h, :] = softmax_t(scale * q[i, h, :] . K[t, kvh, :]) @ V[t, kvh, :],  t = 0 ..= index_pos + i,
// with the same KVCacheX pool layout and grouped-query mapping kvh = h / (n_heads / kv_heads).
//
// Differences from the reference kernel:
// * The attended positions are cut into `splits` chunks of `chunk` positions (blockIdx.y), so a
//   single decode query fills the GPU instead of using one thread block per head.
// * Each warp walks positions with an online softmax (running max m, sum l, accumulator acc):
//   nothing per position is kept, so there is no context-length ceiling and no shared-memory
//   score array.
// * Lanes split head_dim (element d = lane + 32 * j), so every K and V row is read coalesced.
// * One thread block serves `hpb` query heads that share a kv head (GQA): each K/V row is read
//   once for all of them.
// * Warps of a block are merged in shared memory. With splits == 1 the block writes `out`
//   directly; otherwise it writes (m, l, acc) partials and kvx_splitk_combine_f32 merges them.
//
// The host wrapper validates every index this kernel can form, guarantees hpb divides
// n_heads / kv_heads, hpb <= KVX_SK_MAX_HPB, head_dim <= 32 * KVX_SK_MAX_DPL, and sizes the
// partial buffers as [n, n_heads, splits, head_dim] and [n, n_heads, splits, 2].

#define KVX_SK_THREADS 128
#define KVX_SK_WARPS 4
#define KVX_SK_MAX_HPB 4
#define KVX_SK_MAX_DPL 8
#define KVX_SK_MAX_HEAD_DIM (32 * KVX_SK_MAX_DPL)
#define KVX_NEG_INF __int_as_float(0xff800000)

// Weight of a partial with running max m_part when the merged max is m_all. A partial that saw
// no positions has m_part = -inf and weight 0 (also when m_all is -inf, where expf would give NaN).
__device__ __forceinline__ float kvx_sk_weight(float m_part, float m_all) {
    return m_part == KVX_NEG_INF ? 0.0f : expf(m_part - m_all);
}

// Pool element formats (template argument of the body).
#define KVX_FMT_F32 0
#define KVX_FMT_F16 1
#define KVX_FMT_I8 2

// IEEE binary16 bits -> f32 (exact).
__device__ __forceinline__ float kvx_h2f(unsigned short h) {
#if defined(KVX_EMULATION)
    return kvx_emu_h2f(h);
#else
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
#endif
}

// f32 -> IEEE binary16 bits, round to nearest even (overflow gives +-inf).
__device__ __forceinline__ unsigned short kvx_f2h(float f) {
#if defined(KVX_EMULATION)
    return kvx_emu_f2h(f);
#else
    unsigned short h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
#endif
}

template <int FMT>
__device__ __forceinline__ float kvx_ld(const void* __restrict__ p, unsigned long long i) {
    if (FMT == KVX_FMT_F32) return static_cast<const float*>(p)[i];
    if (FMT == KVX_FMT_F16) return kvx_h2f(static_cast<const unsigned short*>(p)[i]);
    return (float)static_cast<const signed char*>(p)[i];
}

template <int FMT>
__device__ __forceinline__ void kvx_splitk_body(
    const float* __restrict__ q,                 // [n, n_heads, head_dim]
    const void* __restrict__ pool,               // the whole KVCacheX pool (element type FMT)
    const float* __restrict__ scales,            // int8 only: one scale per head vector, else unused
    const unsigned int* __restrict__ table,      // block ids of the sequence, position order
    float* __restrict__ out,                     // [n, n_heads, head_dim], written when splits == 1
    float* __restrict__ part_acc,                // [n, n_heads, splits, head_dim], when splits > 1
    float* __restrict__ part_ml,                 // [n, n_heads, splits, 2] = (m, l), when splits > 1
    unsigned int n_heads,
    unsigned int kv_heads,
    unsigned int head_dim,
    unsigned int block_size,
    unsigned long long block_elems,
    unsigned long long plane_elems,
    unsigned int layer,
    unsigned int index_pos,
    unsigned int hpb,                            // query heads per thread block
    unsigned int chunk,                          // positions per split
    unsigned int splits,
    float scale)
{
    __shared__ float sm_m[KVX_SK_WARPS][KVX_SK_MAX_HPB];
    __shared__ float sm_l[KVX_SK_WARPS][KVX_SK_MAX_HPB];
    __shared__ float sm_acc[KVX_SK_WARPS][KVX_SK_MAX_HPB][KVX_SK_MAX_HEAD_DIM];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int groups = n_heads / hpb;
    const unsigned int i = blockIdx.x / groups;
    const unsigned int h0 = (blockIdx.x % groups) * hpb;
    const unsigned int kvh = h0 / (n_heads / kv_heads);
    const unsigned int split = blockIdx.y;
    const unsigned int len = index_pos + i + 1;          // causal: positions 0 ..= index_pos + i
    // 64-bit so start + chunk cannot wrap (the host also caps positions at 2^31).
    const unsigned long long start64 = (unsigned long long)split * chunk;
    const unsigned int start = (unsigned int)min(start64, (unsigned long long)len);  // len: empty split
    const unsigned int end = (unsigned int)min(start64 + chunk, (unsigned long long)len);
    const unsigned long long width = (unsigned long long)kv_heads * head_dim;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    const unsigned long long v_plane = k_plane + plane_elems;
    const unsigned long long head_off = (unsigned long long)kvh * head_dim;
    // int8 scale offsets in head vectors (block_elems and plane_elems are multiples of head_dim).
    const unsigned long long vecs_per_block = FMT == KVX_FMT_I8 ? block_elems / head_dim : 0;
    const unsigned long long k_plane_vecs = FMT == KVX_FMT_I8 ? k_plane / head_dim : 0;
    const unsigned long long v_plane_vecs = FMT == KVX_FMT_I8 ? v_plane / head_dim : 0;

    // Queries of this block's heads, pre-scaled, spread over lanes.
    float qr[KVX_SK_MAX_HPB][KVX_SK_MAX_DPL];
    float acc[KVX_SK_MAX_HPB][KVX_SK_MAX_DPL];
    float m[KVX_SK_MAX_HPB];
    float l[KVX_SK_MAX_HPB];
#pragma unroll
    for (unsigned int g = 0; g < KVX_SK_MAX_HPB; ++g) {
        m[g] = KVX_NEG_INF;
        l[g] = 0.0f;
#pragma unroll
        for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
            const unsigned int d = lane + 32u * j;
            acc[g][j] = 0.0f;
            qr[g][j] = (g < hpb && d < head_dim)
                ? q[((unsigned long long)i * n_heads + h0 + g) * head_dim + d] * scale
                : 0.0f;
        }
    }

    for (unsigned int t = start + warp; t < end; t += KVX_SK_WARPS) {
        const unsigned long long blk = table[t / block_size];
        const unsigned long long base = blk * block_elems
            + (unsigned long long)(t % block_size) * width + head_off;
        const unsigned long long kb = base + k_plane;
        const unsigned long long vb = base + v_plane;
        float kr[KVX_SK_MAX_DPL];
        float vr[KVX_SK_MAX_DPL];
#pragma unroll
        for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
            const unsigned int d = lane + 32u * j;
            kr[j] = d < head_dim ? kvx_ld<FMT>(pool, kb + d) : 0.0f;
            vr[j] = d < head_dim ? kvx_ld<FMT>(pool, vb + d) : 0.0f;
        }
        if (FMT == KVX_FMT_I8) {
            // Scale index = element index / head_dim; every term of the element index is a
            // multiple of head_dim, so it is formed without a 64-bit division per position.
            const unsigned long long sv = blk * vecs_per_block
                + (unsigned long long)(t % block_size) * kv_heads + kvh;
            const float ks = scales[sv + k_plane_vecs];
            const float vs = scales[sv + v_plane_vecs];
#pragma unroll
            for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
                kr[j] *= ks;
                vr[j] *= vs;
            }
        }
#pragma unroll
        for (unsigned int g = 0; g < KVX_SK_MAX_HPB; ++g) {
            if (g < hpb) {
                float s = 0.0f;
#pragma unroll
                for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
                    s += qr[g][j] * kr[j];
                }
                // Every lane ends with the full dot product.
#pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1) {
                    s += __shfl_xor_sync(0xffffffffu, s, o);
                }
                const float m_new = fmaxf(m[g], s);
                const float corr = kvx_sk_weight(m[g], m_new);
                const float p = expf(s - m_new);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
                    acc[g][j] = acc[g][j] * corr + p * vr[j];
                }
                m[g] = m_new;
            }
        }
    }

    // Merge the warps of this block.
#pragma unroll
    for (unsigned int g = 0; g < KVX_SK_MAX_HPB; ++g) {
        if (g < hpb) {
            if (lane == 0) {
                sm_m[warp][g] = m[g];
                sm_l[warp][g] = l[g];
            }
#pragma unroll
            for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
                const unsigned int d = lane + 32u * j;
                if (d < head_dim) {
                    sm_acc[warp][g][d] = acc[g][j];
                }
            }
        }
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < hpb * head_dim; idx += KVX_SK_THREADS) {
        const unsigned int g = idx / head_dim;
        const unsigned int d = idx % head_dim;
        float m_all = KVX_NEG_INF;
        for (unsigned int w = 0; w < KVX_SK_WARPS; ++w) {
            m_all = fmaxf(m_all, sm_m[w][g]);
        }
        float l_all = 0.0f;
        float a_all = 0.0f;
        for (unsigned int w = 0; w < KVX_SK_WARPS; ++w) {
            const float wt = kvx_sk_weight(sm_m[w][g], m_all);
            l_all += sm_l[w][g] * wt;
            a_all += sm_acc[w][g][d] * wt;
        }
        const unsigned long long row = (unsigned long long)i * n_heads + h0 + g;
        if (splits == 1) {
            out[row * head_dim + d] = a_all / l_all;
        } else {
            const unsigned long long p = row * splits + split;
            part_acc[p * head_dim + d] = a_all;
            if (d == 0) {
                part_ml[2 * p] = m_all;
                part_ml[2 * p + 1] = l_all;
            }
        }
    }
}

#define KVX_SK_PARAMS                                                                            \
    float* __restrict__ out, float* __restrict__ part_acc, float* __restrict__ part_ml,             \
    unsigned int n_heads, unsigned int kv_heads, unsigned int head_dim, unsigned int block_size,  \
    unsigned long long block_elems, unsigned long long plane_elems, unsigned int layer,            \
    unsigned int index_pos, unsigned int hpb, unsigned int chunk, unsigned int splits, float scale
#define KVX_SK_ARGS                                                                              \
    out, part_acc, part_ml, n_heads, kv_heads, head_dim, block_size, block_elems, plane_elems,     \
    layer, index_pos, hpb, chunk, splits, scale

extern "C" __global__ void kvx_paged_attention_splitk_f32(
    const float* __restrict__ q, const float* __restrict__ pool,
    const unsigned int* __restrict__ table, KVX_SK_PARAMS) {
    kvx_splitk_body<KVX_FMT_F32>(q, pool, nullptr, table, KVX_SK_ARGS);
}

extern "C" __global__ void kvx_paged_attention_splitk_f16(
    const float* __restrict__ q, const unsigned short* __restrict__ pool,
    const unsigned int* __restrict__ table, KVX_SK_PARAMS) {
    kvx_splitk_body<KVX_FMT_F16>(q, pool, nullptr, table, KVX_SK_ARGS);
}

extern "C" __global__ void kvx_paged_attention_splitk_i8(
    const float* __restrict__ q, const signed char* __restrict__ pool,
    const float* __restrict__ scales, const unsigned int* __restrict__ table, KVX_SK_PARAMS) {
    kvx_splitk_body<KVX_FMT_I8>(q, pool, scales, table, KVX_SK_ARGS);
}

// Merges the split partials: one thread block of KVX_SK_THREADS threads per (query, head).
extern "C" __global__ void kvx_splitk_combine_f32(
    const float* __restrict__ part_acc,          // [n, n_heads, splits, head_dim]
    const float* __restrict__ part_ml,           // [n, n_heads, splits, 2]
    float* __restrict__ out,                     // [n, n_heads, head_dim]
    unsigned int head_dim,
    unsigned int splits)
{
    const unsigned long long row = blockIdx.x;
    const float* ml = part_ml + row * splits * 2;
    float m_all = KVX_NEG_INF;
    for (unsigned int s = 0; s < splits; ++s) {
        m_all = fmaxf(m_all, ml[2 * s]);
    }
    float l_all = 0.0f;
    for (unsigned int s = 0; s < splits; ++s) {
        l_all += ml[2 * s + 1] * kvx_sk_weight(ml[2 * s], m_all);
    }
    const float inv = 1.0f / l_all;
    for (unsigned int d = threadIdx.x; d < head_dim; d += KVX_SK_THREADS) {
        float a = 0.0f;
        for (unsigned int s = 0; s < splits; ++s) {
            a += part_acc[(row * splits + s) * head_dim + d] * kvx_sk_weight(ml[2 * s], m_all);
        }
        out[row * head_dim + d] = a * inv;
    }
}

// Device-side writes into an f16 or int8 pool: K and V rows of `n` consecutive positions starting
// at absolute position pos0 ([n, kv_heads * head_dim] f32 each, contiguous), through the
// sequence's block table, into layer `layer`. The host validates every index (see lib.rs).

// f16: one thread per element of K and V; round to nearest even (same rule as KVCacheX's host
// codec; out-of-range values become +-inf here, where the host codec would reject them).
extern "C" __global__ void kvx_write_kv_f16(
    const float* __restrict__ k, const float* __restrict__ v, unsigned short* __restrict__ pool,
    const unsigned int* __restrict__ table, unsigned int n, unsigned int pos0, unsigned int width,
    unsigned int block_size, unsigned long long block_elems, unsigned long long plane_elems,
    unsigned int layer) {
    const unsigned long long total = (unsigned long long)n * width;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned int t = pos0 + (unsigned int)(idx / width);
        const unsigned int e = (unsigned int)(idx % width);
        const unsigned long long dst = (unsigned long long)table[t / block_size] * block_elems
            + (unsigned long long)(t % block_size) * width + e + k_plane;
        pool[dst] = kvx_f2h(k[idx]);
        pool[dst + plane_elems] = kvx_f2h(v[idx]);
    }
}

// int8 (int8-absmax-token-head): one warp per (position, kv head, plane): s = max|x| / 127,
// q = clamp(round(x * (127 / max|x|)), -127, 127) with roundf = round half away from zero, the
// operations of KVCacheX's host encode_int8; a vector with max|x| < 127 * FLT_MIN stores s = 0, q = 0.
#define KVX_WR_THREADS 128
extern "C" __global__ void kvx_write_kv_i8(
    const float* __restrict__ k, const float* __restrict__ v, signed char* __restrict__ pool,
    float* __restrict__ scales, const unsigned int* __restrict__ table, unsigned int n,
    unsigned int pos0, unsigned int kv_heads, unsigned int head_dim, unsigned int block_size,
    unsigned long long block_elems, unsigned long long plane_elems, unsigned int layer) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned long long warps = (unsigned long long)n * kv_heads * 2ull;
    const unsigned long long width = (unsigned long long)kv_heads * head_dim;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    for (unsigned long long w = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32u; w < warps;
         w += ((unsigned long long)gridDim.x * blockDim.x) / 32u) {
        const unsigned int which = (unsigned int)(w & 1ull);            // 0 = K, 1 = V
        const unsigned long long hv = w >> 1;
        const unsigned int i = (unsigned int)(hv / kv_heads), kvh = (unsigned int)(hv % kv_heads);
        const float* src = (which ? v : k) + (unsigned long long)i * width + (unsigned long long)kvh * head_dim;
        float amax = 0.0f;
        for (unsigned int d = lane; d < head_dim; d += 32u) amax = fmaxf(amax, fabsf(src[d]));
#pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const unsigned int t = pos0 + i;
        const unsigned long long dst = (unsigned long long)table[t / block_size] * block_elems
            + (unsigned long long)(t % block_size) * width + (unsigned long long)kvh * head_dim + k_plane
            + (which ? plane_elems : 0ull);
        if (amax < 127.0f * 1.17549435e-38f) {
            for (unsigned int d = lane; d < head_dim; d += 32u) pool[dst + d] = 0;
            if (lane == 0) scales[dst / head_dim] = 0.0f;
        } else {
            const float inv = 127.0f / amax;
            for (unsigned int d = lane; d < head_dim; d += 32u) {
                const float r = fminf(fmaxf(roundf(src[d] * inv), -127.0f), 127.0f);
                pool[dst + d] = (signed char)r;
            }
            if (lane == 0) scales[dst / head_dim] = amax / 127.0f;
        }
    }
}
