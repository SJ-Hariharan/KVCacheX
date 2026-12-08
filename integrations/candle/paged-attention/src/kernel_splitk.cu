// Paged attention, f32, split-K with online softmax ("split-K" algorithm). Same contract as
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

extern "C" __global__ void kvx_paged_attention_splitk_f32(
    const float* __restrict__ q,                 // [n, n_heads, head_dim]
    const float* __restrict__ pool,              // the whole KVCacheX pool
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
        const unsigned long long base = (unsigned long long)table[t / block_size] * block_elems
            + (unsigned long long)(t % block_size) * width + head_off;
        const float* kp = pool + base + k_plane;
        const float* vp = pool + base + v_plane;
        float kr[KVX_SK_MAX_DPL];
        float vr[KVX_SK_MAX_DPL];
#pragma unroll
        for (unsigned int j = 0; j < KVX_SK_MAX_DPL; ++j) {
            const unsigned int d = lane + 32u * j;
            kr[j] = d < head_dim ? kp[d] : 0.0f;
            vr[j] = d < head_dim ? vp[d] : 0.0f;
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
