// Batched paged decode for KVCacheX pools (f32, f16, int8): ONE launch serves one new query row of
// every sequence in a batch, through a flattened ("CSR") page table that the host uploads once per
// scheduler step and reuses for every layer. Entry points:
//   kvx_batch_decode_{f32,f16,i8}_d{64,128,256}   split-K attention, one query row per sequence
//   kvx_batch_combine_f32                          merges the split partials (one block per row)
//   kvx_batch_write_{f32,f16,i8}                   writes each sequence's new K/V row
//
// Contract, for sequence b (0 <= b < n_seqs) and query head h:
//   out[b, h, :] = softmax_t(scale * q[b, h, :] . K_b[t, kvh, :]) @ V_b[t, kvh, :],  t < lens[b]
// where K_b/V_b are read through pages[indptr[b] .. indptr[b + 1]] (block ids in position order),
// kvh = h / (n_heads / kv_heads), and the pool layout is KVCacheX's (block, layer, K/V plane,
// slot, kv head, element), exactly as in kernel_splitk.cu (the single-sequence kernel, which stays
// the oracle and fallback).
//
// The plan buffer (u32) is laid out as
//   [indptr: n_seqs + 1][lens: n_seqs][wpos: n_seqs][pages: indptr[n_seqs]]
// lens[b] = positions sequence b attends (its new row included), wpos[b] = absolute position its
// new K/V row is written to (0xffffffff = do not write: the position is already stored).
//
// Differences from kernel_splitk.cu:
// * Lanes own CONTIGUOUS head-dim slices (d = lane * DPL + j, DPL = head_dim / 32), so a warp
//   reads one K or V row with one vector load per lane (16 B for f32 / f16 at d128, 4 B for int8)
//   instead of DPL strided scalar loads.
// * The next position's K/V are loaded before the current one is consumed (register prefetch).
// * blockIdx.x = b * groups + head group; a split past a short sequence's end writes an empty
//   partial (m = -inf, l = 0), which the combine weighs 0.
//
// The host wrapper (lib.rs) validates the plan (every page id < num_blocks, every page list long
// enough for lens[b] and wpos[b], lens[b] >= 1) and the shapes before any launch.

#define KVX_B_THREADS 128
#define KVX_B_WARPS 4
#define KVX_B_MAX_HPB 4
#define KVX_B_NEG_INF __int_as_float(0xff800000)
#define KVX_B_NO_WRITE 0xffffffffu

#define KVX_B_F32 0
#define KVX_B_F16 1
#define KVX_B_I8 2

__device__ __forceinline__ float kvx_b_weight(float m_part, float m_all) {
    return m_part == KVX_B_NEG_INF ? 0.0f : expf(m_part - m_all);
}

__device__ __forceinline__ float kvx_b_h2f(unsigned short h) {
#if defined(KVX_EMULATION)
    return kvx_emu_h2f(h);
#else
    float f;
    asm("{ cvt.f32.f16 %0, %1; }" : "=f"(f) : "h"(h));
    return f;
#endif
}

__device__ __forceinline__ unsigned short kvx_b_f2h(float f) {
#if defined(KVX_EMULATION)
    return kvx_emu_f2h(f);
#else
    unsigned short h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
#endif
}

// DPL consecutive elements starting at element `off` (a multiple of DPL), dequantized to f32
// (int8: the raw code; the caller applies the scale). One vector load per lane on the GPU.
template <int FMT, int DPL>
__device__ __forceinline__ void kvx_b_load(const void* __restrict__ pool, unsigned long long off, float* r) {
#if defined(KVX_EMULATION)
#pragma unroll
    for (int j = 0; j < DPL; ++j) {
        if (FMT == KVX_B_F32) r[j] = static_cast<const float*>(pool)[off + j];
        else if (FMT == KVX_B_F16) r[j] = kvx_b_h2f(static_cast<const unsigned short*>(pool)[off + j]);
        else r[j] = (float)static_cast<const signed char*>(pool)[off + j];
    }
#else
    if (FMT == KVX_B_F32) {
        const float* p = static_cast<const float*>(pool) + off;
        if (DPL == 2) {
            const float2 a = *reinterpret_cast<const float2*>(p);
            r[0] = a.x; r[1] = a.y;
        } else {
#pragma unroll
            for (int c = 0; c < DPL / 4; ++c) {
                const float4 a = *reinterpret_cast<const float4*>(p + 4 * c);
                r[4 * c] = a.x; r[4 * c + 1] = a.y; r[4 * c + 2] = a.z; r[4 * c + 3] = a.w;
            }
        }
    } else if (FMT == KVX_B_F16) {
        const unsigned short* p = static_cast<const unsigned short*>(pool) + off;
        if (DPL == 2) {
            const unsigned a = *reinterpret_cast<const unsigned*>(p);
            r[0] = kvx_b_h2f((unsigned short)(a & 0xffffu)); r[1] = kvx_b_h2f((unsigned short)(a >> 16));
        } else if (DPL == 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(p);
            r[0] = kvx_b_h2f((unsigned short)(a.x & 0xffffu)); r[1] = kvx_b_h2f((unsigned short)(a.x >> 16));
            r[2] = kvx_b_h2f((unsigned short)(a.y & 0xffffu)); r[3] = kvx_b_h2f((unsigned short)(a.y >> 16));
        } else {
            const uint4 a = *reinterpret_cast<const uint4*>(p);
            const unsigned w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                r[2 * c] = kvx_b_h2f((unsigned short)(w[c] & 0xffffu));
                r[2 * c + 1] = kvx_b_h2f((unsigned short)(w[c] >> 16));
            }
        }
    } else {
        const signed char* p = static_cast<const signed char*>(pool) + off;
        if (DPL == 2) {
            const unsigned short a = *reinterpret_cast<const unsigned short*>(p);
            r[0] = (float)(signed char)(a & 0xffu); r[1] = (float)(signed char)(a >> 8);
        } else if (DPL == 4) {
            const unsigned a = *reinterpret_cast<const unsigned*>(p);
#pragma unroll
            for (int c = 0; c < 4; ++c) r[c] = (float)(signed char)((a >> (8 * c)) & 0xffu);
        } else {
            const uint2 a = *reinterpret_cast<const uint2*>(p);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                r[c] = (float)(signed char)((a.x >> (8 * c)) & 0xffu);
                r[4 + c] = (float)(signed char)((a.y >> (8 * c)) & 0xffu);
            }
        }
    }
#endif
}

template <int FMT, int DPL>
__device__ __forceinline__ void kvx_batch_decode_body(
    const float* __restrict__ q,            // [n_seqs, n_heads, head_dim]
    const void* __restrict__ pool,
    const float* __restrict__ scales,       // int8 only
    const unsigned int* __restrict__ plan,  // see the header
    float* __restrict__ out,                // [n_seqs, n_heads, head_dim], when splits == 1
    float* __restrict__ part_acc,           // [n_seqs, n_heads, splits, head_dim]
    float* __restrict__ part_ml,            // [n_seqs, n_heads, splits, 2]
    unsigned int n_seqs,
    unsigned int n_heads,
    unsigned int kv_heads,
    unsigned int block_size,
    unsigned long long block_elems,
    unsigned long long plane_elems,
    unsigned int layer,
    unsigned int hpb,
    unsigned int chunk,
    unsigned int splits,
    float scale,
    unsigned int seq_fastest)
{
    const unsigned int head_dim = 32u * DPL;
    __shared__ float sm_m[KVX_B_WARPS][KVX_B_MAX_HPB];
    __shared__ float sm_l[KVX_B_WARPS][KVX_B_MAX_HPB];
    __shared__ float sm_acc[KVX_B_WARPS][KVX_B_MAX_HPB][32 * DPL];

    const unsigned int tid = threadIdx.x;
    const unsigned int lane = tid & 31u;
    const unsigned int warp = tid >> 5;
    const unsigned int groups = n_heads / hpb;
    // Block order: sequence-major (b = x / groups), or sequence-fastest (b = x % n_seqs), which
    // schedules the blocks of different sequences that read the same (shared) pages next to each
    // other, so later readers may hit L2 (a cheap stand-in for cascade attention; measured, not
    // assumed).
    const unsigned int b = seq_fastest ? blockIdx.x % n_seqs : blockIdx.x / groups;
    const unsigned int h0 = (seq_fastest ? blockIdx.x / n_seqs : blockIdx.x % groups) * hpb;
    const unsigned int kvh = h0 / (n_heads / kv_heads);
    const unsigned int split = blockIdx.y;
    const unsigned int* indptr = plan;
    const unsigned int len = plan[n_seqs + 1 + b];
    const unsigned int* table = plan + 3u * n_seqs + 1u + indptr[b];
    const unsigned long long start64 = (unsigned long long)split * chunk;
    const unsigned int start = (unsigned int)min(start64, (unsigned long long)len);
    const unsigned int end = (unsigned int)min(start64 + chunk, (unsigned long long)len);
    const unsigned long long width = (unsigned long long)kv_heads * head_dim;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    const unsigned long long v_plane = k_plane + plane_elems;
    const unsigned long long head_off = (unsigned long long)kvh * head_dim + (unsigned long long)lane * DPL;
    const unsigned long long vecs_per_block = FMT == KVX_B_I8 ? block_elems / head_dim : 0;
    const unsigned long long k_plane_vecs = FMT == KVX_B_I8 ? k_plane / head_dim : 0;
    const unsigned long long v_plane_vecs = FMT == KVX_B_I8 ? v_plane / head_dim : 0;

    float qr[KVX_B_MAX_HPB][DPL];
    float acc[KVX_B_MAX_HPB][DPL];
    float m[KVX_B_MAX_HPB];
    float l[KVX_B_MAX_HPB];
#pragma unroll
    for (unsigned int g = 0; g < KVX_B_MAX_HPB; ++g) {
        m[g] = KVX_B_NEG_INF;
        l[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < DPL; ++j) {
            acc[g][j] = 0.0f;
            qr[g][j] = g < hpb
                ? q[((unsigned long long)b * n_heads + h0 + g) * head_dim + lane * DPL + j] * scale
                : 0.0f;
        }
    }

    // Element offset of (position t) in this layer's K plane, plus the int8 scale index.
    float kr[DPL], vr[DPL], ks = 1.0f, vs = 1.0f;
    unsigned int t = start + warp;
    if (t < end) {
        const unsigned long long blk = table[t / block_size];
        const unsigned long long base = blk * block_elems + (unsigned long long)(t % block_size) * width + head_off;
        kvx_b_load<FMT, DPL>(pool, base + k_plane, kr);
        kvx_b_load<FMT, DPL>(pool, base + v_plane, vr);
        if (FMT == KVX_B_I8) {
            const unsigned long long sv = blk * vecs_per_block + (unsigned long long)(t % block_size) * kv_heads + kvh;
            ks = scales[sv + k_plane_vecs];
            vs = scales[sv + v_plane_vecs];
        }
    }
    for (; t < end; t += KVX_B_WARPS) {
        // Prefetch the next position of this warp while the current one is consumed.
        float kn[DPL], vn[DPL], ksn = 1.0f, vsn = 1.0f;
        const unsigned int tn = t + KVX_B_WARPS;
        if (tn < end) {
            const unsigned long long blk = table[tn / block_size];
            const unsigned long long base = blk * block_elems + (unsigned long long)(tn % block_size) * width + head_off;
            kvx_b_load<FMT, DPL>(pool, base + k_plane, kn);
            kvx_b_load<FMT, DPL>(pool, base + v_plane, vn);
            if (FMT == KVX_B_I8) {
                const unsigned long long sv = blk * vecs_per_block + (unsigned long long)(tn % block_size) * kv_heads + kvh;
                ksn = scales[sv + k_plane_vecs];
                vsn = scales[sv + v_plane_vecs];
            }
        }
        if (FMT == KVX_B_I8) {
#pragma unroll
            for (int j = 0; j < DPL; ++j) {
                kr[j] *= ks;
                vr[j] *= vs;
            }
        }
#pragma unroll
        for (unsigned int g = 0; g < KVX_B_MAX_HPB; ++g) {
            if (g < hpb) {
                float s = 0.0f;
#pragma unroll
                for (int j = 0; j < DPL; ++j) s += qr[g][j] * kr[j];
#pragma unroll
                for (unsigned int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                const float m_new = fmaxf(m[g], s);
                const float corr = kvx_b_weight(m[g], m_new);
                const float p = expf(s - m_new);
                l[g] = l[g] * corr + p;
#pragma unroll
                for (int j = 0; j < DPL; ++j) acc[g][j] = acc[g][j] * corr + p * vr[j];
                m[g] = m_new;
            }
        }
#pragma unroll
        for (int j = 0; j < DPL; ++j) {
            kr[j] = kn[j];
            vr[j] = vn[j];
        }
        ks = ksn;
        vs = vsn;
    }

#pragma unroll
    for (unsigned int g = 0; g < KVX_B_MAX_HPB; ++g) {
        if (g < hpb) {
            if (lane == 0) {
                sm_m[warp][g] = m[g];
                sm_l[warp][g] = l[g];
            }
#pragma unroll
            for (int j = 0; j < DPL; ++j) sm_acc[warp][g][lane * DPL + j] = acc[g][j];
        }
    }
    __syncthreads();

    for (unsigned int idx = tid; idx < hpb * head_dim; idx += KVX_B_THREADS) {
        const unsigned int g = idx / head_dim;
        const unsigned int d = idx % head_dim;
        float m_all = KVX_B_NEG_INF;
        for (unsigned int w = 0; w < KVX_B_WARPS; ++w) m_all = fmaxf(m_all, sm_m[w][g]);
        float l_all = 0.0f, a_all = 0.0f;
        for (unsigned int w = 0; w < KVX_B_WARPS; ++w) {
            const float wt = kvx_b_weight(sm_m[w][g], m_all);
            l_all += sm_l[w][g] * wt;
            a_all += sm_acc[w][g][d] * wt;
        }
        const unsigned long long row = (unsigned long long)b * n_heads + h0 + g;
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

#define KVX_B_PARAMS                                                                               \
    const unsigned int* __restrict__ plan, float* __restrict__ out, float* __restrict__ part_acc,   \
    float* __restrict__ part_ml, unsigned int n_seqs, unsigned int n_heads, unsigned int kv_heads,  \
    unsigned int block_size, unsigned long long block_elems, unsigned long long plane_elems,        \
    unsigned int layer, unsigned int hpb, unsigned int chunk, unsigned int splits, float scale,     \
    unsigned int seq_fastest
#define KVX_B_ARGS                                                                                 \
    plan, out, part_acc, part_ml, n_seqs, n_heads, kv_heads, block_size, block_elems, plane_elems,  \
    layer, hpb, chunk, splits, scale, seq_fastest

#define KVX_B_ENTRY(NAME, FMT, DPL, PT)                                                            \
    extern "C" __global__ void NAME(const float* __restrict__ q, const PT* __restrict__ pool,        \
                                    const float* __restrict__ scales, KVX_B_PARAMS) {               \
        kvx_batch_decode_body<FMT, DPL>(q, pool, scales, KVX_B_ARGS);                               \
    }

KVX_B_ENTRY(kvx_batch_decode_f32_d64, KVX_B_F32, 2, float)
KVX_B_ENTRY(kvx_batch_decode_f32_d128, KVX_B_F32, 4, float)
KVX_B_ENTRY(kvx_batch_decode_f32_d256, KVX_B_F32, 8, float)
KVX_B_ENTRY(kvx_batch_decode_f16_d64, KVX_B_F16, 2, unsigned short)
KVX_B_ENTRY(kvx_batch_decode_f16_d128, KVX_B_F16, 4, unsigned short)
KVX_B_ENTRY(kvx_batch_decode_f16_d256, KVX_B_F16, 8, unsigned short)
KVX_B_ENTRY(kvx_batch_decode_i8_d64, KVX_B_I8, 2, signed char)
KVX_B_ENTRY(kvx_batch_decode_i8_d128, KVX_B_I8, 4, signed char)
KVX_B_ENTRY(kvx_batch_decode_i8_d256, KVX_B_I8, 8, signed char)

// One thread block of KVX_B_THREADS threads per (sequence, head) row.
extern "C" __global__ void kvx_batch_combine_f32(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml, float* __restrict__ out,
    unsigned int head_dim, unsigned int splits)
{
    const unsigned long long row = blockIdx.x;
    const float* ml = part_ml + row * splits * 2;
    float m_all = KVX_B_NEG_INF;
    for (unsigned int s = 0; s < splits; ++s) m_all = fmaxf(m_all, ml[2 * s]);
    float l_all = 0.0f;
    for (unsigned int s = 0; s < splits; ++s) l_all += ml[2 * s + 1] * kvx_b_weight(ml[2 * s], m_all);
    const float inv = 1.0f / l_all;
    for (unsigned int d = threadIdx.x; d < head_dim; d += KVX_B_THREADS) {
        float a = 0.0f;
        for (unsigned int s = 0; s < splits; ++s)
            a += part_acc[(row * splits + s) * head_dim + d] * kvx_b_weight(ml[2 * s], m_all);
        out[row * head_dim + d] = a * inv;
    }
}

// New K/V rows ([n_seqs, width] f32 each): row b goes to position wpos[b] of sequence b in layer
// `layer` (skipped when wpos[b] == KVX_B_NO_WRITE). f32 copies, f16 rounds to nearest even (as
// kvx_write_kv_f16), int8 quantizes exactly as kvx_write_kv_i8 (one warp per row, kv head, plane).
#define KVX_BW_PARAMS                                                                              \
    const unsigned int* __restrict__ plan, unsigned int n_seqs, unsigned int width,                \
    unsigned int block_size, unsigned long long block_elems, unsigned long long plane_elems,        \
    unsigned int layer

template <typename T, int FMT>
__device__ __forceinline__ void kvx_batch_write_body(
    const float* __restrict__ k, const float* __restrict__ v, T* __restrict__ pool, KVX_BW_PARAMS)
{
    const unsigned long long total = (unsigned long long)n_seqs * width;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    for (unsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (unsigned long long)gridDim.x * blockDim.x) {
        const unsigned int b = (unsigned int)(idx / width);
        const unsigned int e = (unsigned int)(idx % width);
        const unsigned int t = plan[2u * n_seqs + 1u + b];
        if (t == KVX_B_NO_WRITE) continue;
        const unsigned int* table = plan + 3u * n_seqs + 1u + plan[b];
        const unsigned long long dst = (unsigned long long)table[t / block_size] * block_elems
            + (unsigned long long)(t % block_size) * width + e + k_plane;
        if (FMT == KVX_B_F32) {
            reinterpret_cast<float*>(pool)[dst] = k[idx];
            reinterpret_cast<float*>(pool)[dst + plane_elems] = v[idx];
        } else {
            reinterpret_cast<unsigned short*>(pool)[dst] = kvx_b_f2h(k[idx]);
            reinterpret_cast<unsigned short*>(pool)[dst + plane_elems] = kvx_b_f2h(v[idx]);
        }
    }
}

extern "C" __global__ void kvx_batch_write_f32(
    const float* __restrict__ k, const float* __restrict__ v, float* __restrict__ pool, KVX_BW_PARAMS) {
    kvx_batch_write_body<float, KVX_B_F32>(k, v, pool, plan, n_seqs, width, block_size, block_elems,
                                            plane_elems, layer);
}

extern "C" __global__ void kvx_batch_write_f16(
    const float* __restrict__ k, const float* __restrict__ v, unsigned short* __restrict__ pool,
    KVX_BW_PARAMS) {
    kvx_batch_write_body<unsigned short, KVX_B_F16>(k, v, pool, plan, n_seqs, width, block_size,
                                                     block_elems, plane_elems, layer);
}

extern "C" __global__ void kvx_batch_write_i8(
    const float* __restrict__ k, const float* __restrict__ v, signed char* __restrict__ pool,
    float* __restrict__ scales, unsigned int head_dim, KVX_BW_PARAMS) {
    const unsigned int lane = threadIdx.x & 31u;
    const unsigned int kv_heads = width / head_dim;
    const unsigned long long warps = (unsigned long long)n_seqs * kv_heads * 2ull;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    for (unsigned long long w = ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) / 32u; w < warps;
         w += ((unsigned long long)gridDim.x * blockDim.x) / 32u) {
        const unsigned int which = (unsigned int)(w & 1ull);
        const unsigned long long hv = w >> 1;
        const unsigned int b = (unsigned int)(hv / kv_heads), kvh = (unsigned int)(hv % kv_heads);
        const unsigned int t = plan[2u * n_seqs + 1u + b];
        if (t == KVX_B_NO_WRITE) continue;  // uniform across the warp: no shuffle below runs
        const unsigned int* table = plan + 3u * n_seqs + 1u + plan[b];
        const float* src = (which ? v : k) + (unsigned long long)b * width + (unsigned long long)kvh * head_dim;
        float amax = 0.0f;
        for (unsigned int d = lane; d < head_dim; d += 32u) amax = fmaxf(amax, fabsf(src[d]));
#pragma unroll
        for (unsigned int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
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
