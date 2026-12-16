// Paged flash-attention prefill over a KVCacheX block pool (NVRTC; its own module, compiled the
// first time `PagedAttention::set_flash_prefill(true)` is used, so nothing here touches the
// reference or split-K kernels).
//
// The algorithm is MiniInfer's E34 kernel (tensor cores, mma.sync.m16n8k8, f16 inputs, f32
// accumulation, online softmax in registers), with the K/V tiles loaded THROUGH THE BLOCK TABLE
// from the KVCacheX pool and converted to f16 as they are loaded:
//   f32 pool  -> f16 (round to nearest even)
//   f16 pool  -> as stored
//   int8 pool -> q * scale rounded to f16 (int8-absmax-token-head; one f32 scale per vector)
// So the products run on f16 values whatever the storage format; the split-K kernels keep f32
// arithmetic. Expected error against attention over the stored values: f16 rounding of Q, K, V and
// of the probabilities P, about 2e-3 x max|V| (the bound MiniInfer's emulation and GPU tests use).
//
// One block = 64 query rows of one query head (4 warps x 16 rows); it walks the 64-position key
// tiles any of its rows can see. Query row i (absolute position index_pos + i) sees keys
// 0 ..= index_pos + i; keys at or beyond the block's last visible position are never read.
//
// Layouts: q, out [n, n_heads, D] f32 contiguous. Pool element (block, layer, plane, slot, kvh, d)
// at block * block_elems + (2 * layer + plane) * plane_elems + slot * kv_heads * D + kvh * D + d,
// block = table[p / block_size], slot = p % block_size (KVCacheX's BlockLayout). Int8 scale index
// = element index / D. GQA: query head h reads KV head h / (n_heads / kv_heads).
// grid (ceil(n / 64), n_heads), block (128). D in {64, 128}. sm_75+.

#ifndef KVX_EMULATION
#define KVX_FL_EXTERN extern "C"
#else
#define KVX_FL_EXTERN
#endif

#define KVX_FL_BQ 64
#define KVX_FL_BK 64
#define KVX_FL_THREADS 128
#define KVX_FL_PAD 8
#define KVX_FL_F32 0
#define KVX_FL_F16 1
#define KVX_FL_I8 2
#define KVX_FL_NEG_INF __int_as_float(0xff800000u)

__device__ __forceinline__ unsigned short kvx_fl_f2h(float f) {
#ifdef KVX_EMULATION
    return kvx_emu_f2h(f);
#else
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
#endif
}

__device__ __forceinline__ void kvx_fl_mma(float* c, unsigned a0, unsigned a1, unsigned b) {
#if defined(KVX_EMULATION)
    kvx_emu_mma_m16n8k8(c, a0, a1, b);
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(b));
#else
    __trap();  // the host never launches this kernel below sm_75
#endif
}

__device__ __forceinline__ unsigned kvx_fl_pack_h2(float lo, float hi) {
    return (unsigned)kvx_fl_f2h(lo) | ((unsigned)kvx_fl_f2h(hi) << 16);
}
__device__ __forceinline__ unsigned kvx_fl_pack_hh(unsigned short lo, unsigned short hi) {
    return (unsigned)lo | ((unsigned)hi << 16);
}
__device__ __forceinline__ float kvx_fl_exp2(float x) {
#ifdef KVX_EMULATION
    return std::exp2(x);
#else
    return exp2f(x);
#endif
}

// 8 consecutive stored values from element index i, as f16 bit patterns.
template <int FMT>
__device__ __forceinline__ void kvx_fl_ld8(const void* __restrict__ pool, const float* __restrict__ scales,
                                           unsigned long long i, unsigned head_dim, unsigned short* dst) {
    if (FMT == KVX_FL_F32) {
        const float* p = static_cast<const float*>(pool) + i;
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) dst[e] = kvx_fl_f2h(p[e]);
    } else if (FMT == KVX_FL_F16) {
        const unsigned short* p = static_cast<const unsigned short*>(pool) + i;
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) dst[e] = p[e];
    } else {
        const signed char* p = static_cast<const signed char*>(pool) + i;
        const float s = scales[i / head_dim];
#pragma unroll
        for (unsigned e = 0; e < 8; ++e) dst[e] = kvx_fl_f2h((float)p[e] * s);
    }
}

template <unsigned D, int FMT>
__device__ void kvx_flash_prefill(const float* __restrict__ q, const void* __restrict__ pool,
                                  const float* __restrict__ scales, const unsigned* __restrict__ table,
                                  float* __restrict__ out, unsigned n_heads, unsigned kv_heads, unsigned n,
                                  unsigned index_pos, unsigned block_size, unsigned long long block_elems,
                                  unsigned long long plane_elems, unsigned layer, float scale_log2) {
    __shared__ __align__(16) unsigned short ks[KVX_FL_BK * (D + KVX_FL_PAD)];
    __shared__ __align__(16) unsigned short vs[KVX_FL_BK * (D + KVX_FL_PAD)];

    const unsigned t = threadIdx.x, lane = t % 32, warp = t / 32;
    const unsigned g = lane / 4, tq = lane % 4;
    const unsigned h = blockIdx.y, kh = h / (n_heads / kv_heads);
    const unsigned q0 = blockIdx.x * KVX_FL_BQ;
    const unsigned r0 = q0 + warp * 16;
    const unsigned q_end = min(q0 + (unsigned)KVX_FL_BQ, n);
    const unsigned kend = index_pos + q_end;  // keys 0 .. kend - 1 are visible to some row
    const unsigned long long row_stride = (unsigned long long)n_heads * D;

    unsigned qa[D / 8][2];
    {
        const unsigned ra = r0 + g, rb = r0 + g + 8;
#pragma unroll
        for (unsigned kk = 0; kk < D / 8; ++kk) {
            const unsigned c = h * D + kk * 8 + tq * 2;
            float x0 = 0.f, x1 = 0.f, y0 = 0.f, y1 = 0.f;
            if (ra < n) {
                x0 = q[ra * row_stride + c] * scale_log2;
                x1 = q[ra * row_stride + c + 1] * scale_log2;
            }
            if (rb < n) {
                y0 = q[rb * row_stride + c] * scale_log2;
                y1 = q[rb * row_stride + c + 1] * scale_log2;
            }
            qa[kk][0] = kvx_fl_pack_h2(x0, x1);
            qa[kk][1] = kvx_fl_pack_h2(y0, y1);
        }
    }

    float o[D / 8][4];
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m_a = KVX_FL_NEG_INF, m_b = KVX_FL_NEG_INF, l_a = 0.f, l_b = 0.f;
    const unsigned pa = index_pos + r0 + g, pb = pa + 8;
    const unsigned long long head_off = (unsigned long long)2 * layer * plane_elems + (unsigned long long)kh * D;
    const unsigned long long width = (unsigned long long)kv_heads * D;

    for (unsigned k0 = 0; k0 < kend; k0 += KVX_FL_BK) {
        const unsigned nk = min((unsigned)KVX_FL_BK, kend - k0);
        __syncthreads();
        for (unsigned i = t; i < KVX_FL_BK * (D / 8); i += KVX_FL_THREADS) {
            const unsigned j = i / (D / 8), d0 = (i % (D / 8)) * 8;
            unsigned short* kd = ks + j * (D + KVX_FL_PAD) + d0;
            unsigned short* vd = vs + j * (D + KVX_FL_PAD) + d0;
            if (j < nk) {
                const unsigned p = k0 + j;
                const unsigned long long base = (unsigned long long)table[p / block_size] * block_elems + head_off +
                                                (unsigned long long)(p % block_size) * width + d0;
                kvx_fl_ld8<FMT>(pool, scales, base, D, kd);
                kvx_fl_ld8<FMT>(pool, scales, base + plane_elems, D, vd);
            } else {
#pragma unroll
                for (unsigned e = 0; e < 8; ++e) kd[e] = vd[e] = (unsigned short)0;
            }
        }
        __syncthreads();

        if (r0 >= q_end || k0 > index_pos + min(r0 + 15, n - 1)) continue;

        float sc[KVX_FL_BK / 8][4];
#pragma unroll
        for (unsigned j = 0; j < KVX_FL_BK / 8; ++j) {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
            const unsigned nn = j * 8 + g;
#pragma unroll
            for (unsigned kk = 0; kk < D / 8; ++kk) {
                const unsigned d0 = kk * 8 + tq * 2;
                const unsigned b = kvx_fl_pack_hh(ks[nn * (D + KVX_FL_PAD) + d0], ks[nn * (D + KVX_FL_PAD) + d0 + 1]);
                kvx_fl_mma(sc[j], qa[kk][0], qa[kk][1], b);
            }
        }
        if (k0 + KVX_FL_BK - 1 > index_pos + r0) {
#pragma unroll
            for (unsigned j = 0; j < KVX_FL_BK / 8; ++j) {
                const unsigned c = k0 + j * 8 + tq * 2;
                if (c > pa) sc[j][0] = KVX_FL_NEG_INF;
                if (c + 1 > pa) sc[j][1] = KVX_FL_NEG_INF;
                if (c > pb) sc[j][2] = KVX_FL_NEG_INF;
                if (c + 1 > pb) sc[j][3] = KVX_FL_NEG_INF;
            }
        }
        float mx_a = KVX_FL_NEG_INF, mx_b = KVX_FL_NEG_INF;
#pragma unroll
        for (unsigned j = 0; j < KVX_FL_BK / 8; ++j) {
            mx_a = fmaxf(mx_a, fmaxf(sc[j][0], sc[j][1]));
            mx_b = fmaxf(mx_b, fmaxf(sc[j][2], sc[j][3]));
        }
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 1));
        mx_a = fmaxf(mx_a, __shfl_xor_sync(0xffffffffu, mx_a, 2));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 1));
        mx_b = fmaxf(mx_b, __shfl_xor_sync(0xffffffffu, mx_b, 2));
        // Key 0 is in the first tile and visible to every row, so the running max is finite from
        // the first processed tile on.
        const float mn_a = fmaxf(m_a, mx_a), mn_b = fmaxf(m_b, mx_b);
        const float al_a = kvx_fl_exp2(m_a - mn_a), al_b = kvx_fl_exp2(m_b - mn_b);
        m_a = mn_a;
        m_b = mn_b;
        float sum_a = 0.f, sum_b = 0.f;
        unsigned pfrag[KVX_FL_BK / 8][2];
#pragma unroll
        for (unsigned j = 0; j < KVX_FL_BK / 8; ++j) {
            const float p0 = kvx_fl_exp2(sc[j][0] - mn_a), p1 = kvx_fl_exp2(sc[j][1] - mn_a);
            const float p2 = kvx_fl_exp2(sc[j][2] - mn_b), p3 = kvx_fl_exp2(sc[j][3] - mn_b);
            sum_a += p0 + p1;
            sum_b += p2 + p3;
            pfrag[j][0] = kvx_fl_pack_h2(p0, p1);
            pfrag[j][1] = kvx_fl_pack_h2(p2, p3);
        }
        l_a = l_a * al_a + sum_a;
        l_b = l_b * al_b + sum_b;
#pragma unroll
        for (unsigned i = 0; i < D / 8; ++i) {
            o[i][0] *= al_a;
            o[i][1] *= al_a;
            o[i][2] *= al_b;
            o[i][3] *= al_b;
        }
#pragma unroll
        for (unsigned j = 0; j < KVX_FL_BK / 8; ++j) {
            const unsigned kr = j * 8 + tq * 2;
#pragma unroll
            for (unsigned i = 0; i < D / 8; ++i) {
                const unsigned nn = i * 8 + g;
                const unsigned b = kvx_fl_pack_hh(vs[kr * (D + KVX_FL_PAD) + nn], vs[(kr + 1) * (D + KVX_FL_PAD) + nn]);
                kvx_fl_mma(o[i], pfrag[j][0], pfrag[j][1], b);
            }
        }
    }

    l_a += __shfl_xor_sync(0xffffffffu, l_a, 1);
    l_a += __shfl_xor_sync(0xffffffffu, l_a, 2);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 1);
    l_b += __shfl_xor_sync(0xffffffffu, l_b, 2);
    const unsigned ra = r0 + g, rb = r0 + g + 8;
#pragma unroll
    for (unsigned i = 0; i < D / 8; ++i) {
        const unsigned c = h * D + i * 8 + tq * 2;
        if (ra < n) {
            out[ra * row_stride + c] = o[i][0] / l_a;
            out[ra * row_stride + c + 1] = o[i][1] / l_a;
        }
        if (rb < n) {
            out[rb * row_stride + c] = o[i][2] / l_b;
            out[rb * row_stride + c + 1] = o[i][3] / l_b;
        }
    }
}

#define KVX_FL_PARAMS                                                                                        \
    const float *q, const void *pool, const float *scales, const unsigned *table, float *out, unsigned n_heads, \
        unsigned kv_heads, unsigned n, unsigned index_pos, unsigned block_size, unsigned long long block_elems,  \
        unsigned long long plane_elems, unsigned layer, float scale_log2
#define KVX_FL_ARGS \
    q, pool, scales, table, out, n_heads, kv_heads, n, index_pos, block_size, block_elems, plane_elems, layer, scale_log2
#define KVX_FL_ENTRY(NAME, D, FMT) \
    KVX_FL_EXTERN __global__ void NAME(KVX_FL_PARAMS) { kvx_flash_prefill<D, FMT>(KVX_FL_ARGS); }
KVX_FL_ENTRY(kvx_flash_prefill_f32_d64, 64, KVX_FL_F32)
KVX_FL_ENTRY(kvx_flash_prefill_f32_d128, 128, KVX_FL_F32)
KVX_FL_ENTRY(kvx_flash_prefill_f16_d64, 64, KVX_FL_F16)
KVX_FL_ENTRY(kvx_flash_prefill_f16_d128, 128, KVX_FL_F16)
KVX_FL_ENTRY(kvx_flash_prefill_i8_d64, 64, KVX_FL_I8)
KVX_FL_ENTRY(kvx_flash_prefill_i8_d128, 128, KVX_FL_I8)
