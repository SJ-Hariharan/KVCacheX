// Paged attention, f32: for query position i (absolute position index_pos + i) and head h,
//   out[i, h, :] = softmax_t(scale * q[i, h, :] . K[t, kvh, :]) @ V[t, kvh, :],  t = 0 ..= index_pos + i,
// where K/V of position t live in block table[t / block_size], slot t % block_size, of a KVCacheX pool:
//   K(b, layer, slot, e) = pool[b * block_elems + (2 * layer) * plane_elems + slot * width + e]
//   V(b, layer, slot, e) = pool[b * block_elems + (2 * layer + 1) * plane_elems + slot * width + e]
// with width = kv_heads * head_dim and e = kvh * head_dim + d (grouped-query: kvh = h / (n_heads / kv_heads)).
//
// One thread block of KVX_THREADS threads per (query, head). Scores live in dynamic shared memory
// (one float per attended position). The host wrapper validates every index this kernel can form.

#define KVX_THREADS 128

extern "C" __global__ void kvx_paged_attention_f32(
    const float* __restrict__ q,                 // [n, n_heads, head_dim]
    const float* __restrict__ pool,              // the whole KVCacheX pool
    const unsigned int* __restrict__ table,      // block ids of the sequence, position order
    float* __restrict__ out,                     // [n, n_heads, head_dim]
    unsigned int n_heads,
    unsigned int kv_heads,
    unsigned int head_dim,
    unsigned int block_size,
    unsigned long long block_elems,
    unsigned long long plane_elems,
    unsigned int layer,
    unsigned int index_pos,
    float scale)
{
    extern __shared__ float scores[];
    __shared__ float red[KVX_THREADS];

    const unsigned int tid = threadIdx.x;
    const unsigned int i = blockIdx.x / n_heads;
    const unsigned int h = blockIdx.x % n_heads;
    const unsigned int kvh = h / (n_heads / kv_heads);
    const unsigned int len = index_pos + i + 1;          // causal: positions 0 ..= index_pos + i
    const unsigned long long width = (unsigned long long)kv_heads * head_dim;
    const unsigned long long k_plane = 2ull * layer * plane_elems;
    const unsigned long long v_plane = k_plane + plane_elems;
    const unsigned long long head_off = (unsigned long long)kvh * head_dim;
    const float* qv = q + ((unsigned long long)i * n_heads + h) * head_dim;

    // 1. scores[t] = scale * q . K[t]
    for (unsigned int t = tid; t < len; t += KVX_THREADS) {
        const unsigned long long base = (unsigned long long)table[t / block_size] * block_elems
            + (unsigned long long)(t % block_size) * width + head_off;
        const float* kp = pool + base + k_plane;
        float s = 0.0f;
        for (unsigned int d = 0; d < head_dim; ++d) {
            s += qv[d] * kp[d];
        }
        scores[t] = s * scale;
    }
    __syncthreads();

    // 2. max over t
    float m = __int_as_float(0xff800000);  // -inf
    for (unsigned int t = tid; t < len; t += KVX_THREADS) {
        m = fmaxf(m, scores[t]);
    }
    red[tid] = m;
    __syncthreads();
    for (unsigned int s = KVX_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] = fmaxf(red[tid], red[tid + s]);
        }
        __syncthreads();
    }
    m = red[0];
    __syncthreads();

    // 3. exp and sum
    float sum = 0.0f;
    for (unsigned int t = tid; t < len; t += KVX_THREADS) {
        const float e = expf(scores[t] - m);
        scores[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (unsigned int s = KVX_THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
        }
        __syncthreads();
    }
    const float inv = 1.0f / red[0];

    // 4. out[d] = sum_t p_t V[t][d]
    for (unsigned int d = tid; d < head_dim; d += KVX_THREADS) {
        float acc = 0.0f;
        for (unsigned int t = 0; t < len; ++t) {
            const unsigned long long base = (unsigned long long)table[t / block_size] * block_elems
                + (unsigned long long)(t % block_size) * width + head_off;
            acc += scores[t] * pool[base + v_plane + d];
        }
        out[((unsigned long long)i * n_heads + h) * head_dim + d] = acc * inv;
    }
}
