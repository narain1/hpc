// FlashAttention-1 style forward pass, head_dim = 64, fp32.
//   O = softmax(Q K^T / sqrt(d) [+ causal mask]) V
// Tensors are [BH, T, D] row-major (BH = batch * heads).
//
// Idea: never materialize the T x T score matrix. A block owns BR query rows;
// it streams K and V in tiles of BC rows through shared memory and keeps, per
// query row, a running max m, running softmax denominator l and a running
// output accumulator o. For every K/V tile:
//     s      = q . K_tile^T * scale
//     m_new  = max(m, max(s))
//     p      = exp(s - m_new)
//     l      = l * exp(m - m_new) + sum(p)
//     o      = o * exp(m - m_new) + p . V_tile
//     m      = m_new
// and at the end O = o / l.
//
// This version assigns one thread per query row (simple, readable); q, o live
// in registers. Tensor cores / warp-level tiling are not used.
#include <float.h>
#include "../common.cuh"

#define D 64   // head dimension
#define BR 64  // query rows per block (= threads per block)
#define BC 16  // key/value rows per shared-memory tile

__global__ void flash_attn_fwd(const float *Q, const float *K, const float *V, float *O,
                               int T, float scale, int causal) {
    __shared__ float Ks[BC][D];
    __shared__ float Vs[BC][D];

    const int bh = blockIdx.y;
    const size_t off = (size_t)bh * T * D;
    const int row = blockIdx.x * BR + threadIdx.x;  // this thread's query row
    const bool valid = row < T;

    // Load this thread's query row into registers (zeros for padding rows).
    float q[D], o[D];
    #pragma unroll
    for (int d = 0; d < D; d++) {
        q[d] = valid ? Q[off + (size_t)row * D + d] : 0.f;
        o[d] = 0.f;
    }
    float m = -INFINITY;  // running max
    float l = 0.f;        // running denominator

    // With causal masking, tiles starting after the last row of the block are all masked.
    int kv_end = T;
    if (causal) kv_end = min(T, (int)((blockIdx.x + 1) * BR));

    for (int j0 = 0; j0 < kv_end; j0 += BC) {
        // Cooperative, coalesced load of the K and V tiles.
        for (int idx = threadIdx.x; idx < BC * D; idx += BR) {
            int r = idx / D, c = idx % D;
            bool in_range = j0 + r < T;
            Ks[r][c] = in_range ? K[off + (size_t)(j0 + r) * D + c] : 0.f;
            Vs[r][c] = in_range ? V[off + (size_t)(j0 + r) * D + c] : 0.f;
        }
        __syncthreads();

        // Scores of this row against the BC keys of the tile.
        float s[BC];
        float m_tile = -INFINITY;
        #pragma unroll
        for (int j = 0; j < BC; j++) {
            float dot = 0.f;
            #pragma unroll
            for (int d = 0; d < D; d++) dot += q[d] * Ks[j][d];  // same address across threads: broadcast
            dot *= scale;
            int key = j0 + j;
            if (key >= T || (causal && key > row)) dot = -INFINITY;  // masked
            s[j] = dot;
            m_tile = fmaxf(m_tile, dot);
        }

        // Online softmax update. The first tile always contains an unmasked key
        // (key 0), so m_new is finite for every row after it. If a later tile
        // is fully masked for this row, m_new == m and the update is a no-op.
        float m_new = fmaxf(m, m_tile);
        float correction = (m == -INFINITY) ? 0.f : expf(m - m_new);
        float row_sum = 0.f;
        #pragma unroll
        for (int j = 0; j < BC; j++) {
            s[j] = (s[j] == -INFINITY) ? 0.f : expf(s[j] - m_new);  // p
            row_sum += s[j];
        }
        l = l * correction + row_sum;
        #pragma unroll
        for (int d = 0; d < D; d++) {
            float acc = o[d] * correction;
            #pragma unroll
            for (int j = 0; j < BC; j++) acc += s[j] * Vs[j][d];
            o[d] = acc;
        }
        m = m_new;
        __syncthreads();  // tile fully consumed before the next load
    }

    if (valid) {
        float inv_l = 1.f / l;
        #pragma unroll
        for (int d = 0; d < D; d++) O[off + (size_t)row * D + d] = o[d] * inv_l;
    }
}

// ----------------------------------------------------------------------------
// Naive attention (materializes S = QK^T, T x T per head) used as the GPU
// baseline for the large-size comparison.
__global__ void naive_scores(const float *Q, const float *K, float *S, int T, float scale, int causal) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    size_t bh = blockIdx.z;
    if (i >= T || j >= T) return;
    float dot = 0.f;
    for (int d = 0; d < D; d++) dot += Q[(bh * T + i) * D + d] * K[(bh * T + j) * D + d];
    S[(bh * T + i) * T + j] = (causal && j > i) ? -INFINITY : dot * scale;
}

__global__ void naive_softmax_rows(float *S, int total_rows, int T) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= total_rows) return;
    float *s = S + (size_t)r * T;
    float m = -INFINITY;
    for (int j = 0; j < T; j++) m = fmaxf(m, s[j]);
    float sum = 0.f;
    for (int j = 0; j < T; j++) { s[j] = expf(s[j] - m); sum += s[j]; }
    for (int j = 0; j < T; j++) s[j] /= sum;
}

__global__ void naive_pv(const float *P, const float *V, float *O, int T) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    size_t bh = blockIdx.z;
    if (i >= T || d >= D) return;
    float acc = 0.f;
    for (int j = 0; j < T; j++) acc += P[(bh * T + i) * T + j] * V[(bh * T + j) * D + d];
    O[(bh * T + i) * D + d] = acc;
}

static void naive_attention(const float *Q, const float *K, const float *V, float *O, float *S,
                            int BH, int T, float scale, int causal) {
    dim3 b1(16, 16), g1(ceil_div(T, 16), ceil_div(T, 16), BH);
    naive_scores<<<g1, b1>>>(Q, K, S, T, scale, causal);
    naive_softmax_rows<<<ceil_div(BH * T, 128), 128>>>(S, BH * T, T);
    dim3 b3(D, 4), g3(1, ceil_div(T, 4), BH);
    naive_pv<<<g3, b3>>>(S, V, O, T);
}

static void flash_attention(const float *Q, const float *K, const float *V, float *O,
                            int BH, int T, float scale, int causal) {
    dim3 grid(ceil_div(T, BR), BH);
    flash_attn_fwd<<<grid, BR>>>(Q, K, V, O, T, scale, causal);
}

// CPU reference in double precision.
static void cpu_attention(const float *Q, const float *K, const float *V, double *O,
                          int BH, int T, float scale, int causal) {
    double *p = (double *)malloc((size_t)T * sizeof(double));
    for (int b = 0; b < BH; b++)
        for (int i = 0; i < T; i++) {
            const float *q = Q + ((size_t)b * T + i) * D;
            double m = -1e300;
            for (int j = 0; j < T; j++) {
                if (causal && j > i) { p[j] = -1e300; continue; }
                const float *k = K + ((size_t)b * T + j) * D;
                double dot = 0;
                for (int d = 0; d < D; d++) dot += (double)q[d] * k[d];
                p[j] = dot * scale;
                if (p[j] > m) m = p[j];
            }
            double sum = 0;
            for (int j = 0; j < T; j++) {
                p[j] = (causal && j > i) ? 0.0 : exp(p[j] - m);
                sum += p[j];
            }
            for (int d = 0; d < D; d++) {
                double acc = 0;
                for (int j = 0; j < T; j++) acc += p[j] * V[((size_t)b * T + j) * D + d];
                O[((size_t)b * T + i) * D + d] = acc / sum;
            }
        }
    free(p);
}

int main(int argc, char **argv) {
    int big_T = argc > 1 ? atoi(argv[1]) : 1024;
    int fails = 0;
    const float scale = 1.0f / sqrtf((float)D);

    // ---- correctness vs CPU, sizes that are not multiples of the tile sizes ----
    printf("flash attention: correctness vs double CPU attention (head_dim=%d)\n", D);
    int test_T[] = {1, 17, 100, 193};
    for (int T : test_T) {
        int BH = 3;
        size_t n = (size_t)BH * T * D;
        float *Q = (float *)malloc(n * 4), *K = (float *)malloc(n * 4), *V = (float *)malloc(n * 4);
        float *out = (float *)malloc(n * 4);
        double *ref = (double *)malloc(n * sizeof(double));
        fill_random(Q, n, -2, 2, 81);
        fill_random(K, n, -2, 2, 82);
        fill_random(V, n, -1, 1, 83);
        float *dQ, *dK, *dV, *dO;
        CUDA_CHECK(cudaMalloc(&dQ, n * 4)); CUDA_CHECK(cudaMalloc(&dK, n * 4));
        CUDA_CHECK(cudaMalloc(&dV, n * 4)); CUDA_CHECK(cudaMalloc(&dO, n * 4));
        CUDA_CHECK(cudaMemcpy(dQ, Q, n * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dK, K, n * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dV, V, n * 4, cudaMemcpyHostToDevice));
        for (int causal = 0; causal < 2; causal++) {
            cpu_attention(Q, K, V, ref, BH, T, scale, causal);
            CUDA_CHECK(cudaMemset(dO, 0xFF, n * 4));
            flash_attention(dQ, dK, dV, dO, BH, T, scale, causal);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(out, dO, n * 4, cudaMemcpyDeviceToHost));
            char name[64];
            snprintf(name, sizeof(name), "T=%d %s", T, causal ? "causal" : "full");
            fails += !check_f32(name, out, ref, n, 1e-4, 1e-3);
        }
        cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO);
        free(Q); free(K); free(V); free(out); free(ref);
    }

    // ---- larger problem: compare flash with the naive GPU attention, then time both ----
    int BH = 32, T = big_T;
    size_t n = (size_t)BH * T * D, sbytes = (size_t)BH * T * T * 4;
    float *Q = (float *)malloc(n * 4), *K = (float *)malloc(n * 4), *V = (float *)malloc(n * 4);
    float *o_flash = (float *)malloc(n * 4), *o_naive = (float *)malloc(n * 4);
    fill_random(Q, n, -1, 1, 91);
    fill_random(K, n, -1, 1, 92);
    fill_random(V, n, -1, 1, 93);
    float *dQ, *dK, *dV, *dO, *dO2, *dS;
    CUDA_CHECK(cudaMalloc(&dQ, n * 4)); CUDA_CHECK(cudaMalloc(&dK, n * 4));
    CUDA_CHECK(cudaMalloc(&dV, n * 4)); CUDA_CHECK(cudaMalloc(&dO, n * 4));
    CUDA_CHECK(cudaMalloc(&dO2, n * 4)); CUDA_CHECK(cudaMalloc(&dS, sbytes));
    CUDA_CHECK(cudaMemcpy(dQ, Q, n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dK, K, n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dV, V, n * 4, cudaMemcpyHostToDevice));

    printf("\nBH=%d T=%d D=%d: flash vs naive GPU attention\n", BH, T, D);
    for (int causal = 0; causal < 2; causal++) {
        naive_attention(dQ, dK, dV, dO2, dS, BH, T, scale, causal);
        flash_attention(dQ, dK, dV, dO, BH, T, scale, causal);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(o_naive, dO2, n * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_flash, dO, n * 4, cudaMemcpyDeviceToHost));
        fails += !check_f32(causal ? "flash vs naive (causal)" : "flash vs naive (full)",
                            o_flash, o_naive, n, 1e-4, 1e-3);
    }

    print_header("timing (FLOPs = 4*BH*T*T*D, halved for causal)", "GFLOP/s");
    for (int causal = 0; causal < 2; causal++) {
        double flops = 4.0 * BH * (double)T * T * D * (causal ? 0.5 : 1.0);
        char name[64];
        snprintf(name, sizeof(name), "naive (3 kernels) %s", causal ? "causal" : "full");
        print_row(name, time_ms([&] { naive_attention(dQ, dK, dV, dO2, dS, BH, T, scale, causal); }, 1, 3), flops);
        snprintf(name, sizeof(name), "flash fwd %s", causal ? "causal" : "full");
        print_row(name, time_ms([&] { flash_attention(dQ, dK, dV, dO, BH, T, scale, causal); }, 1, 3), flops);
    }

    cudaFree(dQ); cudaFree(dK); cudaFree(dV); cudaFree(dO); cudaFree(dO2); cudaFree(dS);
    free(Q); free(K); free(V); free(o_flash); free(o_naive);
    return finish("flash_attn", fails);
}
