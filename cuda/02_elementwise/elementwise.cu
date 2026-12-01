// Element-wise kernels: relu, sigmoid, a thread-divergence demo and
// privatization (histogram with per-block shared-memory copies).
#include <cuda_fp16.h>
#include "../common.cuh"

#define BS 256

// ---------------------------------------------------------------- relu
__global__ void relu_f32(const float *a, float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = fmaxf(0.0f, a[i]);
}

// float4 version: 128-bit loads and stores. Tail handled by first threads.
__global__ void relu_f32x4(const float *a, float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n / 4;
    if (i < n4) {
        float4 v = reinterpret_cast<const float4 *>(a)[i];
        v.x = fmaxf(0.f, v.x); v.y = fmaxf(0.f, v.y);
        v.z = fmaxf(0.f, v.z); v.w = fmaxf(0.f, v.w);
        reinterpret_cast<float4 *>(b)[i] = v;
    }
    int tail = n - n4 * 4;
    if (i < tail) b[n4 * 4 + i] = fmaxf(0.f, a[n4 * 4 + i]);
}

// ---------------------------------------------------------------- sigmoid
__global__ void sigmoid_f32(const float *a, float *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = 1.0f / (1.0f + expf(-a[i]));
}

// half in/out, math in fp32 (exp in fp16 loses too much accuracy).
__global__ void sigmoid_f16(const __half *a, __half *b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = __float2half(1.0f / (1.0f + expf(-__half2float(a[i]))));
}

// ---------------------------------------------------------------- divergence
// Both kernels do identical work per thread; only the branch condition differs.
// In the first, odd/even lanes of one warp take different paths, so the warp
// runs both branches one after the other. In the second the condition is
// constant inside a warp (idx / 32), so only one path runs per warp.
#define DIV_ITERS 64
__device__ __forceinline__ unsigned branch_a(unsigned v) {
    for (int k = 0; k < DIV_ITERS; k++) v = v * 1664525u + 1013904223u;
    return v;
}
__device__ __forceinline__ unsigned branch_b(unsigned v) {
    for (int k = 0; k < DIV_ITERS; k++) v = v * 22695477u + 1u;
    return v;
}
__global__ void branch_divergent(unsigned *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (i % 2 == 0) ? branch_a(d[i]) : branch_b(d[i]);
}
__global__ void branch_warp_uniform(unsigned *d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = ((i / 32) % 2 == 0) ? branch_a(d[i]) : branch_b(d[i]);
}

// ---------------------------------------------------------------- histogram
#define NBINS 256

// Every thread atomically updates the same global bins: heavy contention.
__global__ void histo_global(const unsigned char *data, unsigned *bins, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&bins[data[i]], 1u);
}

// Privatization: each block counts into its own shared-memory histogram
// (cheap shared atomics), then merges into global memory once per bin.
__global__ void histo_private(const unsigned char *data, unsigned *bins, int n) {
    __shared__ unsigned local[NBINS];
    for (int b = threadIdx.x; b < NBINS; b += blockDim.x) local[b] = 0;
    __syncthreads();

    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        atomicAdd(&local[data[i]], 1u);
    __syncthreads();

    for (int b = threadIdx.x; b < NBINS; b += blockDim.x)
        if (local[b]) atomicAdd(&bins[b], local[b]);
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : (1 << 24) + 5;
    int fails = 0;
    size_t fb = (size_t)n * 4;
    printf("elementwise: n=%d\n", n);

    // ---- relu / sigmoid ----
    float *h = (float *)malloc(fb), *out = (float *)malloc(fb), *ref = (float *)malloc(fb);
    fill_random(h, n, -6.f, 6.f, 7);
    float *da, *db;
    CUDA_CHECK(cudaMalloc(&da, fb));
    CUDA_CHECK(cudaMalloc(&db, fb));
    CUDA_CHECK(cudaMemcpy(da, h, fb, cudaMemcpyHostToDevice));
    int blocks = ceil_div(n, BS), blocks4 = ceil_div(ceil_div(n, 4), BS);

    printf("correctness:\n");
    for (int i = 0; i < n; i++) ref[i] = h[i] > 0 ? h[i] : 0;
    relu_f32<<<blocks, BS>>>(da, db, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(out, db, fb, cudaMemcpyDeviceToHost));
    fails += !check_f32("relu f32", out, ref, n, 0, 0);
    CUDA_CHECK(cudaMemset(db, 0xFF, fb));
    relu_f32x4<<<blocks4, BS>>>(da, db, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(out, db, fb, cudaMemcpyDeviceToHost));
    fails += !check_f32("relu f32x4", out, ref, n, 0, 0);

    for (int i = 0; i < n; i++) ref[i] = 1.0f / (1.0f + expf(-h[i]));
    sigmoid_f32<<<blocks, BS>>>(da, db, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(out, db, fb, cudaMemcpyDeviceToHost));
    fails += !check_f32("sigmoid f32", out, ref, n, 1e-6, 1e-5);

    // half version: reference from the rounded half inputs
    __half *hh = (__half *)malloc((size_t)n * 2), *ho = (__half *)malloc((size_t)n * 2);
    for (int i = 0; i < n; i++) {
        hh[i] = __float2half(h[i]);
        ref[i] = 1.0f / (1.0f + expf(-__half2float(hh[i])));
    }
    __half *dha, *dhb;
    CUDA_CHECK(cudaMalloc(&dha, (size_t)n * 2));
    CUDA_CHECK(cudaMalloc(&dhb, (size_t)n * 2));
    CUDA_CHECK(cudaMemcpy(dha, hh, (size_t)n * 2, cudaMemcpyHostToDevice));
    sigmoid_f16<<<blocks, BS>>>(dha, dhb, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(ho, dhb, (size_t)n * 2, cudaMemcpyDeviceToHost));
    for (int i = 0; i < n; i++) out[i] = __half2float(ho[i]);
    fails += !check_f32("sigmoid f16", out, ref, n, 1e-3, 2e-3);

    // ---- divergence ----
    unsigned *hd = (unsigned *)malloc(fb), *rd = (unsigned *)malloc(fb), *od = (unsigned *)malloc(fb);
    for (int i = 0; i < n; i++) hd[i] = (unsigned)i * 2654435761u;
    unsigned *dd;
    CUDA_CHECK(cudaMalloc(&dd, fb));
    for (int variant = 0; variant < 2; variant++) {
        for (int i = 0; i < n; i++) {
            bool use_a = variant == 0 ? (i % 2 == 0) : ((i / 32) % 2 == 0);
            unsigned v = hd[i];
            for (int k = 0; k < DIV_ITERS; k++)
                v = use_a ? v * 1664525u + 1013904223u : v * 22695477u + 1u;
            rd[i] = v;
        }
        CUDA_CHECK(cudaMemcpy(dd, hd, fb, cudaMemcpyHostToDevice));
        if (variant == 0) branch_divergent<<<blocks, BS>>>(dd, n);
        else branch_warp_uniform<<<blocks, BS>>>(dd, n);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(od, dd, fb, cudaMemcpyDeviceToHost));
        fails += !check_exact_msg(variant == 0 ? "branch divergent" : "branch warp-uniform",
                                  count_mismatch(od, rd, n));
    }

    // ---- histogram (skewed data: AND of two randoms favors small values) ----
    unsigned char *hdat = (unsigned char *)malloc(n);
    uint64_t s = 99;
    for (int i = 0; i < n; i++) hdat[i] = (unsigned char)(rng_next(&s) >> 33) & (unsigned char)(rng_next(&s) >> 35);
    unsigned href[NBINS] = {0}, hgot[NBINS];
    for (int i = 0; i < n; i++) href[hdat[i]]++;
    unsigned char *ddat;
    unsigned *dbins;
    CUDA_CHECK(cudaMalloc(&ddat, n));
    CUDA_CHECK(cudaMalloc(&dbins, NBINS * 4));
    CUDA_CHECK(cudaMemcpy(ddat, hdat, n, cudaMemcpyHostToDevice));
    int hblocks = 256;
    CUDA_CHECK(cudaMemset(dbins, 0, NBINS * 4));
    histo_global<<<hblocks, BS>>>(ddat, dbins, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(hgot, dbins, NBINS * 4, cudaMemcpyDeviceToHost));
    fails += !check_exact_msg("histogram global atomics", count_mismatch(hgot, href, NBINS));
    CUDA_CHECK(cudaMemset(dbins, 0, NBINS * 4));
    histo_private<<<hblocks, BS>>>(ddat, dbins, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(hgot, dbins, NBINS * 4, cudaMemcpyDeviceToHost));
    fails += !check_exact_msg("histogram privatized", count_mismatch(hgot, href, NBINS));

    // ---- timing ----
    print_header("timing", "GB/s");
    print_row("relu f32", time_ms([&] { relu_f32<<<blocks, BS>>>(da, db, n); }), 2.0 * n * 4);
    print_row("relu f32x4", time_ms([&] { relu_f32x4<<<blocks4, BS>>>(da, db, n); }), 2.0 * n * 4);
    print_row("sigmoid f32", time_ms([&] { sigmoid_f32<<<blocks, BS>>>(da, db, n); }), 2.0 * n * 4);
    print_row("sigmoid f16", time_ms([&] { sigmoid_f16<<<blocks, BS>>>(dha, dhb, n); }), 2.0 * n * 2);
    print_row("branch divergent", time_ms([&] { branch_divergent<<<blocks, BS>>>(dd, n); }), 2.0 * n * 4);
    print_row("branch warp-uniform", time_ms([&] { branch_warp_uniform<<<blocks, BS>>>(dd, n); }), 2.0 * n * 4);
    print_row("histogram global atomics", time_ms([&] { histo_global<<<hblocks, BS>>>(ddat, dbins, n); }), (double)n);
    print_row("histogram privatized", time_ms([&] { histo_private<<<hblocks, BS>>>(ddat, dbins, n); }), (double)n);

    cudaFree(da); cudaFree(db); cudaFree(dha); cudaFree(dhb); cudaFree(dd); cudaFree(ddat); cudaFree(dbins);
    free(h); free(out); free(ref); free(hh); free(ho); free(hd); free(rd); free(od); free(hdat);
    return finish("elementwise", fails);
}
