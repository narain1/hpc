// Vector add, from the simplest kernel to vectorized / coarsened versions.
// Memory bound: every variant moves 3 * n * sizeof(T) bytes.
#include <cuda_fp16.h>
#include "../common.cuh"

#define BS 256

// 1. One thread per element.
__global__ void add_scalar(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// 2. Grid-stride loop: any grid size covers any n.
__global__ void add_grid_stride(const float *a, const float *b, float *c, int n) {
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride)
        c[i] = a[i] + b[i];
}

// 3. float4: one 128-bit load/store per operand (4x fewer instructions).
//    Pointers from cudaMalloc are 256-byte aligned. Leftover n % 4 elements
//    are handled by the first few threads.
__global__ void add_float4(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n / 4;
    if (i < n4) {
        float4 x = reinterpret_cast<const float4 *>(a)[i];
        float4 y = reinterpret_cast<const float4 *>(b)[i];
        float4 z = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
        reinterpret_cast<float4 *>(c)[i] = z;
    }
    int tail = n - n4 * 4;
    if (i < tail) c[n4 * 4 + i] = a[n4 * 4 + i] + b[n4 * 4 + i];
}

// 4. Thread coarsening: each thread does COARSE elements. Elements of one
//    thread are blockDim.x apart so a warp still reads contiguous memory.
#define COARSE 4
__global__ void add_coarsened(const float *a, const float *b, float *c, int n) {
    int base = blockIdx.x * blockDim.x * COARSE + threadIdx.x;
    for (int k = 0; k < COARSE; k++) {
        int i = base + k * blockDim.x;
        if (i < n) c[i] = a[i] + b[i];
    }
}

// 5. Broadcast add (from the old vec-add1.cu): c[r][col] = a[r][col] + b[r]
//    for an n x m matrix a and a length-n vector b, using a grid-stride loop.
__global__ void add_row_broadcast(const float *a, const float *b, float *c, int n, int m) {
    long long total = (long long)n * m;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride)
        c[i] = a[i] + b[i / m];
}

// ---- half precision ----
// 6. Scalar half add (reference for the packed versions).
__global__ void add_half(const __half *a, const __half *b, __half *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = __hadd(a[i], b[i]);
}

// 7. half2: __hadd2 adds two halves with one instruction.
__global__ void add_half2(const __half *a, const __half *b, __half *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n2 = n / 2;
    if (i < n2) {
        __half2 x = reinterpret_cast<const __half2 *>(a)[i];
        __half2 y = reinterpret_cast<const __half2 *>(b)[i];
        reinterpret_cast<__half2 *>(c)[i] = __hadd2(x, y);
    }
    if (i == 0 && (n & 1)) c[n - 1] = __hadd(a[n - 1], b[n - 1]);
}

// 8. half2 x4 per thread: one 128-bit load = 8 halves (the old "f16x8").
__global__ void add_half8(const __half *a, const __half *b, __half *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n8 = n / 8;
    if (i < n8) {
        float4 xa = reinterpret_cast<const float4 *>(a)[i];  // raw 128 bits
        float4 xb = reinterpret_cast<const float4 *>(b)[i];
        __half2 *pa = reinterpret_cast<__half2 *>(&xa);
        __half2 *pb = reinterpret_cast<__half2 *>(&xb);
        float4 xc;
        __half2 *pc = reinterpret_cast<__half2 *>(&xc);
        for (int k = 0; k < 4; k++) pc[k] = __hadd2(pa[k], pb[k]);
        reinterpret_cast<float4 *>(c)[i] = xc;
    }
    int tail = n - n8 * 8;
    if (i < tail) c[n8 * 8 + i] = __hadd(a[n8 * 8 + i], b[n8 * 8 + i]);
}

int main(int argc, char **argv) {
    // Default n is not a multiple of 8 so the tail paths get tested.
    int n = argc > 1 ? atoi(argv[1]) : (1 << 24) + 3;
    int fails = 0;
    size_t fb = (size_t)n * sizeof(float), hb = (size_t)n * sizeof(__half);
    printf("vector_add: n=%d\n", n);

    float *ha = (float *)malloc(fb), *hb_ = (float *)malloc(fb), *hc = (float *)malloc(fb);
    float *ref = (float *)malloc(fb);
    fill_random(ha, n, -1.f, 1.f, 1);
    fill_random(hb_, n, -1.f, 1.f, 2);
    for (int i = 0; i < n; i++) ref[i] = ha[i] + hb_[i];

    float *da, *db, *dc;
    CUDA_CHECK(cudaMalloc(&da, fb));
    CUDA_CHECK(cudaMalloc(&db, fb));
    CUDA_CHECK(cudaMalloc(&dc, fb));
    CUDA_CHECK(cudaMemcpy(da, ha, fb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(db, hb_, fb, cudaMemcpyHostToDevice));

    int blocks = ceil_div(n, BS);
    int blocks_gs = 1024;  // fixed grid for the grid-stride version
    // Launch macros keep the checks below short.
    #define RUN_F32(NAME, KERNEL, GRID)                                              \
        {                                                                            \
            CUDA_CHECK(cudaMemset(dc, 0xFF, fb));                                    \
            KERNEL<<<GRID, BS>>>(da, db, dc, n);                                     \
            CUDA_CHECK_LAUNCH();                                                     \
            CUDA_CHECK(cudaMemcpy(hc, dc, fb, cudaMemcpyDeviceToHost));              \
            fails += !check_f32(NAME, hc, ref, n, 0, 0);                             \
        }
    printf("correctness (float, exact):\n");
    RUN_F32("scalar", add_scalar, blocks)
    RUN_F32("grid-stride", add_grid_stride, blocks_gs)
    RUN_F32("float4", add_float4, ceil_div(ceil_div(n, 4), BS))
    RUN_F32("coarsened x4", add_coarsened, ceil_div(n, BS * COARSE))

    // Broadcast add on an n_r x m matrix.
    int nr = 1024, m = 513;
    {
        size_t tot = (size_t)nr * m;
        float *x = (float *)malloc(tot * 4), *v = (float *)malloc(nr * 4);
        float *r = (float *)malloc(tot * 4), *o = (float *)malloc(tot * 4);
        fill_random(x, tot, -1, 1, 3);
        fill_random(v, nr, -1, 1, 4);
        for (size_t i = 0; i < tot; i++) r[i] = x[i] + v[i / m];
        float *dx, *dv, *dy;
        CUDA_CHECK(cudaMalloc(&dx, tot * 4));
        CUDA_CHECK(cudaMalloc(&dv, nr * 4));
        CUDA_CHECK(cudaMalloc(&dy, tot * 4));
        CUDA_CHECK(cudaMemcpy(dx, x, tot * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dv, v, nr * 4, cudaMemcpyHostToDevice));
        add_row_broadcast<<<256, BS>>>(dx, dv, dy, nr, m);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(o, dy, tot * 4, cudaMemcpyDeviceToHost));
        fails += !check_f32("row broadcast (1024x513)", o, r, tot, 0, 0);
        cudaFree(dx); cudaFree(dv); cudaFree(dy);
        free(x); free(v); free(r); free(o);
    }

    // Half precision. Reference is computed from the rounded half inputs.
    __half *h_ha = (__half *)malloc(hb), *h_hb = (__half *)malloc(hb), *h_hc = (__half *)malloc(hb);
    float *href = (float *)malloc(fb), *hout = (float *)malloc(fb);
    for (int i = 0; i < n; i++) {
        h_ha[i] = __float2half(ha[i]);
        h_hb[i] = __float2half(hb_[i]);
        href[i] = __half2float(h_ha[i]) + __half2float(h_hb[i]);
    }
    __half *dha, *dhb, *dhc;
    CUDA_CHECK(cudaMalloc(&dha, hb));
    CUDA_CHECK(cudaMalloc(&dhb, hb));
    CUDA_CHECK(cudaMalloc(&dhc, hb));
    CUDA_CHECK(cudaMemcpy(dha, h_ha, hb, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dhb, h_hb, hb, cudaMemcpyHostToDevice));
    // Output is rounded to half: error <= half an fp16 ulp (rel 2^-11).
    #define RUN_F16(NAME, KERNEL, GRID)                                              \
        {                                                                            \
            CUDA_CHECK(cudaMemset(dhc, 0xFF, hb));                                   \
            KERNEL<<<GRID, BS>>>(dha, dhb, dhc, n);                                  \
            CUDA_CHECK_LAUNCH();                                                     \
            CUDA_CHECK(cudaMemcpy(h_hc, dhc, hb, cudaMemcpyDeviceToHost));           \
            for (int i = 0; i < n; i++) hout[i] = __half2float(h_hc[i]);             \
            fails += !check_f32(NAME, hout, href, n, 1e-6, 1e-3);                    \
        }
    printf("correctness (half):\n");
    RUN_F16("half scalar", add_half, blocks)
    RUN_F16("half2", add_half2, ceil_div(ceil_div(n, 2), BS))
    RUN_F16("half x8 (128-bit)", add_half8, ceil_div(ceil_div(n, 8), BS))

    print_header("timing (effective bandwidth)", "GB/s");
    double fbytes = 3.0 * n * 4, hbytes = 3.0 * n * 2;
    print_row("scalar", time_ms([&] { add_scalar<<<blocks, BS>>>(da, db, dc, n); }), fbytes);
    print_row("grid-stride", time_ms([&] { add_grid_stride<<<blocks_gs, BS>>>(da, db, dc, n); }), fbytes);
    print_row("float4", time_ms([&] { add_float4<<<ceil_div(ceil_div(n, 4), BS), BS>>>(da, db, dc, n); }), fbytes);
    print_row("coarsened x4", time_ms([&] { add_coarsened<<<ceil_div(n, BS * COARSE), BS>>>(da, db, dc, n); }), fbytes);
    print_row("half scalar", time_ms([&] { add_half<<<blocks, BS>>>(dha, dhb, dhc, n); }), hbytes);
    print_row("half2", time_ms([&] { add_half2<<<ceil_div(ceil_div(n, 2), BS), BS>>>(dha, dhb, dhc, n); }), hbytes);
    print_row("half x8", time_ms([&] { add_half8<<<ceil_div(ceil_div(n, 8), BS), BS>>>(dha, dhb, dhc, n); }), hbytes);

    cudaFree(da); cudaFree(db); cudaFree(dc); cudaFree(dha); cudaFree(dhb); cudaFree(dhc);
    free(ha); free(hb_); free(hc); free(ref); free(h_ha); free(h_hb); free(h_hc); free(href); free(hout);
    return finish("vector_add", fails);
}
