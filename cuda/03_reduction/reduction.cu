// Sum reduction, optimized step by step. Works for any n.
//
// Every kernel produces one partial sum per block. The host driver keeps
// launching the same kernel on the partial sums (second pass, third pass...)
// until one value is left. Variant 5 uses atomicAdd instead of extra passes.
#include "../common.cuh"

#define BS 256  // threads per block, must be a power of two and a multiple of 32

// Each thread first sums a strided slice of the input into a register.
// With a full grid (one element per thread) the loop runs once.
__device__ __forceinline__ float load_partial(const float *in, int n) {
    float sum = 0.f;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) sum += in[i];
    return sum;
}

// 1. Interleaved addressing. Active threads are tid % (2*stride) == 0, so
//    lanes inside one warp diverge and most are idle (the original kernel).
__global__ void reduce_interleaved(const float *in, float *out, int n) {
    __shared__ float s[BS];
    int tid = threadIdx.x;
    s[tid] = load_partial(in, n);
    __syncthreads();
    for (int stride = 1; stride < blockDim.x; stride *= 2) {
        if (tid % (2 * stride) == 0) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// 2. Sequential addressing. Active threads are the first `stride` threads,
//    so whole warps retire together and there is no intra-warp divergence.
__global__ void reduce_sequential(const float *in, float *out, int n) {
    __shared__ float s[BS];
    int tid = threadIdx.x;
    s[tid] = load_partial(in, n);
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}

// 3. Same tree as 2, but the host launches a capped grid, so each thread
//    first accumulates many elements in a register (fewer blocks, fewer
//    partial sums, less second-pass work). Kernel code is shared with 2.

// 4. Warp-shuffle final stage: the tree only runs in registers inside each
//    warp (no shared memory, no __syncthreads); shared memory holds one
//    value per warp.
__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1)
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    return v;
}
__device__ __forceinline__ float block_sum_shuffle(float v) {
    __shared__ float warp_part[BS / 32];
    int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) warp_part[warp] = v;
    __syncthreads();
    // First warp reduces the per-warp sums.
    v = (threadIdx.x < BS / 32) ? warp_part[lane] : 0.f;
    if (warp == 0) v = warp_sum(v);
    return v;  // valid in thread 0
}
__global__ void reduce_shuffle(const float *in, float *out, int n) {
    float v = block_sum_shuffle(load_partial(in, n));
    if (threadIdx.x == 0) out[blockIdx.x] = v;
}

// 5. Same block sum, but each block adds into a single float with atomicAdd:
//    one launch, no second pass. Float add order is not fixed, so the
//    result can differ by rounding between runs.
__global__ void reduce_atomic(const float *in, float *out, int n) {
    float v = block_sum_shuffle(load_partial(in, n));
    if (threadIdx.x == 0) atomicAdd(out, v);
}

typedef void (*reduce_fn)(const float *, float *, int);

// Multi-pass driver. buf0/buf1 must hold ceil(n / BS) floats.
// Returns the device pointer that holds the final sum.
static float *reduce_multipass(reduce_fn k, int max_blocks, const float *d_in, int n,
                               float *buf0, float *buf1) {
    const float *src = d_in;
    float *dst = buf0;
    do {
        int blocks = ceil_div(n, BS);
        if (blocks > max_blocks) blocks = max_blocks;
        k<<<blocks, BS>>>(src, dst, n);
        n = blocks;
        src = dst;
        dst = (dst == buf0) ? buf1 : buf0;
    } while (n > 1);
    return (float *)src;
}

struct Variant { const char *name; reduce_fn fn; int max_blocks; };

int main(int argc, char **argv) {
    int big_n = argc > 1 ? atoi(argv[1]) : (1 << 24) + 37;
    int fails = 0;
    Variant variants[] = {
        {"interleaved (divergent)", reduce_interleaved, 1 << 30},
        {"sequential addressing", reduce_sequential, 1 << 30},
        {"sequential + grid-stride", reduce_sequential, 1024},
        {"warp shuffle", reduce_shuffle, 1024},
    };
    const int nv = sizeof(variants) / sizeof(variants[0]);

    int sizes[] = {1, 31, 256, 1000, 4097, 100003, big_n};
    int max_n = big_n;
    for (int s : sizes) if (s > max_n) max_n = s;

    float *h = (float *)malloc((size_t)max_n * 4);
    fill_random(h, max_n, 0.f, 1.f, 5);
    float *d_in, *buf0, *buf1, *d_acc;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)max_n * 4));
    CUDA_CHECK(cudaMalloc(&buf0, (size_t)(ceil_div(max_n, BS) + 1) * 4));
    CUDA_CHECK(cudaMalloc(&buf1, (size_t)(ceil_div(max_n, BS) + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_acc, 4));
    CUDA_CHECK(cudaMemcpy(d_in, h, (size_t)max_n * 4, cudaMemcpyHostToDevice));

    printf("reduction: correctness (sum of uniform [0,1), vs double CPU sum)\n");
    for (int si = 0; si < (int)(sizeof(sizes) / sizeof(sizes[0])); si++) {
        int n = sizes[si];
        double ref = 0;
        for (int i = 0; i < n; i++) ref += h[i];
        char name[64];
        for (int v = 0; v < nv + 1; v++) {
            float got;
            if (v < nv) {
                float *res = reduce_multipass(variants[v].fn, variants[v].max_blocks, d_in, n, buf0, buf1);
                CUDA_CHECK_LAUNCH();
                CUDA_CHECK(cudaMemcpy(&got, res, 4, cudaMemcpyDeviceToHost));
                snprintf(name, sizeof(name), "%s n=%d", variants[v].name, n);
            } else {
                CUDA_CHECK(cudaMemset(d_acc, 0, 4));
                reduce_atomic<<<min(ceil_div(n, BS), 1024), BS>>>(d_in, d_acc, n);
                CUDA_CHECK_LAUNCH();
                CUDA_CHECK(cudaMemcpy(&got, d_acc, 4, cudaMemcpyDeviceToHost));
                snprintf(name, sizeof(name), "shuffle + atomicAdd n=%d", n);
            }
            double ref_arr = ref;
            fails += !check_f32(name, &got, &ref_arr, 1, 1e-6, 1e-4);
        }
    }

    printf("\ntiming at n=%d\n", big_n);
    print_header("sum reduction", "GB/s");
    double bytes = (double)big_n * 4;
    for (int v = 0; v < nv; v++) {
        float ms = time_ms([&] { reduce_multipass(variants[v].fn, variants[v].max_blocks, d_in, big_n, buf0, buf1); });
        print_row(variants[v].name, ms, bytes);
    }
    float ms = time_ms([&] {
        CUDA_CHECK(cudaMemsetAsync(d_acc, 0, 4));
        reduce_atomic<<<min(ceil_div(big_n, BS), 1024), BS>>>(d_in, d_acc, big_n);
    });
    print_row("shuffle + atomicAdd", ms, bytes);

    cudaFree(d_in); cudaFree(buf0); cudaFree(buf1); cudaFree(d_acc);
    free(h);
    return finish("reduction", fails);
}
