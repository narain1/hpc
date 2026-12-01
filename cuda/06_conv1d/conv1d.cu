// 1D convolution ("same" size, zero padding, centered odd-width mask):
//   out[i] = sum_j in[i - r + j] * mask[j],  r = width / 2
//   1. naive          mask read from global memory
//   2. constant mem   mask in __constant__ memory (cached, broadcast to warp)
//   3. tiled, caching only the tile body in shared memory; halo cells are read
//      from global (they are likely L2 hits). (the old conv2.cu)
//   4. tiled with halo: tile + 2r halo cells are all staged in shared memory
#include "../common.cuh"

#define TILE 256
#define MAX_MASK 63
__constant__ float c_mask[MAX_MASK];

// 1. naive: every thread re-reads the mask from global memory.
__global__ void conv_naive(const float *in, const float *mask, float *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = width / 2;
    float sum = 0.f;
    for (int j = 0; j < width; j++) {
        int idx = i - r + j;
        if (idx >= 0 && idx < n) sum += in[idx] * mask[j];
    }
    out[i] = sum;
}

// 2. mask in constant memory: all threads read the same mask[j] at the same
//    time, which constant cache serves as a broadcast.
__global__ void conv_const(const float *in, float *out, int n, int width) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int r = width / 2;
    float sum = 0.f;
    for (int j = 0; j < width; j++) {
        int idx = i - r + j;
        if (idx >= 0 && idx < n) sum += in[idx] * c_mask[j];
    }
    out[i] = sum;
}

// 3. tile body in shared memory, halo from global (served by L2).
__global__ void conv_tiled_caching(const float *in, float *out, int n, int width) {
    __shared__ float ds[TILE];
    int tid = threadIdx.x;
    int i = blockIdx.x * TILE + tid;
    int r = width / 2;
    ds[tid] = (i < n) ? in[i] : 0.f;
    __syncthreads();

    int tile_start = blockIdx.x * TILE, tile_end = tile_start + TILE;
    float sum = 0.f;
    for (int j = 0; j < width; j++) {
        int idx = i - r + j;
        if (idx >= 0 && idx < n) {
            if (idx >= tile_start && idx < tile_end) sum += ds[tid + j - r] * c_mask[j];
            else sum += in[idx] * c_mask[j];  // halo cell owned by a neighbor block
        }
    }
    if (i < n) out[i] = sum;
}

// 4. full halo staged in shared memory: tile[k] holds in[tile_start - r + k].
//    The block cooperatively loads TILE + 2r elements, then every read in the
//    inner loop hits shared memory. Dynamic shared memory, size set at launch.
__global__ void conv_tiled_halo(const float *in, float *out, int n, int width) {
    extern __shared__ float tile[];
    int tid = threadIdx.x;
    int r = width / 2;
    int base = blockIdx.x * TILE - r;  // global index of tile[0]
    for (int k = tid; k < TILE + 2 * r; k += TILE) {
        int g = base + k;
        tile[k] = (g >= 0 && g < n) ? in[g] : 0.f;  // zero padding outside
    }
    __syncthreads();

    int i = blockIdx.x * TILE + tid;
    if (i < n) {
        float sum = 0.f;
        for (int j = 0; j < width; j++) sum += tile[tid + j] * c_mask[j];
        out[i] = sum;
    }
}

static void cpu_conv(const float *in, const float *mask, double *out, int n, int width) {
    int r = width / 2;
    for (int i = 0; i < n; i++) {
        double s = 0;
        for (int j = 0; j < width; j++) {
            int idx = i - r + j;
            if (idx >= 0 && idx < n) s += (double)in[idx] * mask[j];
        }
        out[i] = s;
    }
}

enum { V_NAIVE, V_CONST, V_CACHING, V_HALO, NUM_V };
static const char *vname[NUM_V] = {"naive (global mask)", "constant-memory mask",
                                   "tiled, halo from global", "tiled, halo in shared"};

static void launch(int v, const float *d_in, const float *d_mask, float *d_out, int n, int width) {
    int blocks = ceil_div(n, TILE);
    switch (v) {
    case V_NAIVE: conv_naive<<<blocks, TILE>>>(d_in, d_mask, d_out, n, width); break;
    case V_CONST: conv_const<<<blocks, TILE>>>(d_in, d_out, n, width); break;
    case V_CACHING: conv_tiled_caching<<<blocks, TILE>>>(d_in, d_out, n, width); break;
    case V_HALO: conv_tiled_halo<<<blocks, TILE, (TILE + width - 1) * sizeof(float)>>>(d_in, d_out, n, width); break;
    }
}

int main(int argc, char **argv) {
    int big_n = argc > 1 ? atoi(argv[1]) : (1 << 24) + 11;
    int fails = 0;
    int widths[] = {1, 3, 7, 31, MAX_MASK};
    int small_n = 100003;  // not a multiple of TILE

    int max_n = big_n > small_n ? big_n : small_n;
    float *h_in = (float *)malloc((size_t)max_n * 4), *h_out = (float *)malloc((size_t)max_n * 4);
    double *ref = (double *)malloc((size_t)max_n * sizeof(double));
    fill_random(h_in, max_n, -1, 1, 41);
    float h_mask[MAX_MASK];
    fill_random(h_mask, MAX_MASK, -1, 1, 42);

    float *d_in, *d_out, *d_mask;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)max_n * 4));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_n * 4));
    CUDA_CHECK(cudaMalloc(&d_mask, MAX_MASK * 4));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, (size_t)max_n * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_mask, h_mask, MAX_MASK * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpyToSymbol(c_mask, h_mask, MAX_MASK * 4));

    printf("conv1d: correctness n=%d vs double CPU\n", small_n);
    for (int w : widths) {
        cpu_conv(h_in, h_mask, ref, small_n, w);
        for (int v = 0; v < NUM_V; v++) {
            CUDA_CHECK(cudaMemset(d_out, 0xFF, (size_t)small_n * 4));
            launch(v, d_in, d_mask, d_out, small_n, w);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(h_out, d_out, (size_t)small_n * 4, cudaMemcpyDeviceToHost));
            char name[80];
            snprintf(name, sizeof(name), "%s w=%d", vname[v], w);
            fails += !check_f32(name, h_out, ref, small_n, 1e-4, 1e-4);
        }
    }

    int w = 15;
    printf("\ntiming n=%d, mask width %d\n", big_n, w);
    print_header("conv1d", "GFLOP/s");
    for (int v = 0; v < NUM_V; v++) {
        float ms = time_ms([&] { launch(v, d_in, d_mask, d_out, big_n, w); });
        print_row(vname[v], ms, 2.0 * big_n * w);
    }

    cudaFree(d_in); cudaFree(d_out); cudaFree(d_mask);
    free(h_in); free(h_out); free(ref);
    return finish("conv1d", fails);
}
