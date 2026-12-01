// Row-wise softmax over a [rows, cols] fp32 matrix.
//   1. naive 3-pass   one thread per row: max, sum of exp, normalize
//   2. block-reduction one block per row, shared-memory tree reductions
//   3. online softmax  one warp per row, single pass computing running
//                      max and sum together, merged with warp shuffles
#include <float.h>
#include "../common.cuh"

#define BLOCK 256

// 1. Three passes over the row in global memory, one thread per row.
//    Neighboring threads read addresses `cols` floats apart (uncoalesced).
__global__ void softmax_naive(const float *in, float *out, int rows, int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const float *x = in + (size_t)row * cols;
    float *y = out + (size_t)row * cols;
    float m = -INFINITY;
    for (int i = 0; i < cols; i++) m = fmaxf(m, x[i]);          // pass 1: max
    float sum = 0.f;
    for (int i = 0; i < cols; i++) sum += expf(x[i] - m);       // pass 2: sum
    for (int i = 0; i < cols; i++) y[i] = expf(x[i] - m) / sum; // pass 3: write
}

// 2. One block per row. Threads stride across the row (coalesced), reduce
//    their partial max / sum in shared memory with a tree.
//    Launch with BLOCK threads and BLOCK * sizeof(float) dynamic shared memory.
__global__ void softmax_block(const float *in, float *out, int rows, int cols) {
    extern __shared__ float sdata[];
    int row = blockIdx.x, tid = threadIdx.x;
    const float *x = in + (size_t)row * cols;
    float *y = out + (size_t)row * cols;

    float m = -INFINITY;
    for (int i = tid; i < cols; i += blockDim.x) m = fmaxf(m, x[i]);
    sdata[tid] = m;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) sdata[tid] = fmaxf(sdata[tid], sdata[tid + stride]);
        __syncthreads();
    }
    float row_max = sdata[0];
    __syncthreads();  // everyone has read sdata[0] before it is reused

    float sum = 0.f;
    for (int i = tid; i < cols; i += blockDim.x) sum += expf(x[i] - row_max);
    sdata[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (tid < stride) sdata[tid] += sdata[tid + stride];
        __syncthreads();
    }
    float row_sum = sdata[0];

    for (int i = tid; i < cols; i += blockDim.x) y[i] = expf(x[i] - row_max) / row_sum;
}

// 3. Online softmax (Milakov & Gimelshein). Keep running (m, d) where
//    d = sum exp(x - m). On a new value x:
//        m' = max(m, x);  d = d * exp(m - m') + exp(x - m');  m = m'
//    This replaces the separate max pass and sum pass with one pass.
__device__ __forceinline__ float rescale(float m_old, float m_new) {
    return m_old == -INFINITY ? 0.f : expf(m_old - m_new);  // avoids -inf - -inf = NaN
}

__global__ void softmax_online_warp(const float *in, float *out, int rows, int cols) {
    int warps_per_block = blockDim.x / 32;
    int row = blockIdx.x * warps_per_block + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (row >= rows) return;  // whole warp exits together, no shuffle hazard
    const float *x = in + (size_t)row * cols;
    float *y = out + (size_t)row * cols;

    // Each lane processes a strided slice with the online update.
    float m = -INFINITY, d = 0.f;
    for (int i = lane; i < cols; i += 32) {
        float v = x[i];
        float m_new = fmaxf(m, v);
        d = d * rescale(m, m_new) + expf(v - m_new);
        m = m_new;
    }
    // Merge the 32 lane states: (m1,d1) + (m2,d2) = (m, d1*e^(m1-m) + d2*e^(m2-m)).
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m2 = __shfl_xor_sync(0xFFFFFFFFu, m, offset);
        float d2 = __shfl_xor_sync(0xFFFFFFFFu, d, offset);
        float m_new = fmaxf(m, m2);
        d = d * rescale(m, m_new) + d2 * rescale(m2, m_new);
        m = m_new;
    }
    // xor-butterfly: all lanes now hold the final (m, d).
    float inv = 1.0f / d;
    for (int i = lane; i < cols; i += 32) y[i] = expf(x[i] - m) * inv;
}

enum { V_NAIVE, V_BLOCK, V_ONLINE, NUM_V };
static const char *vname[NUM_V] = {"naive 3-pass (thread/row)", "block reduction (block/row)",
                                   "online single-pass (warp/row)"};

static void launch(int v, const float *in, float *out, int rows, int cols) {
    switch (v) {
    case V_NAIVE: softmax_naive<<<ceil_div(rows, 128), 128>>>(in, out, rows, cols); break;
    case V_BLOCK: softmax_block<<<rows, BLOCK, BLOCK * sizeof(float)>>>(in, out, rows, cols); break;
    case V_ONLINE: softmax_online_warp<<<ceil_div(rows, BLOCK / 32), BLOCK>>>(in, out, rows, cols); break;
    }
}

static void cpu_softmax(const float *in, double *out, int rows, int cols) {
    for (int r = 0; r < rows; r++) {
        double m = -1e300, s = 0;
        for (int c = 0; c < cols; c++) m = fmax(m, in[(size_t)r * cols + c]);
        for (int c = 0; c < cols; c++) s += exp(in[(size_t)r * cols + c] - m);
        for (int c = 0; c < cols; c++) out[(size_t)r * cols + c] = exp(in[(size_t)r * cols + c] - m) / s;
    }
}

int main(int argc, char **argv) {
    int big_rows = argc > 1 ? atoi(argv[1]) : 8192;
    int big_cols = argc > 2 ? atoi(argv[2]) : 2048;
    int fails = 0;

    // Small odd shapes (cols < 32, not a multiple of 32/256). Large logits test max subtraction.
    int shapes[][2] = {{127, 1000}, {33, 7}, {5, 4099}};
    printf("softmax: correctness vs double CPU\n");
    for (auto &sh : shapes) {
        int rows = sh[0], cols = sh[1];
        size_t n = (size_t)rows * cols;
        float *h = (float *)malloc(n * 4), *o = (float *)malloc(n * 4);
        double *r = (double *)malloc(n * sizeof(double));
        fill_random(h, n, -50.f, 50.f, 51);
        cpu_softmax(h, r, rows, cols);
        float *din, *dout;
        CUDA_CHECK(cudaMalloc(&din, n * 4));
        CUDA_CHECK(cudaMalloc(&dout, n * 4));
        CUDA_CHECK(cudaMemcpy(din, h, n * 4, cudaMemcpyHostToDevice));
        for (int v = 0; v < NUM_V; v++) {
            CUDA_CHECK(cudaMemset(dout, 0xFF, n * 4));
            launch(v, din, dout, rows, cols);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(o, dout, n * 4, cudaMemcpyDeviceToHost));
            char name[96];
            snprintf(name, sizeof(name), "%s %dx%d", vname[v], rows, cols);
            fails += !check_f32(name, o, r, n, 1e-6, 1e-4);
        }
        cudaFree(din); cudaFree(dout);
        free(h); free(o); free(r);
    }

    size_t n = (size_t)big_rows * big_cols;
    float *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, n * 4));
    CUDA_CHECK(cudaMalloc(&dout, n * 4));
    float *h = (float *)malloc(n * 4);
    fill_random(h, n, -10.f, 10.f, 52);
    CUDA_CHECK(cudaMemcpy(din, h, n * 4, cudaMemcpyHostToDevice));
    free(h);

    printf("\ntiming %d x %d (effective GB/s counts one read + one write)\n", big_rows, big_cols);
    print_header("softmax", "GB/s");
    for (int v = 0; v < NUM_V; v++) {
        float ms = time_ms([&] { launch(v, din, dout, big_rows, big_cols); });
        print_row(vname[v], ms, 2.0 * n * 4);
    }
    cudaFree(din); cudaFree(dout);
    return finish("softmax", fails);
}
