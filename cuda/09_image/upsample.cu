// upsample_nearest_2d for NCHW tensors (like torch.nn.functional.interpolate
// mode="nearest"): out[n][c][oy][ox] = in[n][c][oy * H / OH][ox * W / OW],
// using exact integer floor division.
#include "../common.cuh"

#define BS 256

// 1. One thread per output element; 4D index recovered with div/mod.
__global__ void upsample_flat(const float *in, float *out, int N, int C, int H, int W, int OH, int OW) {
    long long total = (long long)N * C * OH * OW;
    long long stride = (long long)blockDim.x * gridDim.x;
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        int ox = i % OW;
        long long t = i / OW;
        int oy = t % OH;
        long long nc = t / OH;  // fused (n, c) plane index
        int iy = (int)((long long)oy * H / OH);
        int ix = (int)((long long)ox * W / OW);
        out[i] = in[(nc * H + iy) * W + ix];
    }
}

// 2. 2D launch: blockIdx.y = output row over all planes (nc * OH + oy),
//    threadIdx.x/blockIdx.x walk along the row. The row index math is done
//    once per block instead of once per element, and loads stay coalesced
//    when the scale is an integer.
__global__ void upsample_rows(const float *in, float *out, int H, int W, int OH, int OW) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= OW) return;
    long long row = blockIdx.y;  // 0 .. N*C*OH - 1 (grid.y limit checked at launch)
    long long nc = row / OH;
    int oy = (int)(row % OH);
    int iy = (int)((long long)oy * H / OH);
    int ix = (int)((long long)ox * W / OW);
    out[row * OW + ox] = in[(nc * H + iy) * W + ix];
}

static void cpu_upsample(const float *in, float *out, int N, int C, int H, int W, int OH, int OW) {
    for (int nc = 0; nc < N * C; nc++)
        for (int oy = 0; oy < OH; oy++)
            for (int ox = 0; ox < OW; ox++) {
                int iy = (int)((long long)oy * H / OH), ix = (int)((long long)ox * W / OW);
                out[((size_t)nc * OH + oy) * OW + ox] = in[((size_t)nc * H + iy) * W + ix];
            }
}

static bool launch_rows(const float *in, float *out, int N, int C, int H, int W, int OH, int OW) {
    long long rows = (long long)N * C * OH;
    if (rows > 65535) return false;  // gridDim.y limit
    dim3 grid(ceil_div(OW, BS), (unsigned)rows);
    upsample_rows<<<grid, BS>>>(in, out, H, W, OH, OW);
    return true;
}

int main() {
    int fails = 0;
    // {N, C, H, W, OH, OW}: integer 2x, non-integer, and downsample-ish cases.
    int cases[][6] = {{2, 3, 17, 31, 34, 62}, {1, 2, 10, 10, 25, 33}, {2, 2, 9, 12, 5, 7}};
    printf("upsample_nearest_2d: correctness (exact)\n");
    for (auto &c : cases) {
        int N = c[0], C = c[1], H = c[2], W = c[3], OH = c[4], OW = c[5];
        size_t ni = (size_t)N * C * H * W, no = (size_t)N * C * OH * OW;
        float *h = (float *)malloc(ni * 4), *r = (float *)malloc(no * 4), *o = (float *)malloc(no * 4);
        fill_random(h, ni, -1, 1, 61);
        cpu_upsample(h, r, N, C, H, W, OH, OW);
        float *din, *dout;
        CUDA_CHECK(cudaMalloc(&din, ni * 4));
        CUDA_CHECK(cudaMalloc(&dout, no * 4));
        CUDA_CHECK(cudaMemcpy(din, h, ni * 4, cudaMemcpyHostToDevice));
        char name[96];

        CUDA_CHECK(cudaMemset(dout, 0xFF, no * 4));
        upsample_flat<<<ceil_div((int)no, BS), BS>>>(din, dout, N, C, H, W, OH, OW);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(o, dout, no * 4, cudaMemcpyDeviceToHost));
        snprintf(name, sizeof(name), "flat %dx%d -> %dx%d", H, W, OH, OW);
        fails += !check_f32(name, o, r, no, 0, 0);

        CUDA_CHECK(cudaMemset(dout, 0xFF, no * 4));
        launch_rows(din, dout, N, C, H, W, OH, OW);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(o, dout, no * 4, cudaMemcpyDeviceToHost));
        snprintf(name, sizeof(name), "rows %dx%d -> %dx%d", H, W, OH, OW);
        fails += !check_f32(name, o, r, no, 0, 0);
        cudaFree(din); cudaFree(dout);
        free(h); free(r); free(o);
    }

    // Timing: 2x upsample of [8, 16, 128, 128].
    int N = 8, C = 16, H = 128, W = 128, OH = 256, OW = 256;
    size_t ni = (size_t)N * C * H * W, no = (size_t)N * C * OH * OW;
    float *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, ni * 4));
    CUDA_CHECK(cudaMalloc(&dout, no * 4));
    CUDA_CHECK(cudaMemset(din, 0, ni * 4));
    print_header("timing 2x upsample [8,16,128,128]", "GB/s");
    double bytes = (double)(ni + no) * 4;
    print_row("flat (div/mod per element)", time_ms([&] {
        upsample_flat<<<4096, BS>>>(din, dout, N, C, H, W, OH, OW); }), bytes);
    print_row("rows (2D grid)", time_ms([&] { launch_rows(din, dout, N, C, H, W, OH, OW); }), bytes);
    cudaFree(din); cudaFree(dout);
    return finish("upsample", fails);
}
