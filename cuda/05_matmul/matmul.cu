// Matrix multiply C[M,N] = A[M,K] * B[K,N], row-major fp32, in steps:
//   1. naive                  one thread per C element, uncoalesced mapping
//   2. global-memory coalesced consecutive threads -> consecutive columns
//   3. shared-memory tiling   TILE x TILE tiles of A and B reused by a block
//   4. 1D block-tiling        each thread computes TM outputs of one column
//   5. 2D block-tiling        each thread computes a TM x TN patch (registers)
// All kernels accept any M, N, K (loads and stores are bounds checked).
// Usage: matmul [N]   (timing size, default 4096; correctness uses odd sizes)
#include "../common.cuh"

// ---- 1. naive: x = row, y = col. Threads of a warp differ in row, so each
//         thread of the warp reads a different row of A (stride K) and
//         writes C with stride N: nothing coalesces.
__global__ void mm_naive(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N) {
        float sum = 0.f;
        for (int k = 0; k < K; k++) sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// ---- 2. coalesced: block is 1D with 32*32 threads, the fast index (lane)
//         is the column. A[row][k] is the same address for the whole warp
//         (broadcast), B[k][col] and C[row][col] are contiguous.
#define CB 32
__global__ void mm_coalesced(const float *A, const float *B, float *C, int M, int N, int K) {
    int row = blockIdx.y * CB + threadIdx.x / CB;
    int col = blockIdx.x * CB + threadIdx.x % CB;
    if (row < M && col < N) {
        float sum = 0.f;
        for (int k = 0; k < K; k++) sum += A[row * K + k] * B[k * N + col];
        C[row * N + col] = sum;
    }
}

// ---- 3. shared-memory tiling: a block loads a TILE x TILE tile of A and of B
//         into shared memory once and every thread reuses it TILE times,
//         cutting global reads by a factor of TILE.
#define TILE 32
__global__ void mm_shared(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;

    float sum = 0.f;
    for (int t = 0; t < ceil_div(K, TILE); t++) {
        int ak = t * TILE + tx;  // column of A loaded by this thread
        int bk = t * TILE + ty;  // row of B loaded by this thread
        As[ty][tx] = (row < M && ak < K) ? A[row * K + ak] : 0.f;
        Bs[ty][tx] = (bk < K && col < N) ? B[bk * N + col] : 0.f;
        __syncthreads();
        for (int k = 0; k < TILE; k++) sum += As[ty][k] * Bs[k][tx];
        __syncthreads();  // done with this tile before it is overwritten
    }
    if (row < M && col < N) C[row * N + col] = sum;
}

// ---- 4. 1D block-tiling: a block computes a BM x BN tile of C with
//         BM*BN/TM threads. Each thread owns TM vertically adjacent outputs,
//         so one Bs value read into a register is reused TM times.
#define BM 64
#define BN 64
#define BK 8
#define TM 8
__global__ void mm_blocktile_1d(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM][BK];
    __shared__ float Bs[BK][BN];
    const int tid = threadIdx.x;                 // 0 .. BM*BN/TM-1 (= 512)
    const int thread_col = tid % BN;
    const int thread_row = tid / BN;             // 0 .. BM/TM-1
    const int c_row = blockIdx.y * BM;
    const int c_col = blockIdx.x * BN;

    // 512 threads == BM*BK == BK*BN elements: one load per thread per tile.
    const int a_row = tid / BK, a_col = tid % BK;
    const int b_row = tid / BN, b_col = tid % BN;

    float acc[TM] = {0.f};
    for (int bk = 0; bk < K; bk += BK) {
        As[a_row][a_col] = (c_row + a_row < M && bk + a_col < K) ? A[(c_row + a_row) * K + bk + a_col] : 0.f;
        Bs[b_row][b_col] = (bk + b_row < K && c_col + b_col < N) ? B[(bk + b_row) * N + c_col + b_col] : 0.f;
        __syncthreads();

        for (int dot = 0; dot < BK; dot++) {
            float b_val = Bs[dot][thread_col];   // cached in a register
            for (int r = 0; r < TM; r++) acc[r] += As[thread_row * TM + r][dot] * b_val;
        }
        __syncthreads();
    }
    for (int r = 0; r < TM; r++) {
        int row = c_row + thread_row * TM + r, col = c_col + thread_col;
        if (row < M && col < N) C[row * N + col] = acc[r];
    }
}

// ---- 5. 2D block-tiling: 128x128 output tile per block, 256 threads, each
//         thread computes an 8x8 patch. Per k-step a thread loads 8 values of
//         A and 8 of B into registers and does 64 FMAs (outer product).
#define BM2 128
#define BN2 128
#define BK2 8
#define TM2 8
#define TN2 8
#define NT2 ((BM2 / TM2) * (BN2 / TN2))  // 256 threads
__global__ void mm_blocktile_2d(const float *A, const float *B, float *C, int M, int N, int K) {
    __shared__ float As[BM2][BK2];
    __shared__ float Bs[BK2][BN2];
    const int tid = threadIdx.x;
    const int thread_col = tid % (BN2 / TN2);
    const int thread_row = tid / (BN2 / TN2);
    const int c_row = blockIdx.y * BM2;
    const int c_col = blockIdx.x * BN2;

    // Tile loads: NT2 threads cover BM2*BK2 = 1024 elements in 4 passes.
    const int a_row = tid / BK2, a_col = tid % BK2, a_stride = NT2 / BK2;
    const int b_row = tid / BN2, b_col = tid % BN2, b_stride = NT2 / BN2;

    float acc[TM2][TN2] = {{0.f}};
    float reg_m[TM2], reg_n[TN2];

    for (int bk = 0; bk < K; bk += BK2) {
        for (int off = 0; off < BM2; off += a_stride) {
            int r = c_row + a_row + off, c = bk + a_col;
            As[a_row + off][a_col] = (r < M && c < K) ? A[r * K + c] : 0.f;
        }
        for (int off = 0; off < BK2; off += b_stride) {
            int r = bk + b_row + off, c = c_col + b_col;
            Bs[b_row + off][b_col] = (r < K && c < N) ? B[r * N + c] : 0.f;
        }
        __syncthreads();

        for (int dot = 0; dot < BK2; dot++) {
            for (int i = 0; i < TM2; i++) reg_m[i] = As[thread_row * TM2 + i][dot];
            for (int j = 0; j < TN2; j++) reg_n[j] = Bs[dot][thread_col * TN2 + j];
            for (int i = 0; i < TM2; i++)
                for (int j = 0; j < TN2; j++) acc[i][j] += reg_m[i] * reg_n[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < TM2; i++)
        for (int j = 0; j < TN2; j++) {
            int row = c_row + thread_row * TM2 + i, col = c_col + thread_col * TN2 + j;
            if (row < M && col < N) C[row * N + col] = acc[i][j];
        }
}

// ---- launch helpers --------------------------------------------------------
enum { V_NAIVE, V_COALESCED, V_SHARED, V_BT1D, V_BT2D, NUM_V };
static const char *vname[NUM_V] = {"naive", "global coalesced", "shared-memory tiled",
                                   "1D block-tiling (TM=8)", "2D block-tiling (8x8)"};

static void launch(int v, const float *A, const float *B, float *C, int M, int N, int K) {
    switch (v) {
    case V_NAIVE: {
        dim3 block(16, 16), grid(ceil_div(M, 16), ceil_div(N, 16));
        mm_naive<<<grid, block>>>(A, B, C, M, N, K);
        break;
    }
    case V_COALESCED: {
        dim3 grid(ceil_div(N, CB), ceil_div(M, CB));
        mm_coalesced<<<grid, CB * CB>>>(A, B, C, M, N, K);
        break;
    }
    case V_SHARED: {
        dim3 block(TILE, TILE), grid(ceil_div(N, TILE), ceil_div(M, TILE));
        mm_shared<<<grid, block>>>(A, B, C, M, N, K);
        break;
    }
    case V_BT1D: {
        dim3 grid(ceil_div(N, BN), ceil_div(M, BM));
        mm_blocktile_1d<<<grid, BM * BN / TM>>>(A, B, C, M, N, K);
        break;
    }
    case V_BT2D: {
        dim3 grid(ceil_div(N, BN2), ceil_div(M, BM2));
        mm_blocktile_2d<<<grid, NT2>>>(A, B, C, M, N, K);
        break;
    }
    }
}

static void cpu_matmul(const float *A, const float *B, double *C, int M, int N, int K) {
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)A[i * K + k] * B[k * N + j];
            C[i * N + j] = s;
        }
}

int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 4096;
    int fails = 0;

    // ---- correctness on awkward (non-multiple-of-tile, non-square) shapes ----
    printf("matmul: correctness vs CPU reference\n");
    int shapes[][3] = {{64, 64, 64}, {130, 150, 170}, {257, 193, 131}};
    for (auto &sh : shapes) {
        int M = sh[0], Nn = sh[1], K = sh[2];
        float *A = (float *)malloc((size_t)M * K * 4), *B = (float *)malloc((size_t)K * Nn * 4);
        float *C = (float *)malloc((size_t)M * Nn * 4);
        double *R = (double *)malloc((size_t)M * Nn * sizeof(double));
        fill_random(A, (size_t)M * K, -1, 1, 21);
        fill_random(B, (size_t)K * Nn, -1, 1, 22);
        cpu_matmul(A, B, R, M, Nn, K);
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, (size_t)M * K * 4));
        CUDA_CHECK(cudaMalloc(&dB, (size_t)K * Nn * 4));
        CUDA_CHECK(cudaMalloc(&dC, (size_t)M * Nn * 4));
        CUDA_CHECK(cudaMemcpy(dA, A, (size_t)M * K * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, (size_t)K * Nn * 4, cudaMemcpyHostToDevice));
        for (int v = 0; v < NUM_V; v++) {
            CUDA_CHECK(cudaMemset(dC, 0xFF, (size_t)M * Nn * 4));
            launch(v, dA, dB, dC, M, Nn, K);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(C, dC, (size_t)M * Nn * 4, cudaMemcpyDeviceToHost));
            char name[96];
            snprintf(name, sizeof(name), "%s %dx%dx%d", vname[v], M, Nn, K);
            fails += !check_f32(name, C, R, (size_t)M * Nn, 1e-4, 1e-4);
        }
        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        free(A); free(B); free(C); free(R);
    }

    // ---- timing at N x N x N; results checked against the naive GPU kernel ----
    size_t elems = (size_t)N * N, bytes = elems * 4;
    printf("\nN=%d: each optimized kernel is compared with the naive GPU result\n", N);
    float *A = (float *)malloc(bytes), *B = (float *)malloc(bytes);
    float *C = (float *)malloc(bytes), *Cref = (float *)malloc(bytes);
    fill_random(A, elems, -1, 1, 31);
    fill_random(B, elems, -1, 1, 32);
    float *dA, *dB, *dC;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));
    CUDA_CHECK(cudaMemcpy(dA, A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, B, bytes, cudaMemcpyHostToDevice));

    launch(V_NAIVE, dA, dB, dC, N, N, N);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(Cref, dC, bytes, cudaMemcpyDeviceToHost));

    double flops = 2.0 * N * N * N;
    float ms[NUM_V];
    for (int v = 0; v < NUM_V; v++) {
        CUDA_CHECK(cudaMemset(dC, 0xFF, bytes));
        launch(v, dA, dB, dC, N, N, N);
        CUDA_CHECK_LAUNCH();
        CUDA_CHECK(cudaMemcpy(C, dC, bytes, cudaMemcpyDeviceToHost));
        if (v != V_NAIVE) fails += !check_f32(vname[v], C, Cref, elems, 1e-2, 1e-3);
        // Fewer iterations for the slow kernels.
        ms[v] = time_ms([&] { launch(v, dA, dB, dC, N, N, N); }, 1, v < V_SHARED ? 2 : 5);
    }
    print_header("timing", "GFLOP/s");
    for (int v = 0; v < NUM_V; v++) print_row(vname[v], ms[v], flops);

    cudaFree(dA); cudaFree(dB); cudaFree(dC);
    free(A); free(B); free(C); free(Cref);
    return finish("matmul", fails);
}
