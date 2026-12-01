// Inclusive prefix sum (scan).
//   - Kogge-Stone: log2(B) steps, B*log2(B) adds (work inefficient, few steps).
//   - Brent-Kung : ~2*B adds (work efficient), up-sweep + down-sweep.
//   - Hierarchical scan for any n: scan each block, scan the block totals
//     (recursively), then add each block's offset to its elements.
#include "../common.cuh"

#define BS 256  // threads per block (power of two)

// ---- Kogge-Stone: each block scans BS elements --------------------------
__global__ void scan_kogge_stone(const float *x, float *y, float *sums, int n) {
    __shared__ float buf[BS];
    int tid = threadIdx.x;
    int i = blockIdx.x * BS + tid;
    buf[tid] = (i < n) ? x[i] : 0.f;
    for (int stride = 1; stride < BS; stride *= 2) {
        __syncthreads();                           // previous step's writes done
        float t = (tid >= stride) ? buf[tid - stride] : 0.f;
        __syncthreads();                           // everyone read before anyone writes
        buf[tid] += t;
    }
    if (i < n) y[i] = buf[tid];
    if (sums && tid == BS - 1) sums[blockIdx.x] = buf[tid];  // block total
}

// ---- Brent-Kung: each block scans 2*BS elements (two per thread) ---------
#define BK_SECTION (2 * BS)
__global__ void scan_brent_kung(const float *x, float *y, float *sums, int n) {
    __shared__ float buf[BK_SECTION];
    int tid = threadIdx.x;
    int base = blockIdx.x * BK_SECTION;
    buf[tid] = (base + tid < n) ? x[base + tid] : 0.f;
    buf[tid + BS] = (base + tid + BS < n) ? x[base + tid + BS] : 0.f;

    // Up-sweep (reduction tree): buf[2^k * j - 1] holds partial sums.
    for (int stride = 1; stride <= BS; stride *= 2) {
        __syncthreads();
        int idx = (tid + 1) * 2 * stride - 1;
        if (idx < BK_SECTION) buf[idx] += buf[idx - stride];
    }
    // Down-sweep: distribute partial sums to the remaining positions.
    for (int stride = BS / 2; stride > 0; stride /= 2) {
        __syncthreads();
        int idx = (tid + 1) * 2 * stride - 1;
        if (idx + stride < BK_SECTION) buf[idx + stride] += buf[idx];
    }
    __syncthreads();

    if (base + tid < n) y[base + tid] = buf[tid];
    if (base + tid + BS < n) y[base + tid + BS] = buf[tid + BS];
    if (sums && tid == 0) sums[blockIdx.x] = buf[BK_SECTION - 1];
}

// Block b > 0 adds the scanned total of blocks 0..b-1 to its elements.
__global__ void add_block_offsets(float *y, const float *scanned_sums, int n, int elems_per_block) {
    if (blockIdx.x == 0) return;
    float offset = scanned_sums[blockIdx.x - 1];
    int base = blockIdx.x * elems_per_block;
    for (int k = threadIdx.x; k < elems_per_block; k += blockDim.x)
        if (base + k < n) y[base + k] += offset;
}

enum ScanKind { KOGGE_STONE, BRENT_KUNG };
static int elems_per_block(ScanKind k) { return k == KOGGE_STONE ? BS : BK_SECTION; }

// Floats of scratch needed by scan_hier (2 arrays per level).
static size_t workspace_floats(ScanKind k, int n) {
    size_t total = 0;
    int epb = elems_per_block(k);
    while (n > epb) {
        int nb = ceil_div(n, epb);
        total += 2 * (size_t)nb;
        n = nb;
    }
    return total;
}

static void launch_block_scan(ScanKind k, const float *in, float *out, float *sums, int n, int nb) {
    if (k == KOGGE_STONE) scan_kogge_stone<<<nb, BS>>>(in, out, sums, n);
    else scan_brent_kung<<<nb, BS>>>(in, out, sums, n);
}

// Scan any n. ws is scratch from workspace_floats().
static void scan_hier(ScanKind k, const float *in, float *out, int n, float *ws) {
    int epb = elems_per_block(k);
    int nb = ceil_div(n, epb);
    if (nb == 1) {
        launch_block_scan(k, in, out, NULL, n, 1);
        return;
    }
    float *sums = ws, *scanned = ws + nb;
    launch_block_scan(k, in, out, sums, n, nb);          // 1. scan blocks, save totals
    scan_hier(k, sums, scanned, nb, ws + 2 * (size_t)nb); // 2. scan the totals
    add_block_offsets<<<nb, BS>>>(out, scanned, n, epb);   // 3. add offsets
}

int main(int argc, char **argv) {
    int big_n = argc > 1 ? atoi(argv[1]) : (1 << 22) + 123;
    int fails = 0;
    const char *names[] = {"Kogge-Stone", "Brent-Kung"};
    ScanKind kinds[] = {KOGGE_STONE, BRENT_KUNG};

    int sizes[] = {1, 100, 256, 257, 512, 513, 65536, 100003, big_n};
    int max_n = big_n;
    for (int s : sizes) if (s > max_n) max_n = s;

    float *h = (float *)malloc((size_t)max_n * 4), *out = (float *)malloc((size_t)max_n * 4);
    fill_random(h, max_n, 0.f, 1.f, 11);
    double *ref = (double *)malloc((size_t)max_n * sizeof(double));
    float *d_in, *d_out, *ws;
    CUDA_CHECK(cudaMalloc(&d_in, (size_t)max_n * 4));
    CUDA_CHECK(cudaMalloc(&d_out, (size_t)max_n * 4));
    size_t ws_floats = workspace_floats(KOGGE_STONE, max_n) + 16;
    CUDA_CHECK(cudaMalloc(&ws, ws_floats * 4));
    CUDA_CHECK(cudaMemcpy(d_in, h, (size_t)max_n * 4, cudaMemcpyHostToDevice));

    printf("scan: correctness (vs double CPU prefix sum)\n");
    for (int s : sizes) {
        double acc = 0;
        for (int i = 0; i < s; i++) { acc += h[i]; ref[i] = acc; }
        for (int v = 0; v < 2; v++) {
            CUDA_CHECK(cudaMemset(d_out, 0xFF, (size_t)s * 4));
            scan_hier(kinds[v], d_in, d_out, s, ws);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(out, d_out, (size_t)s * 4, cudaMemcpyDeviceToHost));
            char name[64];
            snprintf(name, sizeof(name), "%s n=%d", names[v], s);
            fails += !check_f32(name, out, ref, s, 1e-3, 1e-5);
        }
    }

    print_header("timing (read + write)", "GB/s");
    for (int v = 0; v < 2; v++) {
        float ms = time_ms([&] { scan_hier(kinds[v], d_in, d_out, big_n, ws); });
        char name[64];
        snprintf(name, sizeof(name), "%s n=%d", names[v], big_n);
        print_row(name, ms, 2.0 * big_n * 4);
    }

    cudaFree(d_in); cudaFree(d_out); cudaFree(ws);
    free(h); free(out); free(ref);
    return finish("scan", fails);
}
