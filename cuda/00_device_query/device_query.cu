// Device properties plus a thread/block index demo.
// (merges the old dev-properties.cu and thread_idx.cu)
#include <stdio.h>
#include "../common.cuh"

// Each thread prints where it is in the grid. Output order is not defined.
__global__ void print_thread_idx() {
    int ix = threadIdx.x + blockIdx.x * blockDim.x;
    int iy = threadIdx.y + blockIdx.y * blockDim.y;
    int idx = iy * gridDim.x * blockDim.x + ix;  // row-major global index
    printf("thread(%d,%d) block(%d,%d) coord(%d,%d) global=%d\n",
           threadIdx.x, threadIdx.y, blockIdx.x, blockIdx.y, ix, iy, idx);
}

int main() {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess || count == 0) {
        fprintf(stderr, "no CUDA device available: %s\n", cudaGetErrorString(err));
        return 1;
    }

    for (int d = 0; d < count; d++) {
        cudaDeviceProp p;
        CUDA_CHECK(cudaGetDeviceProperties(&p, d));
        printf("Device %d: %s\n", d, p.name);
        printf("  compute capability      : %d.%d\n", p.major, p.minor);
        printf("  tensor cores            : %s\n", p.major >= 7 ? "yes" : "no");
        printf("  multiprocessors         : %d\n", p.multiProcessorCount);
        printf("  warp size               : %d\n", p.warpSize);
        printf("  max threads / SM        : %d\n", p.maxThreadsPerMultiProcessor);
        printf("  max threads / block     : %d\n", p.maxThreadsPerBlock);
        printf("  shared mem / block      : %zu KB\n", p.sharedMemPerBlock / 1024);
        printf("  global memory           : %.1f GB\n", p.totalGlobalMem / 1e9);
    }

    // 8x8 "image" covered by 4x2 blocks of threads -> 2x4 grid.
    int nx = 8, ny = 8;
    dim3 block(4, 2);
    dim3 grid(ceil_div(nx, block.x), ceil_div(ny, block.y));
    print_thread_idx<<<grid, block>>>();
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    return 0;
}
