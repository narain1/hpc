// Dropout with a counter-based RNG (no cuRAND, no per-thread state).
// The random number for element i depends only on (seed, i), so it is
// reproducible, order independent, and can be recomputed on the host.
//   out[i] = (u(seed, i) >= p) ? in[i] / (1 - p) : 0
#include "../common.cuh"

#define BS 256

// splitmix64 finalizer applied to seed + i * golden-ratio increment.
__host__ __device__ static inline unsigned long long hash64(unsigned long long seed, unsigned long long i) {
    unsigned long long z = seed + (i + 1) * 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Uniform float in [0, 1) from the top 24 bits.
__host__ __device__ static inline float uniform01(unsigned long long seed, unsigned long long i) {
    return (float)(hash64(seed, i) >> 40) * (1.0f / 16777216.0f);
}

// 1. One element per thread.
__global__ void dropout_scalar(const float *in, float *out, int n, float p, float scale,
                               unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (uniform01(seed, i) >= p) ? in[i] * scale : 0.f;
}

// 2. float4: four elements per thread, 128-bit loads/stores. Element i still
//    uses counter i, so the result is identical to the scalar kernel.
__global__ void dropout_float4(const float *in, float *out, int n, float p, float scale,
                               unsigned long long seed) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = n / 4;
    if (t < n4) {
        float4 v = reinterpret_cast<const float4 *>(in)[t];
        int base = t * 4;
        v.x = (uniform01(seed, base + 0) >= p) ? v.x * scale : 0.f;
        v.y = (uniform01(seed, base + 1) >= p) ? v.y * scale : 0.f;
        v.z = (uniform01(seed, base + 2) >= p) ? v.z * scale : 0.f;
        v.w = (uniform01(seed, base + 3) >= p) ? v.w * scale : 0.f;
        reinterpret_cast<float4 *>(out)[t] = v;
    }
    int tail = n - n4 * 4;
    if (t < tail) {
        int i = n4 * 4 + t;
        out[i] = (uniform01(seed, i) >= p) ? in[i] * scale : 0.f;
    }
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : (1 << 24) + 3;
    int fails = 0;
    unsigned long long seed = 1234;
    size_t bytes = (size_t)n * 4;

    // Inputs in [1, 2): never zero, so a zero output always means "dropped".
    float *h = (float *)malloc(bytes), *o = (float *)malloc(bytes), *ref = (float *)malloc(bytes);
    fill_random(h, n, 1.f, 2.f, 71);
    float *din, *dout;
    CUDA_CHECK(cudaMalloc(&din, bytes));
    CUDA_CHECK(cudaMalloc(&dout, bytes));
    CUDA_CHECK(cudaMemcpy(din, h, bytes, cudaMemcpyHostToDevice));

    float probs[] = {0.1f, 0.5f, 0.9f};
    printf("dropout: n=%d\n", n);
    for (float p : probs) {
        float scale = 1.0f / (1.0f - p);
        for (int i = 0; i < n; i++) ref[i] = (uniform01(seed, i) >= p) ? h[i] * scale : 0.f;

        for (int v = 0; v < 2; v++) {
            CUDA_CHECK(cudaMemset(dout, 0xFF, bytes));
            if (v == 0) dropout_scalar<<<ceil_div(n, BS), BS>>>(din, dout, n, p, scale, seed);
            else dropout_float4<<<ceil_div(ceil_div(n, 4), BS), BS>>>(din, dout, n, p, scale, seed);
            CUDA_CHECK_LAUNCH();
            CUDA_CHECK(cudaMemcpy(o, dout, bytes, cudaMemcpyDeviceToHost));

            // (a) bit-exact against the host replica of the hash
            char name[80];
            snprintf(name, sizeof(name), "%s p=%.1f matches host RNG", v == 0 ? "scalar" : "float4", p);
            fails += !check_f32(name, o, ref, n, 0, 0);

            // (b) kept values are exactly in*scale, dropped are 0; keep rate ~ 1-p
            size_t kept = 0, bad_scale = 0;
            for (int i = 0; i < n; i++) {
                if (o[i] != 0.f) {
                    kept++;
                    if (o[i] != h[i] * scale) bad_scale++;
                }
            }
            double expect = (1.0 - p) * n;
            double sigma = sqrt((double)n * p * (1.0 - p));
            bool rate_ok = fabs((double)kept - expect) < 5 * sigma;  // 5-sigma binomial bound
            printf("  [%s] %-34s keep rate %.4f (target %.4f), bad scale: %zu\n",
                   (rate_ok && bad_scale == 0) ? "PASS" : "FAIL", "keep rate / scaling",
                   (double)kept / n, 1.0 - p, bad_scale);
            fails += !(rate_ok && bad_scale == 0);
        }
    }

    // Edge cases: p = 0 keeps everything unchanged, p = 1 drops everything.
    dropout_scalar<<<ceil_div(n, BS), BS>>>(din, dout, n, 0.f, 1.f, seed);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(o, dout, bytes, cudaMemcpyDeviceToHost));
    fails += !check_f32("p=0 is identity", o, h, n, 0, 0);
    dropout_scalar<<<ceil_div(n, BS), BS>>>(din, dout, n, 1.f, 0.f, seed);  // scale unused: all dropped
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(o, dout, bytes, cudaMemcpyDeviceToHost));
    size_t nz = 0;
    for (int i = 0; i < n; i++) nz += (o[i] != 0.f);
    fails += !check_exact_msg("p=1 drops everything", nz);

    float p = 0.1f, scale = 1.0f / (1.0f - p);
    print_header("timing p=0.1", "GB/s");
    print_row("scalar", time_ms([&] { dropout_scalar<<<ceil_div(n, BS), BS>>>(din, dout, n, p, scale, seed); }), 2.0 * bytes);
    print_row("float4", time_ms([&] { dropout_float4<<<ceil_div(ceil_div(n, 4), BS), BS>>>(din, dout, n, p, scale, seed); }), 2.0 * bytes);

    cudaFree(din); cudaFree(dout);
    free(h); free(o); free(ref);
    return finish("dropout", fails);
}
