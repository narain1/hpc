// Shared helpers for the CUDA study kernels: error checking, event timing,
// random fill, CPU-vs-GPU comparison and a compact result table.
#pragma once
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CUDA_CHECK(call)                                                      \
    do {                                                                      \
        cudaError_t err_ = (call);                                            \
        if (err_ != cudaSuccess) {                                            \
            fprintf(stderr, "CUDA error %s:%d: %s (%s)\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err_), #call);                         \
            exit(1);                                                          \
        }                                                                     \
    } while (0)

// Check the result of a kernel launch (catches bad launch configs).
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

static __host__ __device__ inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

// ---------------------------------------------------------------- timing
// Runs `launch()` a few times to warm up, then times `iters` runs with
// cudaEvents and returns the average in milliseconds.
template <typename F>
static float time_ms(F launch, int warmup = 2, int iters = 10) {
    for (int i = 0; i < warmup; i++) launch();
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) launch();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    CUDA_CHECK_LAUNCH();
    float ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms / iters;
}

// work = bytes moved (unit "GB/s") or flops (unit "GFLOP/s").
// Both convert the same way: work / (ms * 1e-3) / 1e9.
static inline double rate(double work, float ms) { return work / (ms * 1e-3) / 1e9; }

// ---------------------------------------------------------------- random
// xorshift64*: tiny deterministic host RNG so runs are reproducible.
static inline uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

// Uniform floats in [lo, hi).
static inline void fill_random(float *a, size_t n, float lo, float hi, uint64_t seed = 1) {
    uint64_t s = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (size_t i = 0; i < n; i++) {
        float u = (float)(rng_next(&s) >> 40) * (1.0f / 16777216.0f);  // 24 bits
        a[i] = lo + (hi - lo) * u;
    }
}

// ---------------------------------------------------------------- compare
// True when every element satisfies |got - ref| <= atol + rtol * |ref|.
// Fills max absolute and max relative error. NaN always fails.
template <typename T>
static bool compare_close(const float *got, const T *ref, size_t n, double atol, double rtol,
                          double *max_abs_out = NULL, double *max_rel_out = NULL) {
    double max_abs = 0, max_rel = 0;
    bool ok = true;
    for (size_t i = 0; i < n; i++) {
        double g = got[i], r = (double)ref[i];
        double d = fabs(g - r);
        if (!(d <= atol + rtol * fabs(r))) ok = false;  // also catches NaN
        if (d > max_abs || d != d) max_abs = d;
        double rel = d / (fabs(r) > 1e-12 ? fabs(r) : 1e-12);
        if (rel > max_rel || rel != rel) max_rel = rel;
    }
    if (max_abs_out) *max_abs_out = max_abs;
    if (max_rel_out) *max_rel_out = max_rel;
    return ok;
}

// Compare and print one "[PASS]/[FAIL] name  max_abs  max_rel" line.
template <typename T>
static bool check_f32(const char *name, const float *got, const T *ref, size_t n,
                      double atol, double rtol) {
    double ma, mr;
    bool ok = compare_close(got, ref, n, atol, rtol, &ma, &mr);
    printf("  [%s] %-34s max_abs=%.3e max_rel=%.3e\n", ok ? "PASS" : "FAIL", name, ma, mr);
    return ok;
}

// Exact comparison of integer buffers; returns number of mismatches.
template <typename T>
static size_t count_mismatch(const T *got, const T *ref, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += (got[i] != ref[i]);
    return bad;
}

static inline bool check_exact_msg(const char *name, size_t mismatches) {
    printf("  [%s] %-34s mismatches=%zu\n", mismatches == 0 ? "PASS" : "FAIL", name, mismatches);
    return mismatches == 0;
}

// ---------------------------------------------------------------- table
static inline void print_header(const char *title, const char *unit) {
    printf("\n%s\n  %-34s %10s %12s\n", title, "kernel", "time(ms)", unit);
}

static inline void print_row(const char *name, float ms, double work) {
    printf("  %-34s %10.4f %12.1f\n", name, ms, rate(work, ms));
}

static inline int finish(const char *prog, int fails) {
    printf("\n%s: %s\n", prog, fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
