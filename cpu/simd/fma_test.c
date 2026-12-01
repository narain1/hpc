// Compile with -ffp-contract=off to prevent the compiler from fusing a*b+c.
#include "../common.h"
#include <immintrin.h>
#include <stdlib.h>

static void scalar_fma(const float *a, const float *b, const float *c, float *out, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = fmaf(a[i], b[i], c[i]);
    }
}

static void avx_fma(const float *a, const float *b, const float *c, float *out, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 va = _mm256_loadu_ps(a + i);
        __m256 vb = _mm256_loadu_ps(b + i);
        __m256 vc = _mm256_loadu_ps(c + i);
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(va, vb, vc));
    }
    for (; i < n; i++) {
        out[i] = fmaf(a[i], b[i], c[i]);
    }
}

int main(void) {
    // Single-rounding demo: (1 + 2^-13) * (1 - 2^-13) - 1 = -2^-26.
    float da = 1.0f + ldexpf(1.0f, -13);
    float db = 1.0f - ldexpf(1.0f, -13);
    float dc = -1.0f;
    volatile float prod = da * db;  // rounds 1 - 2^-26 to 1.0f
    float unfused = prod + dc;
    float fused = fmaf(da, db, dc);
    int single_round_ok = (unfused == 0.0f) && (fused == -ldexpf(1.0f, -26));

    const int n = (1 << 16) + 5;
    const int reps = 50;
    float *a = (float *)malloc(sizeof(float) * (size_t)n);
    float *b = (float *)malloc(sizeof(float) * (size_t)n);
    float *c = (float *)malloc(sizeof(float) * (size_t)n);
    float *out_s = (float *)malloc(sizeof(float) * (size_t)n);
    float *out_v = (float *)malloc(sizeof(float) * (size_t)n);
    if (!a || !b || !c || !out_s || !out_v) return 1;

    srand(42);
    for (int i = 0; i < n; i++) {
        a[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
        b[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
        c[i] = (float)rand() / (float)RAND_MAX * 2.0f - 1.0f;
    }

    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        scalar_fma(a, b, c, out_s, n);
    }
    double t_scalar = (now_ms() - t0) / reps;

    t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        avx_fma(a, b, c, out_v, n);
    }
    double t_avx = (now_ms() - t0) / reps;

    int match_ok = 1;
    for (int i = 0; i < n; i++) {
        float exact = (float)((double)a[i] * (double)b[i] + (double)c[i]);
        if (out_s[i] != exact || out_v[i] != out_s[i]) {
            match_ok = 0;
            break;
        }
    }

    printf("fma_test: scalar=%.3f ms avx=%.3f ms unfused=%.1e fused=%.1e\n",
           t_scalar, t_avx, unfused, fused);

    free(a);
    free(b);
    free(c);
    free(out_s);
    free(out_v);
    return report("fma_test", single_round_ok && match_ok);
}
