#include "../common.h"
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

static void avx_cum_sum(float *arr, int size) {
    __m256 carry = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 x = _mm256_loadu_ps(arr + i);
        // In-lane inclusive prefix sum within each 128-bit half.
        x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 4)));
        x = _mm256_add_ps(x, _mm256_castsi256_ps(_mm256_slli_si256(_mm256_castps_si256(x), 8)));
        // Propagate lane 3 (sum of low 4 elements) to the high 4 lanes.
        __m256 lo = _mm256_permute2f128_ps(x, x, 0x08);
        lo = _mm256_shuffle_ps(lo, lo, _MM_SHUFFLE(3, 3, 3, 3));
        x = _mm256_add_ps(x, lo);
        // Add running total from previous blocks.
        x = _mm256_add_ps(x, carry);
        _mm256_storeu_ps(arr + i, x);
        // Broadcast lane 7 as the new carry.
        __m128 hi = _mm256_extractf128_ps(x, 1);
        __m128 last = _mm_shuffle_ps(hi, hi, _MM_SHUFFLE(3, 3, 3, 3));
        carry = _mm256_broadcastss_ps(last);
    }
    float running = _mm_cvtss_f32(_mm256_castps256_ps128(carry));
    for (; i < size; i++) {
        running += arr[i];
        arr[i] = running;
    }
}

static void cum_sum(float *arr, int size) {
    for (int i = 1; i < size; i++) {
        arr[i] += arr[i - 1];
    }
}

int main(void) {
    const int size = (1 << 16) + 3;
    const int reps = 50;
    float *src = (float *)malloc(sizeof(float) * (size_t)size);
    float *a = (float *)malloc(sizeof(float) * (size_t)size);
    float *b = (float *)malloc(sizeof(float) * (size_t)size);
    if (!src || !a || !b) return 1;

    srand(42);
    for (int i = 0; i < size; i++) {
        src[i] = (float)rand() / (float)RAND_MAX;
    }

    double t_scalar = 0.0;
    for (int r = 0; r < reps; r++) {
        memcpy(a, src, sizeof(float) * (size_t)size);
        double t0 = now_ms();
        cum_sum(a, size);
        t_scalar += now_ms() - t0;
    }
    t_scalar /= reps;

    double t_avx = 0.0;
    for (int r = 0; r < reps; r++) {
        memcpy(b, src, sizeof(float) * (size_t)size);
        double t0 = now_ms();
        avx_cum_sum(b, size);
        t_avx += now_ms() - t0;
    }
    t_avx /= reps;

    double ref = 0.0;
    double max_rel = 0.0;
    for (int i = 0; i < size; i++) {
        ref += src[i];
        if (ref > 0.0) {
            double rel_a = fabs((double)a[i] - ref) / ref;
            double rel_b = fabs((double)b[i] - ref) / ref;
            if (rel_a > max_rel) max_rel = rel_a;
            if (rel_b > max_rel) max_rel = rel_b;
        }
    }

    printf("cum_sum: scalar=%.3f ms avx=%.3f ms max_rel=%.2e\n",
           t_scalar, t_avx, max_rel);

    free(src);
    free(a);
    free(b);
    return report("cum_sum", max_rel < 1e-3);
}
