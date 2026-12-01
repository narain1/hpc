#include "../common.h"
#include <float.h>
#include <immintrin.h>
#include <stdlib.h>

static float avx_max(const float *arr, size_t size) {
    __m256 max_val = _mm256_set1_ps(-FLT_MAX);
    size_t i = 0;
    for (; i + 8 <= size; i += 8) {
        __m256 data = _mm256_loadu_ps(&arr[i]);
        max_val = _mm256_max_ps(max_val, data);
    }

    float result[8];
    _mm256_storeu_ps(result, max_val);
    float final_max = -FLT_MAX;
    for (int j = 0; j < 8; j++) {
        if (result[j] > final_max) {
            final_max = result[j];
        }
    }
    for (; i < size; i++) {
        if (arr[i] > final_max) {
            final_max = arr[i];
        }
    }
    return final_max;
}

static float scalar_max(const float *arr, size_t size) {
    float m = -FLT_MAX;
    for (size_t i = 0; i < size; i++) {
        if (arr[i] > m) {
            m = arr[i];
        }
    }
    return m;
}

int main(void) {
    const size_t size = (1 << 20) + 5;
    const int reps = 20;
    float *data = (float *)malloc(sizeof(float) * size);
    if (!data) return 1;

    srand(42);
    for (size_t i = 0; i < size; i++) {
        data[i] = (float)rand() / (float)RAND_MAX * 200.0f - 100.0f;
    }

    float ref = 0.0f;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        ref = scalar_max(data, size);
    }
    double t_scalar = (now_ms() - t0) / reps;

    float got = 0.0f;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        got = avx_max(data, size);
    }
    double t_avx = (now_ms() - t0) / reps;

    // Also test a small all-negative array (size < 8).
    const float small[3] = {-5.0f, -1.5f, -10.0f};
    float ref_small = scalar_max(small, 3);
    float got_small = avx_max(small, 3);

    printf("reduction_max: scalar=%.3f ms avx=%.3f ms max=%.4f\n",
           t_scalar, t_avx, got);

    int ok = (got == ref) && (got_small == ref_small);
    free(data);
    return report("reduction_max", ok);
}
