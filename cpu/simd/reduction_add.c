#include "../common.h"
#include <immintrin.h>
#include <stdlib.h>

static double scalar_add(const float *arr, int size) {
    double sum = 0.0;
    for (int i = 0; i < size; i++) {
        sum += arr[i];
    }
    return sum;
}

static float avx_add(const float *arr, int size) {
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 32 <= size; i += 32) {
        sum0 = _mm256_add_ps(sum0, _mm256_loadu_ps(&arr[i]));
        sum1 = _mm256_add_ps(sum1, _mm256_loadu_ps(&arr[i + 8]));
        sum2 = _mm256_add_ps(sum2, _mm256_loadu_ps(&arr[i + 16]));
        sum3 = _mm256_add_ps(sum3, _mm256_loadu_ps(&arr[i + 24]));
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1),
                               _mm256_add_ps(sum2, sum3));
    for (; i + 8 <= size; i += 8) {
        sum = _mm256_add_ps(sum, _mm256_loadu_ps(&arr[i]));
    }
    float result[8];
    _mm256_storeu_ps(result, sum);
    float total = 0.0f;
    for (int j = 0; j < 8; j++) {
        total += result[j];
    }
    for (; i < size; i++) {
        total += arr[i];
    }
    return total;
}

int main(void) {
    const int size = (1 << 20) + 5;
    const int reps = 20;
    float *arr = (float *)malloc(sizeof(float) * (size_t)size);
    if (!arr) return 1;

    srand(42);
    for (int i = 0; i < size; i++) {
        arr[i] = (float)rand() / (float)RAND_MAX;
    }

    double ref = 0.0;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        ref = scalar_add(arr, size);
    }
    double t_scalar = (now_ms() - t0) / reps;

    float got = 0.0f;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        got = avx_add(arr, size);
    }
    double t_avx = (now_ms() - t0) / reps;

    double rel_err = fabs((double)got - ref) / fabs(ref);
    printf("reduction_add: scalar=%.3f ms avx=%.3f ms rel_err=%.2e\n",
           t_scalar, t_avx, rel_err);

    free(arr);
    return report("reduction_add", rel_err < 1e-4);
}
