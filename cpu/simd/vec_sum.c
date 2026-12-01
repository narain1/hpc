#include "../common.h"
#include <stdlib.h>

static float naive_sum(const float *a, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += a[i];
    }
    return sum;
}

static float kahan_sum(const float *a, int n) {
    float sum = 0.0f;
    float c = 0.0f;
    for (int i = 0; i < n; i++) {
        float y = a[i] - c;
        float t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    return sum;
}

int main(void) {
    const int n = 1 << 20;
    const int reps = 10;
    float *a = (float *)malloc(sizeof(float) * (size_t)n);
    if (!a) return 1;

    srand(42);
    double ref = 0.0;
    for (int i = 0; i < n; i++) {
        a[i] = (float)rand() / (float)RAND_MAX;
        ref += a[i];
    }

    float s_naive = 0.0f;
    double t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        s_naive = naive_sum(a, n);
    }
    double t_naive = (now_ms() - t0) / reps;

    float s_kahan = 0.0f;
    t0 = now_ms();
    for (int r = 0; r < reps; r++) {
        s_kahan = kahan_sum(a, n);
    }
    double t_kahan = (now_ms() - t0) / reps;

    double err_naive = fabs((double)s_naive - ref) / fabs(ref);
    double err_kahan = fabs((double)s_kahan - ref) / fabs(ref);

    printf("vec_sum: naive=%.3f ms (err=%.2e) kahan=%.3f ms (err=%.2e) mean=%.6f\n",
           t_naive, err_naive, t_kahan, err_kahan, s_kahan / n);

    free(a);
    return report("vec_sum", err_kahan < 1e-6);
}
