#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "../common.h"

void softmax(const float *input, float *output, int n) {
    // Find the maximum value in the input
    float max_val = input[0];
    for (int i = 1; i < n; i++) {
        if (input[i] > max_val) {
            max_val = input[i];
        }
    }

    // Compute the exponentials of the input values
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        output[i] = expf(input[i] - max_val);
        sum += output[i];
    }

    // Normalize the output
    for (int i = 0; i < n; i++) {
        output[i] /= sum;
    }
}

void softmax_online(const float *input, float *output, int n) {
    float max_val = -INFINITY;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        float x = input[i];
        if (x > max_val) {
            sum = sum * expf(max_val - x) + 1.0f;
            max_val = x;
        } else {
            sum += expf(x - max_val);
        }
    }
    for (int i = 0; i < n; i++) {
        output[i] = expf(input[i] - max_val) / sum;
    }
}

static int check_case(const float *input, int n) {
    float *out_ref = (float *)malloc((size_t)n * sizeof(float));
    float *out_onl = (float *)malloc((size_t)n * sizeof(float));

    softmax(input, out_ref, n);
    softmax_online(input, out_onl, n);

    float diff = max_abs_diff(out_onl, out_ref, n);
    float sum_ref = 0.0f, sum_onl = 0.0f;
    for (int i = 0; i < n; i++) {
        sum_ref += out_ref[i];
        sum_onl += out_onl[i];
    }

    int ok = (diff < 1e-6f) &&
             (fabsf(sum_ref - 1.0f) < 1e-5f) &&
             (fabsf(sum_onl - 1.0f) < 1e-5f);

    free(out_ref);
    free(out_onl);
    return ok;
}

int main(void) {
    int n = 1000;
    float *in_rand = (float *)malloc((size_t)n * sizeof(float));
    float *in_large = (float *)malloc((size_t)n * sizeof(float));
    float in_one[1] = {42.0f};

    srand(42);
    for (int i = 0; i < n; i++) {
        float r = 2.0f * ((float)rand() / (float)RAND_MAX) - 1.0f;
        in_rand[i] = r;
        in_large[i] = r * 100.0f;
    }

    int ok = 1;
    ok &= check_case(in_rand, n);
    ok &= check_case(in_one, 1);
    ok &= check_case(in_large, n);

    // Benchmark softmax vs softmax_online
    int iters = 2000;
    float *out_ref = (float *)malloc((size_t)n * sizeof(float));
    float *out_onl = (float *)malloc((size_t)n * sizeof(float));

    double t0 = now_ms();
    for (int it = 0; it < iters; it++) {
        softmax(in_rand, out_ref, n);
    }
    double t_ref = now_ms() - t0;

    double t1 = now_ms();
    for (int it = 0; it < iters; it++) {
        softmax_online(in_rand, out_onl, n);
    }
    double t_onl = now_ms() - t1;

    printf("softmax (%dx%d): ref=%.2f ms, online=%.2f ms\n",
           iters, n, t_ref, t_onl);

    free(in_rand);
    free(in_large);
    free(out_ref);
    free(out_onl);
    return report("softmax", ok);
}
