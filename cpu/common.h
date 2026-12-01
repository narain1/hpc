// Small helpers shared by the cpu/ study programs: timing and result checks.
#ifndef CPU_COMMON_H
#define CPU_COMMON_H

#include <math.h>
#include <stdio.h>
#include <time.h>

// Wall-clock time in milliseconds.
static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

// Max absolute difference between two float arrays.
static inline float max_abs_diff(const float *a, const float *b, long n) {
    float m = 0.0f;
    for (long i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > m || d != d) m = d;  // d != d catches NaN
    }
    return m;
}

// Print the standard result line and return the process exit code.
static inline int report(const char *name, int ok) {
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    return ok ? 0 : 1;
}

#endif
