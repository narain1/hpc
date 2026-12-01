#include "../common.h"

#include <stdint.h>
#include <stdlib.h>

static uint32_t rotl32(uint32_t x, unsigned r) {
    r &= 31u;
    return r ? ((x << r) | (x >> (32u - r))) : x;
}

static uint32_t rotl32_naive(uint32_t x, unsigned r) {
    r &= 31u;
    for (unsigned i = 0; i < r; i++) {
        uint32_t msb = x >> 31;
        x = (x << 1) | msb;
    }
    return x;
}

int main(void) {
    int ok = 1;

    // Shifting left by 2 ten times equals multiplying by 4 each time mod 2^32.
    uint32_t a = 1u;
    uint32_t m = 1u;
    uint8_t b = 2u;
    for (int i = 0; i < 10; i++) {
        a = a << b;
        m = m * 4u;
        if (a != m) ok = 0;
    }

    const int N = 200000;
    uint32_t *vals = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t rng = 42u;
    for (int i = 0; i < N; i++) {
        rng = rng * 1664525u + 1013904223u;
        vals[i] = rng;
    }

    uint64_t sum_naive = 0, sum_fast = 0;
    double t0 = now_ms();
    for (int i = 0; i < N; i++) {
        sum_naive += rotl32_naive(vals[i], (unsigned)(i & 31));
    }
    double t_naive = now_ms() - t0;

    double t1 = now_ms();
    for (int i = 0; i < N; i++) {
        sum_fast += rotl32(vals[i], (unsigned)(i & 31));
    }
    double t_fast = now_ms() - t1;

    if (sum_naive != sum_fast) ok = 0;
    for (int i = 0; i < N; i++) {
        unsigned r = (unsigned)(i & 31);
        if (rotl32(vals[i], r) != rotl32_naive(vals[i], r)) ok = 0;
    }

    printf("bit_hacks3 (N=%d): naive %.3f ms, rotl32 %.3f ms\n", N, t_naive, t_fast);
    free(vals);
    return report("bit_hacks3", ok);
}
