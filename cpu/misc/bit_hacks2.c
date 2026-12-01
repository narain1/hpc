#include "../common.h"

#include <stdint.h>
#include <stdlib.h>

static void to_binary(uint64_t val, char *buf, int bits) {
    for (int i = 0; i < bits; i++) {
        buf[i] = (val & (1ULL << (bits - 1 - i))) ? '1' : '0';
    }
    buf[bits] = '\0';
}

static void print_binary(uint32_t n) {
    char buf[33];
    to_binary(n, buf, 32);
    printf("%s\n", buf);
}

static void print_binary_long(uint64_t n) {
    char buf[65];
    to_binary(n, buf, 64);
    printf("%s\n", buf);
}

int main(void) {
    uint32_t x = 5u;
    uint64_t y = (uint64_t)x << 32;

    char buf[65];
    to_binary(x, buf, 32);
    printf("%s\n", buf);
    print_binary(x);
    print_binary_long(y);

    const int N = 100000;
    uint64_t *vals = (uint64_t *)malloc((size_t)N * sizeof(uint64_t));
    uint64_t rng = 0x9E3779B97F4A7C15ULL;
    vals[0] = 0ULL;
    vals[1] = 1ULL;
    vals[2] = y;
    vals[3] = UINT64_MAX;
    for (int i = 4; i < N; i++) {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        vals[i] = rng;
    }

    int ok = 1;
    double t0 = now_ms();
    for (int i = 0; i < N; i++) {
        to_binary(vals[i], buf, 64);
    }
    double t_tobin = now_ms() - t0;

    double t1 = now_ms();
    for (int i = 0; i < N; i++) {
        to_binary(vals[i], buf, 64);
        uint64_t parsed = (uint64_t)strtoull(buf, NULL, 2);
        if (parsed != vals[i]) ok = 0;
    }
    double t_roundtrip = now_ms() - t1;

    printf("bit_hacks2 (N=%d): to_binary %.3f ms, roundtrip %.3f ms\n",
           N, t_tobin, t_roundtrip);
    free(vals);
    return report("bit_hacks2", ok);
}
