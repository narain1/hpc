#include "../common.h"

#include <stdint.h>
#include <stdlib.h>

static void print_binary(uint32_t n) {
    for (int i = 31; i >= 0; i--) {
        putchar((n & (1u << i)) ? '1' : '0');
    }
    putchar('\n');
}

static int popcount_naive(uint32_t x) {
    int c = 0;
    for (int i = 0; i < 32; i++) c += (int)((x >> i) & 1u);
    return c;
}

static int popcount_kernighan(uint32_t x) {
    int c = 0;
    while (x) {
        x &= x - 1u;
        c++;
    }
    return c;
}

static int is_power_of_two_naive(uint32_t x) {
    return popcount_naive(x) == 1;
}

static int is_power_of_two(uint32_t x) {
    return x != 0u && (x & (x - 1u)) == 0u;
}

static uint32_t lowest_set_bit_naive(uint32_t x) {
    for (int i = 0; i < 32; i++) {
        if (x & (1u << i)) return 1u << i;
    }
    return 0u;
}

static uint32_t lowest_set_bit(uint32_t x) {
    return x & (0u - x);
}

static uint32_t next_pow2_naive(uint32_t x) {
    if (x <= 1u) return 1u;
    uint32_t p = 1u;
    while (p < x) p <<= 1;
    return p;
}

static uint32_t next_pow2(uint32_t x) {
    if (x <= 1u) return 1u;
    x--;
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return x + 1u;
}

static void xor_swap(uint32_t *a, uint32_t *b) {
    if (a != b) {
        *a ^= *b;
        *b ^= *a;
        *a ^= *b;
    }
}

int main(void) {
    uint32_t x = 5u;
    uint32_t y = x << 2;
    printf("x = %u, y = %u\n", x, y);
    print_binary(x);
    print_binary(y);

    const int N = 200000;
    uint32_t *vals = (uint32_t *)malloc((size_t)N * sizeof(uint32_t));
    uint32_t rng = 0x12345678u;
    vals[0] = 0u;
    vals[1] = 1u;
    vals[2] = 2u;
    vals[3] = 0x80000000u;
    vals[4] = 0xFFFFFFFFu;
    for (int i = 5; i < N; i++) {
        rng = rng * 1664525u + 1013904223u;
        vals[i] = rng;
    }

    int ok = 1;
    uint64_t sum_naive = 0, sum_hack = 0;

    double t0 = now_ms();
    for (int i = 0; i < N; i++) {
        uint32_t v = vals[i];
        uint32_t v_lo = v & 0x7FFFFFFFu;  // <= 2^31 for next_pow2
        sum_naive += (uint64_t)popcount_naive(v) + (uint64_t)is_power_of_two_naive(v) +
                     lowest_set_bit_naive(v) + next_pow2_naive(v_lo);
    }
    double t_naive = now_ms() - t0;

    double t1 = now_ms();
    for (int i = 0; i < N; i++) {
        uint32_t v = vals[i];
        uint32_t v_lo = v & 0x7FFFFFFFu;
        int pc = popcount_kernighan(v);
        int p2 = is_power_of_two(v);
        uint32_t lsb = lowest_set_bit(v);
        uint32_t np2 = next_pow2(v_lo);
        sum_hack += (uint64_t)pc + (uint64_t)p2 + lsb + np2;
    }
    double t_hack = now_ms() - t1;

    if (sum_naive != sum_hack) ok = 0;

    // Element-wise verification including __builtin_popcount and xor_swap.
    for (int i = 0; i < N; i++) {
        uint32_t v = vals[i];
        uint32_t v_lo = v & 0x7FFFFFFFu;
        int pc = popcount_kernighan(v);
        if (pc != popcount_naive(v) || pc != __builtin_popcount(v)) ok = 0;
        if (is_power_of_two(v) != is_power_of_two_naive(v)) ok = 0;
        if (lowest_set_bit(v) != lowest_set_bit_naive(v)) ok = 0;
        if (next_pow2(v_lo) != next_pow2_naive(v_lo)) ok = 0;
    }
    for (int i = 0; i < 1000; i++) {
        uint32_t a = vals[i], b = vals[i + 1];
        uint32_t ea = b, eb = a;
        xor_swap(&a, &b);
        if (a != ea || b != eb) ok = 0;
    }

    printf("bit_hacks (N=%d): naive %.3f ms, hacks %.3f ms\n", N, t_naive, t_hack);
    free(vals);
    return report("bit_hacks", ok);
}
