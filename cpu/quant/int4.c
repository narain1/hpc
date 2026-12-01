#include "../common.h"

#include <stdint.h>
#include <stdlib.h>

// Pack unsigned 4-bit values (0..15): low nibble = even index, high = odd.
static void pack_int4(const uint8_t *in, uint8_t *out, size_t n) {
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        out[i / 2] = (uint8_t)((in[i] & 0x0Fu) | ((in[i + 1] & 0x0Fu) << 4));
    }
    if (i < n) {
        out[i / 2] = (uint8_t)(in[i] & 0x0Fu);
    }
}

static void unpack_int4(const uint8_t *in, uint8_t *out, size_t n) {
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        uint8_t b = in[i / 2];
        out[i] = (uint8_t)(b & 0x0Fu);
        out[i + 1] = (uint8_t)((b >> 4) & 0x0Fu);
    }
    if (i < n) {
        out[i] = (uint8_t)(in[i / 2] & 0x0Fu);
    }
}

// Sign-extend a 4-bit two's-complement nibble to int8_t in [-8, 7].
static inline int8_t sext4(uint8_t nib) {
    return (int8_t)((int8_t)(nib << 4) >> 4);
}

static void pack_sint4(const int8_t *in, uint8_t *out, size_t n) {
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        uint8_t lo = (uint8_t)(in[i] & 0x0F);
        uint8_t hi = (uint8_t)(in[i + 1] & 0x0F);
        out[i / 2] = (uint8_t)(lo | (hi << 4));
    }
    if (i < n) {
        out[i / 2] = (uint8_t)(in[i] & 0x0F);
    }
}

static void unpack_sint4(const uint8_t *in, int8_t *out, size_t n) {
    size_t i = 0;
    for (; i + 1 < n; i += 2) {
        uint8_t b = in[i / 2];
        out[i] = sext4((uint8_t)(b & 0x0Fu));
        out[i + 1] = sext4((uint8_t)((b >> 4) & 0x0Fu));
    }
    if (i < n) {
        out[i] = sext4((uint8_t)(in[i / 2] & 0x0Fu));
    }
}

static inline int8_t clamp_int4(int v) {
    if (v < -8) return -8;
    if (v > 7) return 7;
    return (int8_t)v;
}

// Symmetric per-group int4 quantization (group_size = 32).
static void quantize_group_int4(const float *x, size_t n, size_t group_size,
                                uint8_t *packed, float *scales) {
    size_t ngroups = (n + group_size - 1) / group_size;
    int8_t qbuf[32];
    for (size_t g = 0; g < ngroups; g++) {
        size_t start = g * group_size;
        size_t len = (start + group_size <= n) ? group_size : (n - start);
        float max_abs = 0.0f;
        for (size_t i = 0; i < len; i++) {
            float a = fabsf(x[start + i]);
            if (a > max_abs) max_abs = a;
        }
        float scale = max_abs / 7.0f;
        scales[g] = scale;
        float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
        for (size_t i = 0; i < len; i++) {
            qbuf[i] = clamp_int4((int)lroundf(x[start + i] * inv));
        }
        pack_sint4(qbuf, packed + (start / 2), len);
    }
}

static void dequantize_group_int4(const uint8_t *packed, const float *scales,
                                  size_t n, size_t group_size, float *out) {
    size_t ngroups = (n + group_size - 1) / group_size;
    int8_t qbuf[32];
    for (size_t g = 0; g < ngroups; g++) {
        size_t start = g * group_size;
        size_t len = (start + group_size <= n) ? group_size : (n - start);
        float scale = scales[g];
        unpack_sint4(packed + (start / 2), qbuf, len);
        for (size_t i = 0; i < len; i++) {
            out[start + i] = (float)qbuf[i] * scale;
        }
    }
}

int main(void) {
    int ok = 1;

    // 1. Exhaustive round-trip of all 256 packed byte values + odd-length array.
    for (int b = 0; b < 256; b++) {
        uint8_t byte = (uint8_t)b;
        uint8_t nibs[2], repacked = 0;
        unpack_int4(&byte, nibs, 2);
        pack_int4(nibs, &repacked, 2);
        if (repacked != byte || nibs[0] != (byte & 0x0Fu) || nibs[1] != (byte >> 4)) {
            ok = 0;
        }
    }
    uint8_t u_in[7] = {0, 15, 7, 8, 3, 12, 9};
    uint8_t u_pack[4] = {0}, u_out[7] = {0};
    pack_int4(u_in, u_pack, 7);
    unpack_int4(u_pack, u_out, 7);
    for (int i = 0; i < 7; i++) {
        if (u_in[i] != u_out[i]) ok = 0;
    }

    // 2. Signed int4 [-8, 7] pack/unpack round-trip (odd length).
    int8_t s_in[17];
    for (int i = 0; i < 16; i++) s_in[i] = (int8_t)(i - 8);
    s_in[16] = -5;
    uint8_t s_pack[9] = {0};
    int8_t s_out[17] = {0};
    pack_sint4(s_in, s_pack, 17);
    unpack_sint4(s_pack, s_out, 17);
    for (int i = 0; i < 17; i++) {
        if (s_in[i] != s_out[i]) ok = 0;
    }

    // 3. Symmetric per-group (group_size = 32) quantization with n not multiple of 32.
    const size_t n = 1000;
    const size_t group_size = 32;
    const size_t ngroups = (n + group_size - 1) / group_size;
    const size_t nbytes = (n + 1) / 2;

    float *x = (float *)malloc(n * sizeof(float));
    float *deq = (float *)malloc(n * sizeof(float));
    float *scales = (float *)malloc(ngroups * sizeof(float));
    float *scales2 = (float *)malloc(ngroups * sizeof(float));
    uint8_t *packed = (uint8_t *)calloc(nbytes, 1);
    uint8_t *packed2 = (uint8_t *)calloc(nbytes, 1);

    uint32_t rng = 123456789u;
    for (size_t i = 0; i < n; i++) {
        rng = rng * 1664525u + 1013904223u;
        float u = (float)(rng >> 8) * (1.0f / 16777216.0f);  // [0, 1)
        x[i] = (u * 2.0f - 1.0f) * (1.0f + (float)(i / group_size) * 0.25f);
    }

    double t0 = now_ms();
    for (int it = 0; it < 200; it++) {
        quantize_group_int4(x, n, group_size, packed, scales);
    }
    double t_quant = now_ms() - t0;

    double t1 = now_ms();
    for (int it = 0; it < 200; it++) {
        dequantize_group_int4(packed, scales, n, group_size, deq);
    }
    double t_deq = now_ms() - t1;

    // Check error bound per group: max |x - deq| <= scale/2 + 1e-6.
    for (size_t g = 0; g < ngroups; g++) {
        size_t start = g * group_size;
        size_t len = (start + group_size <= n) ? group_size : (n - start);
        float err = max_abs_diff(x + start, deq + start, (long)len);
        if (err > scales[g] * 0.5f + 1e-6f) ok = 0;
    }

    // Check idempotency: quantize(dequantize(q)) == q.
    quantize_group_int4(deq, n, group_size, packed2, scales2);
    for (size_t i = 0; i < nbytes; i++) {
        if (packed[i] != packed2[i]) ok = 0;
    }

    printf("int4 (n=%zu, g=%zu): quant %.3f ms, dequant %.3f ms\n",
           n, group_size, t_quant, t_deq);

    free(x);
    free(deq);
    free(scales);
    free(scales2);
    free(packed);
    free(packed2);
    return report("int4", ok);
}
