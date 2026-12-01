#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

#define W 512
#define K 5

static void generate_image(uint8_t *img, int w, int h) {
    uint32_t state = 987654321u;
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            state = state * 1664525u + 1013904223u;
            uint8_t noise = (uint8_t)(state >> 24);
            int idx = (y * w + x) * 3;
            img[idx + 0] = (uint8_t)((x * 255 / w + (noise & 31)) & 255);
            img[idx + 1] = (uint8_t)((y * 255 / h + ((noise >> 2) & 31)) & 255);
            img[idx + 2] = (uint8_t)(((x + y) * 255 / (w + h) + ((noise >> 4) & 31)) & 255);
        }
    }
}

// Naive clamped blur (averages valid neighbors, count-based).
void blur(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    for (int c = 0; c < 3; c++) {
        for (int y = 0; y < h; y++) {
            for (int x = 0; x < w; x++) {
                int sum = 0;
                int count = 0;
                for (int j = -radius; j <= radius; j++) {
                    for (int i = -radius; i <= radius; i++) {
                        int x2 = x + i;
                        int y2 = y + j;
                        if (x2 >= 0 && x2 < w && y2 >= 0 && y2 < h) {
                            sum += in[(y2 * w + x2) * 3 + c];
                            count++;
                        }
                    }
                }
                out[(y * w + x) * 3 + c] = (uint8_t)(sum / count);
            }
        }
    }
}

// Extract all k x k windows (stride s) for one channel c of an interleaved RGB image.
// Each window is written as one row of length k*k in col_matrix (out_h*out_w x k*k).
void img2col(const uint8_t *in, int h, int w, int c, int k, int s, uint8_t *col_matrix) {
    int kk = k * k;
    int row = 0;
    for (int y = 0; y <= h - k; y += s) {
        for (int x = 0; x <= w - k; x += s) {
            uint8_t *dst = col_matrix + (size_t)row * kk;
            int p = 0;
            for (int i = 0; i < k; i++) {
                for (int j = 0; j < k; j++) {
                    dst[p++] = in[((y + i) * w + (x + j)) * 3 + c];
                }
            }
            row++;
        }
    }
}

// im2col-based blur: build col_matrix per channel, then take row-mean (GEMM with 1/k^2).
// Border pixels are copied from ref_border so full output matches blur().
void blur2(const uint8_t *in, const uint8_t *ref_border, uint8_t *out, int w, int h, int k) {
    int radius = k / 2;
    int out_h = h - k + 1;
    int out_w = w - k + 1;
    int kk = k * k;

    memcpy(out, ref_border, (size_t)w * h * 3);

    uint8_t *col = (uint8_t *)malloc((size_t)out_h * out_w * kk);
    if (!col) return;

    for (int c = 0; c < 3; c++) {
        img2col(in, h, w, c, k, 1, col);
        for (int oy = 0; oy < out_h; oy++) {
            for (int ox = 0; ox < out_w; ox++) {
                const uint8_t *row = col + (size_t)(oy * out_w + ox) * kk;
                int sum = 0;
                for (int p = 0; p < kk; p++) {
                    sum += row[p];
                }
                int y = oy + radius;
                int x = ox + radius;
                out[(y * w + x) * 3 + c] = (uint8_t)(sum / kk);
            }
        }
    }

    free(col);
}

int main(void) {
    size_t nbytes = (size_t)W * W * 3;
    uint8_t *in = (uint8_t *)malloc(nbytes);
    uint8_t *out_ref = (uint8_t *)malloc(nbytes);
    uint8_t *out_im2col = (uint8_t *)malloc(nbytes);
    if (!in || !out_ref || !out_im2col) {
        fprintf(stderr, "malloc failed\n");
        free(in);
        free(out_ref);
        free(out_im2col);
        return 1;
    }

    generate_image(in, W, W);

    double t0 = now_ms();
    blur(in, out_ref, W, W, K);
    double t_ref = now_ms() - t0;

    t0 = now_ms();
    blur2(in, out_ref, out_im2col, W, W, K);
    double t_im2col = now_ms() - t0;

    int ok = (memcmp(out_ref, out_im2col, nbytes) == 0);
    printf("blur_im2col %dx%d k=%d: ref=%.2f ms, im2col=%.2f ms\n", W, W, K, t_ref, t_im2col);

    free(in);
    free(out_ref);
    free(out_im2col);

    return report("blur_im2col", ok);
}
