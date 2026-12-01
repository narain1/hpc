#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../common.h"

#define W 1024
#define K 5
#define XS 64
#define TILE_SIZE 32

static void generate_image(uint8_t *img, int w, int h) {
    uint32_t state = 123456789u;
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

// Naive scalar reference: average full k x k interior windows, copy border pixels from input.
static void blur_ref(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    int area = kernel_size * kernel_size;
    memcpy(out, in, (size_t)w * h * 3);

    for (int y = radius; y < h - radius; y++) {
        for (int x = radius; x < w - radius; x++) {
            for (int c = 0; c < 3; c++) {
                int sum = 0;
                for (int j = -radius; j <= radius; j++) {
                    for (int i = -radius; i <= radius; i++) {
                        sum += in[(y + j) * w * 3 + (x + i) * 3 + c];
                    }
                }
                out[y * w * 3 + x * 3 + c] = (uint8_t)(sum / area);
            }
        }
    }
}

// OpenMP-parallelized blur over channels and rows.
void blur(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    int area = kernel_size * kernel_size;
    memcpy(out, in, (size_t)w * h * 3);

    #pragma omp parallel for collapse(2)
    for (int c = 0; c < 3; c++) {
        for (int y = radius; y < h - radius; y++) {
            for (int x = radius; x < w - radius; x++) {
                int sum = 0;
                for (int j = -radius; j <= radius; j++) {
                    for (int i = -radius; i <= radius; i++) {
                        sum += in[(y + j) * w * 3 + (x + i) * 3 + c];
                    }
                }
                out[y * w * 3 + x * 3 + c] = (uint8_t)(sum / area);
            }
        }
    }
}

// Column-strip blur for better horizontal cache reuse.
void blur2(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    int area = kernel_size * kernel_size;
    memcpy(out, in, (size_t)w * h * 3);

    for (int c = 0; c < 3; c++) {
        for (int start_col = radius; start_col < w - radius; start_col += XS) {
            int end_col = start_col + XS;
            if (end_col > w - radius) end_col = w - radius;

            for (int y = radius; y < h - radius; y++) {
                for (int x = start_col; x < end_col; x++) {
                    int sum = 0;
                    for (int j = -radius; j <= radius; j++) {
                        for (int i = -radius; i <= radius; i++) {
                            sum += in[(y + j) * w * 3 + (x + i) * 3 + c];
                        }
                    }
                    out[y * w * 3 + x * 3 + c] = (uint8_t)(sum / area);
                }
            }
        }
    }
}

// OpenMP tiled blur (TILE_SIZE x TILE_SIZE blocks).
void tiled_blur(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    int area = kernel_size * kernel_size;
    memcpy(out, in, (size_t)w * h * 3);

    #pragma omp parallel for collapse(2)
    for (int c = 0; c < 3; c++) {
        for (int ty = radius; ty < h - radius; ty += TILE_SIZE) {
            for (int tx = radius; tx < w - radius; tx += TILE_SIZE) {
                int y_end = ty + TILE_SIZE;
                int x_end = tx + TILE_SIZE;
                if (y_end > h - radius) y_end = h - radius;
                if (x_end > w - radius) x_end = w - radius;

                for (int y = ty; y < y_end; y++) {
                    for (int x = tx; x < x_end; x++) {
                        int sum = 0;
                        for (int j = -radius; j <= radius; j++) {
                            for (int i = -radius; i <= radius; i++) {
                                sum += in[(y + j) * w * 3 + (x + i) * 3 + c];
                            }
                        }
                        out[y * w * 3 + x * 3 + c] = (uint8_t)(sum / area);
                    }
                }
            }
        }
    }
}

static void write_file(const uint8_t *arr, const char *filename, size_t nbytes) {
    FILE *f = fopen(filename, "wb");
    if (!f) {
        perror("fopen");
        return;
    }
    fwrite(arr, 1, nbytes, f);
    fclose(f);
}

int main(int argc, char **argv) {
    size_t nbytes = (size_t)W * W * 3;
    uint8_t *in = (uint8_t *)malloc(nbytes);
    uint8_t *ref = (uint8_t *)malloc(nbytes);
    uint8_t *out1 = (uint8_t *)malloc(nbytes);
    uint8_t *out2 = (uint8_t *)malloc(nbytes);
    uint8_t *out3 = (uint8_t *)malloc(nbytes);
    if (!in || !ref || !out1 || !out2 || !out3) {
        fprintf(stderr, "malloc failed\n");
        free(in);
        free(ref);
        free(out1);
        free(out2);
        free(out3);
        return 1;
    }

    generate_image(in, W, W);

    double t0 = now_ms();
    blur_ref(in, ref, W, W, K);
    double t_ref = now_ms() - t0;

    t0 = now_ms();
    blur(in, out1, W, W, K);
    double t_omp = now_ms() - t0;

    t0 = now_ms();
    blur2(in, out2, W, W, K);
    double t_strip = now_ms() - t0;

    t0 = now_ms();
    tiled_blur(in, out3, W, W, K);
    double t_tiled = now_ms() - t0;

    int ok = (memcmp(ref, out1, nbytes) == 0) &&
             (memcmp(ref, out2, nbytes) == 0) &&
             (memcmp(ref, out3, nbytes) == 0);

    printf("blur %dx%d k=%d: ref=%.2f ms, omp=%.2f ms, strip=%.2f ms, tiled=%.2f ms\n",
           W, W, K, t_ref, t_omp, t_strip, t_tiled);

    if (argc > 1) {
        write_file(out3, argv[1], nbytes);
    }

    free(in);
    free(ref);
    free(out1);
    free(out2);
    free(out3);

    return report("blur", ok);
}
