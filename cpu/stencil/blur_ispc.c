// Build with: ispc -O2 tiled_blur.ispc -o tiled_blur.o -h tiled_blur_ispc.h && gcc -O2 blur_ispc.c tiled_blur.o
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "../common.h"

#define W 512
#define K 5

// ISPC tiled_blur function from tiled_blur.ispc (writes only pixels where the k x k window fits).
extern void tiled_blur(uint8_t *in, uint8_t *out, int w, int h, int kernel_size);

static void generate_image(uint8_t *img, int w, int h) {
    uint32_t state = 246813579u;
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

static void blur_ref(const uint8_t *in, uint8_t *out, int w, int h, int kernel_size) {
    int radius = kernel_size / 2;
    int area = kernel_size * kernel_size;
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

int main(void) {
    int radius = K / 2;
    size_t nbytes = (size_t)W * W * 3;

    uint8_t *in_buf = (uint8_t *)calloc(nbytes, 1);
    uint8_t *out_ispc = (uint8_t *)calloc(nbytes, 1);
    uint8_t *out_ref = (uint8_t *)calloc(nbytes, 1);
    if (!in_buf || !out_ispc || !out_ref) {
        fprintf(stderr, "calloc failed\n");
        free(in_buf);
        free(out_ispc);
        free(out_ref);
        return 1;
    }

    uint8_t *in = in_buf;
    generate_image(in, W, W);

    double t0 = now_ms();
    blur_ref(in, out_ref, W, W, K);
    double t_ref = now_ms() - t0;

    t0 = now_ms();
    tiled_blur(in, out_ispc, W, W, K);
    double t_ispc = now_ms() - t0;

    int ok = 1;
    for (int y = radius; y < W - radius && ok; y++) {
        for (int x = radius; x < W - radius && ok; x++) {
            for (int c = 0; c < 3; c++) {
                int idx = (y * W + x) * 3 + c;
                if (out_ispc[idx] != out_ref[idx]) {
                    ok = 0;
                    break;
                }
            }
        }
    }

    printf("blur_ispc %dx%d k=%d: ref=%.2f ms, ispc=%.2f ms\n", W, W, K, t_ref, t_ispc);

    free(in_buf);
    free(out_ispc);
    free(out_ref);

    return report("blur_ispc", ok);
}
