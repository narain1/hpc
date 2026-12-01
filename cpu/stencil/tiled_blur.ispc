// tiled_blur.ispc: box blur of an interleaved RGB uint8 image.
// Only pixels whose full k x k window fits are written (radius..h-1-radius).
// ISPC allows one foreach per nest, so x/y use a 2D foreach and channels a plain loop.

export void tiled_blur(uniform uint8 in[], uniform uint8 out[], uniform int w, uniform int h, uniform int kernel_size) {
    uniform int radius = kernel_size / 2;
    uniform int area = kernel_size * kernel_size;

    // ISPC maps x across SIMD lanes; each lane handles one pixel.
    foreach (y = radius ... h - radius, x = radius ... w - radius) {
        for (uniform int c = 0; c < 3; c++) {
            int sum = 0;
            for (uniform int j = -radius; j <= radius; j++) {
                for (uniform int i = -radius; i <= radius; i++) {
                    sum += in[(y + j) * w * 3 + (x + i) * 3 + c];
                }
            }
            out[y * w * 3 + x * 3 + c] = (uint8)(sum / area);
        }
    }
}
