# hpc

Study kernels for GPU and CPU performance work: CUDA kernels written step by step from a naive version to an optimized one, SIMD and OpenMP CPU code, AMX tiles, and Triton kernels. Most of it follows *Programming Massively Parallel Processors* (Hwu, Kirk, El Hajj) and was originally run on ASU's Sol Slurm cluster.

Every program builds its own input, checks each variant against a CPU or naive reference, prints timings, and exits nonzero if a check fails. `make run` stops at the first failure.

## Layout

| Directory | What it covers |
|---|---|
| `cuda/00_device_query` | Device properties, thread and block index mapping |
| `cuda/01_vector_add` | Scalar, grid-stride, `float4`, `half2`, 128-bit fp16 and thread-coarsened vector add; row broadcast |
| `cuda/02_elementwise` | ReLU, sigmoid, a warp-divergence demo, histogram with shared-memory privatization |
| `cuda/03_reduction` | Interleaved (divergent), sequential addressing, shared memory, warp-shuffle final stage; multi-block for any N |
| `cuda/04_scan` | Kogge-Stone and Brent-Kung block scans, hierarchical multi-block scan |
| `cuda/05_matmul` | Naive, coalesced, shared-memory tiled, 1D block-tiled SGEMM; GFLOP/s at N=4096 |
| `cuda/06_conv1d` | Naive, `__constant__` mask, tiled with halo |
| `cuda/07_softmax` | Three-pass, block-reduction and online (single-pass) warp-per-row softmax |
| `cuda/08_flash_attention` | FlashAttention-1 style forward pass: tiled Q/K/V in shared memory, online softmax, optional causal mask |
| `cuda/09_image` | Nearest-neighbour 2D upsampling |
| `cuda/10_dropout` | Dropout with a counter-based hash RNG (no cuRAND), checks keep rate and 1/(1-p) scaling |
| `cuda/11_thrust` | Thrust basics |
| `cuda/12_torch_extension` | RGB to grayscale kernel loaded into PyTorch with `load_inline` |
| `cpu/stencil` | Box blur (naive, OpenMP, strip, tiled, im2col, ISPC), 1D heat equation, Jacobi and red-black Gauss-Seidel |
| `cpu/simd` | AVX2 sum, max and inclusive prefix scan, FMA, Kahan summation |
| `cpu/amx` | INT8 tile GEMM with Intel AMX (skips if the CPU has no AMX) |
| `cpu/quant` | int4 pack/unpack and group-wise symmetric quantization |
| `cpu/attention` | Causal attention on GPT-2 `(B, T, 3C)` layout, naive and blocked online-softmax; softmax variants |
| `cpu/misc` | Bit tricks, OpenMP numerical integration |
| `triton` | Row softmax, fused softmax with a bandwidth benchmark, elementwise add and sigmoid |

## Results on an RTX 3090

All 12 CUDA programs pass their checks (CUDA 12.8, driver 580.173, `make -C cuda run`). Selected timings; peak is 936 GB/s and 35.6 fp32 TFLOP/s:

| Program | Kernel | Result |
| --- | --- | --- |
| matmul, N=4096 fp32 | naive -> coalesced -> shared tiled -> 1D block-tiled -> 2D block-tiled | 472 -> 1875 -> 2447 -> 6964 -> 11529 GFLOP/s |
| flash_attention, BH=32 T=1024 D=64 | naive 3-kernel vs flash forward | 16.7 ms -> 0.96 ms (8.9 TFLOP/s) |
| reduction, n=16.8M | interleaved -> sequential -> grid-stride -> shuffle + atomicAdd | 161 -> 258 -> 775 -> 806 GB/s |
| softmax, 8192 x 2048 | thread/row -> block/row | 111 -> 652 GB/s |
| histogram | global atomics -> shared-memory privatized | 6.72 ms -> 0.083 ms |
| vector_add, n=16.8M | fp32 / fp16 | 728 / 825 GB/s |

## Build and run

CUDA (needs a GPU only to run; set `ARCH` for your card, e.g. `sm_80` A100, `sm_86` RTX 3090, `sm_90` H100):

```sh
make -C cuda ARCH=sm_86
make -C cuda run
./cuda/bin/matmul 2048          # most programs take a size argument
```

CPU (gcc, OpenMP; AVX2 and FMA required, AMX and ISPC optional):

```sh
make -C cpu
make -C cpu run
```

Triton and the PyTorch extension (need `torch`, `triton` and a CUDA GPU; they print SKIP otherwise):

```sh
python triton/fused_softmax.py
python cuda/12_torch_extension/grayscale.py
```

On ASU Sol, `source modules.sh` loads the gcc, mamba and CUDA modules first.

## Limitations

- These are teaching kernels. The matmul and attention kernels use CUDA cores only (no tensor cores, no `cp.async`), so expect them to trail cuBLAS and FlashAttention-2 by a wide margin.
- The matmul timing at N=4096 checks each kernel against the naive GPU kernel; the CPU reference is only used at smaller sizes.
- The OpenMP stencil versions are slower than serial at the default sizes, which are small enough that thread start-up dominates.
