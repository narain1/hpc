"""Row-wise fused softmax in Triton (tutorial-style)."""

import sys

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:
    print(f"SKIP fused_softmax: torch/triton not available ({exc})")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP fused_softmax: no CUDA device (torch.cuda.is_available() is False)")
    sys.exit(0)


@triton.jit
def softmax_kernel(
    output_ptr,
    input_ptr,
    input_row_stride,
    output_row_stride,
    n_rows,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    col_offsets = tl.arange(0, BLOCK_SIZE)
    mask = col_offsets < n_cols

    for row_idx in tl.range(row_start, n_rows, row_step):
        row_start_ptr = input_ptr + row_idx * input_row_stride
        row = tl.load(row_start_ptr + col_offsets, mask=mask, other=-float("inf"))
        row_minus_max = row - tl.max(row, axis=0)
        numerator = tl.exp(row_minus_max)
        denominator = tl.sum(numerator, axis=0)
        softmax_output = numerator / denominator

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        tl.store(output_row_start_ptr + col_offsets, softmax_output, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2, "expected 2D tensor"
    n_rows, n_cols = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_warps = 4
    if BLOCK_SIZE >= 2048:
        num_warps = 8
    if BLOCK_SIZE >= 4096:
        num_warps = 16

    y = torch.empty_like(x)
    grid = (n_rows,)
    softmax_kernel[grid](
        y,
        x,
        x.stride(0),
        y.stride(0),
        n_rows,
        n_cols,
        BLOCK_SIZE=BLOCK_SIZE,
        num_warps=num_warps,
    )
    return y


def naive_softmax(x: torch.Tensor) -> torch.Tensor:
    x_max = x.max(dim=1, keepdim=True).values
    z = x - x_max
    numerator = torch.exp(z)
    denominator = numerator.sum(dim=1, keepdim=True)
    return numerator / denominator


def bench(M: int = 4096, Ns=(256, 512, 1024, 2048, 4096, 8192)) -> None:
    print(f"\nBenchmark (M={M}, fp32, GB/s):")
    print(f"{'N':>6}  {'triton':>10}  {'torch':>10}  {'naive':>10}")
    for N in Ns:
        x = torch.randn(M, N, device="cuda", dtype=torch.float32)
        total_bytes = 2 * x.numel() * x.element_size()

        ms_triton = triton.testing.do_bench(lambda: softmax(x))
        ms_torch = triton.testing.do_bench(lambda: torch.softmax(x, dim=-1))
        ms_naive = triton.testing.do_bench(lambda: naive_softmax(x))

        gbps = lambda ms: total_bytes * 1e-9 / (ms * 1e-3)
        print(f"{N:6d}  {gbps(ms_triton):10.2f}  {gbps(ms_torch):10.2f}  {gbps(ms_naive):10.2f}")


def main() -> int:
    torch.manual_seed(0)
    shapes = [(1823, 781), (4, 1024), (128, 4096)]
    try:
        for shape in shapes:
            x = torch.randn(shape, device="cuda", dtype=torch.float32)
            y_triton = softmax(x)
            y_torch = torch.softmax(x, dim=-1)
            y_naive = naive_softmax(x)
            torch.testing.assert_close(y_triton, y_torch, rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(y_triton, y_naive, rtol=1e-5, atol=1e-5)
        print("PASS fused_softmax")
    except AssertionError as exc:
        print(f"FAIL fused_softmax: {exc}")
        return 1

    bench()
    return 0


if __name__ == "__main__":
    sys.exit(main())
