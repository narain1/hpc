"""Simple single-row Triton softmax (one program per row, non-persistent).

See fused_softmax.py for the full version with benchmarking and multi-warp tuning.
"""

import sys

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:
    print(f"SKIP softmax: torch/triton not available ({exc})")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP softmax: no CUDA device (torch.cuda.is_available() is False)")
    sys.exit(0)


@triton.jit
def softmax_kernel(
    x_ptr,
    output_ptr,
    stride_xm,
    stride_xn,
    stride_om,
    stride_on,
    n_cols,
    BLOCK_SIZE: tl.constexpr,
):
    row_id = tl.program_id(0)
    offset = tl.arange(0, BLOCK_SIZE)
    mask = offset < n_cols

    x_ptrs = x_ptr + row_id * stride_xm + offset * stride_xn
    output_ptrs = output_ptr + row_id * stride_om + offset * stride_on

    row = tl.load(x_ptrs, mask=mask, other=-float("inf"))
    max_val = tl.max(row, axis=0)

    exp_row = tl.exp(row - max_val)
    sum_exp = tl.sum(exp_row, axis=0)

    softmax_res = exp_row / sum_exp
    tl.store(output_ptrs, softmax_res, mask=mask)


def softmax(x: torch.Tensor) -> torch.Tensor:
    assert x.ndim == 2, "expected 2D tensor"
    x = x.to(device="cuda")
    output = torch.empty_like(x)
    m, n = x.shape
    BLOCK_SIZE = triton.next_power_of_2(n)
    grid = (m,)
    softmax_kernel[grid](
        x,
        output,
        x.stride(0),
        x.stride(1),
        output.stride(0),
        output.stride(1),
        n,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    return output


def main() -> int:
    torch.manual_seed(0)
    shapes = [(1024, 1024), (37, 1000)]
    try:
        for shape in shapes:
            x = torch.randn(shape, device="cuda", dtype=torch.float32)
            y_triton = softmax(x)
            y_torch = torch.softmax(x, dim=-1)
            torch.testing.assert_close(y_triton, y_torch, rtol=1e-5, atol=1e-5)
        print("PASS softmax")
        return 0
    except AssertionError as exc:
        print(f"FAIL softmax: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
