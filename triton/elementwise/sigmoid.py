"""Elementwise sigmoid kernel in Triton (computed in fp32)."""

import sys

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:
    print(f"SKIP sigmoid: torch/triton not available ({exc})")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP sigmoid: no CUDA device (torch.cuda.is_available() is False)")
    sys.exit(0)


@triton.jit
def sigmoid_kernel(x_ptr, y_ptr, N, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = idx < N

    x = tl.load(x_ptr + idx, mask=mask, other=0.0)
    x_f32 = x.to(tl.float32)
    y = (1.0 / (1.0 + tl.exp(-x_f32))).to(x.dtype)
    tl.store(y_ptr + idx, y, mask=mask)


def sigmoid(x: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    x_flat = x.contiguous().view(-1)
    y_flat = torch.empty_like(x_flat)
    n = x_flat.numel()
    grid = (triton.cdiv(n, block_size),)
    sigmoid_kernel[grid](x_flat, y_flat, n, BLOCK_SIZE=block_size)
    return y_flat.view_as(x)


def main() -> int:
    torch.manual_seed(0)
    N = 100003
    try:
        for dtype, tol in [(torch.float32, 1e-5), (torch.float16, 1e-3)]:
            x = torch.randn(N, device="cuda", dtype=dtype)
            y_triton = sigmoid(x)
            y_torch = torch.sigmoid(x)
            torch.testing.assert_close(y_triton, y_torch, rtol=tol, atol=tol)
        print("PASS sigmoid")
        return 0
    except AssertionError as exc:
        print(f"FAIL sigmoid: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
