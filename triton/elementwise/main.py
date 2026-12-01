"""Elementwise fp16 addition kernel in Triton."""

import sys

try:
    import torch
    import triton
    import triton.language as tl
except ImportError as exc:
    print(f"SKIP elementwise_add: torch/triton not available ({exc})")
    sys.exit(0)

if not torch.cuda.is_available():
    print("SKIP elementwise_add: no CUDA device (torch.cuda.is_available() is False)")
    sys.exit(0)


@triton.jit
def elementwise_add_f16_kernel(a_ptr, b_ptr, c_ptr, N, block_size: tl.constexpr):
    pid = tl.program_id(0)
    idx = pid * block_size + tl.arange(0, block_size)
    mask = idx < N

    a = tl.load(a_ptr + idx, mask=mask, other=0)
    b = tl.load(b_ptr + idx, mask=mask, other=0)

    c = a + b
    tl.store(c_ptr + idx, c, mask=mask)


def test_elementwise_add_f16() -> None:
    torch.manual_seed(0)
    N = 1024
    dtype = torch.float16
    block_size = 128

    a = torch.randn(N, dtype=dtype, device="cuda")
    b = torch.randn(N, dtype=dtype, device="cuda")
    c_triton = torch.empty_like(a)

    grid = (triton.cdiv(N, block_size),)
    elementwise_add_f16_kernel[grid](a, b, c_triton, N, block_size)
    torch.testing.assert_close(c_triton, a + b, rtol=1e-3, atol=1e-3)


def main() -> int:
    try:
        test_elementwise_add_f16()
        print("PASS elementwise_add")
        return 0
    except AssertionError as exc:
        print(f"FAIL elementwise_add: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
