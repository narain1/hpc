"""RGB -> grayscale CUDA kernel compiled into PyTorch at runtime with load_inline.

    python cuda/12_torch_extension/grayscale.py [image.jpg]

Checks the kernel against the same weighted sum computed by torch and writes gray.png.
"""
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>

#define CHECK_CUDA(x) TORCH_CHECK(x.device().is_cuda(), #x " must be a CUDA tensor")
#define CHECK_CONTIGUOUS(x) TORCH_CHECK(x.is_contiguous(), #x " must be contiguous")
#define CHECK_INPUT(x) CHECK_CUDA(x); CHECK_CONTIGUOUS(x)

static inline unsigned int cdiv(unsigned int a, unsigned int b) { return (a + b - 1) / b; }

// Planar input [3, H, W] uint8. One thread per pixel, ITU-R BT.601 luma weights.
__global__ void rgb_to_grayscale_kernel(const unsigned char* x, unsigned char* out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (unsigned char)(0.2989f * x[i] + 0.5870f * x[i + n] + 0.1140f * x[i + 2 * n]);
}

torch::Tensor rgb_to_grayscale(torch::Tensor input) {
    CHECK_INPUT(input);
    TORCH_CHECK(input.scalar_type() == torch::kByte && input.dim() == 3 && input.size(0) == 3,
                "expected uint8 tensor of shape [3, H, W]");
    int h = input.size(1), w = input.size(2);
    auto output = torch::empty({h, w}, input.options());
    int threads = 256;
    rgb_to_grayscale_kernel<<<cdiv(w * h, threads), threads>>>(
        input.data_ptr<unsigned char>(), output.data_ptr<unsigned char>(), w * h);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}
"""
CPP_SRC = "torch::Tensor rgb_to_grayscale(torch::Tensor input);"


def main() -> int:
    if not torch.cuda.is_available():
        print("SKIP grayscale: no CUDA device")
        return 0
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "test.jpg")
    module = load_inline(name="grayscale_ext", cpp_sources=[CPP_SRC], cuda_sources=[CUDA_SRC],
                         functions=["rgb_to_grayscale"], extra_cuda_cflags=["-O2"])
    img = torch.from_numpy(np.array(Image.open(path).convert("RGB"))).permute(2, 0, 1).contiguous().cuda()
    out = module.rgb_to_grayscale(img)
    w = torch.tensor([0.2989, 0.5870, 0.1140], device="cuda").view(3, 1, 1)
    ref = (img.float() * w).sum(0).to(torch.uint8)
    diff = (out.int() - ref.int()).abs().max().item()
    Image.fromarray(out.cpu().numpy()).save("gray.png")
    ok = diff <= 1
    print(f"{'PASS' if ok else 'FAIL'} grayscale {tuple(img.shape[1:])}: max diff {diff} (rounding), wrote gray.png")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
