from __future__ import annotations

import torch
from torch import Tensor, nn


class _QuantizationSte(torch.autograd.Function):
    @staticmethod
    def forward(ctx: torch.autograd.function.FunctionCtx, image: Tensor) -> Tensor:
        quantized = (image * 256.0).to(dtype=torch.int32).to(dtype=image.dtype) / 256.0
        return quantized

    @staticmethod
    def backward(ctx: torch.autograd.function.FunctionCtx, grad_output: Tensor) -> tuple[Tensor]:
        return (grad_output,)


class Quantization(nn.Module):
    """Lua quantization 噪声的直通估计近似。"""

    def forward(self, encoded_image: Tensor, _: Tensor) -> Tensor:
        return _QuantizationSte.apply(encoded_image)
