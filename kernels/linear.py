"""Dispatch hook routing small-batch FP16 linear projections (2 <= M <= 16) to skinny_gemm."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from kernels.skinny_gemm import skinny_linear

_SKINNY_GEMM_ENABLED = True

def set_skinny_gemm_enabled(enabled: bool) -> None:
    """Enable or disable the custom sm_75 skinny-M CUDA kernel at runtime."""
    global _SKINNY_GEMM_ENABLED
    _SKINNY_GEMM_ENABLED = bool(enabled)


def is_skinny_gemm_enabled() -> bool:
    """Return whether the custom skinny-M CUDA kernel is currently enabled."""
    return _SKINNY_GEMM_ENABLED


def linear_fp16(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Drop-in F.linear replacement using skinny_linear for CUDA FP16 2 <= M <= 16."""
    if _SKINNY_GEMM_ENABLED and x.is_cuda and x.dtype == torch.float16 and weight.dtype == torch.float16:
        k = x.shape[-1]
        m = x.numel() // k if k > 0 else 0
        if 2 <= m <= 16 and (k % 2 == 0):
            return skinny_linear(x, weight, bias)
    return F.linear(x, weight, bias)