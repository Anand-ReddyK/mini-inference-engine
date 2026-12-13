"""JIT-compiled sm_75 CUDA extensions for skinny-M (2 <= M <= 16) FP16 linear projections."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

_CUDA_GCC14 = "/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++"
_CUDA_BIN = "/usr/local/cuda/bin"

@lru_cache(maxsize=1)
def _load_extension():
    """Compile (once) and load the skinny_gemm_ext CUDA C++ extension for sm_75."""
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "7.5")
    if Path(_CUDA_GCC14).exists():
        os.environ.setdefault("CXX", _CUDA_GCC14)
    if Path(_CUDA_BIN).exists() and _CUDA_BIN not in os.environ.get("PATH", ""):
        os.environ["PATH"] = f"{_CUDA_BIN}:{os.environ.get('PATH', '')}"

    here = Path(__file__).resolve().parent
    src = here / "csrc" / "skinny_gemm.cu"
    build_dir = here / "build"
    build_dir.mkdir(exist_ok=True, parents=True)

    extra_cuda_cflags = ["-O3", "-arch=sm_75"]
    if Path(_CUDA_GCC14).exists():
        extra_cuda_cflags.extend(["-ccbin", _CUDA_GCC14])

    return load(
        name="skinny_gemm_ext",
        sources=[str(src)],
        build_directory=str(build_dir),
        extra_cflags=["-O3"],
        extra_cuda_cflags=extra_cuda_cflags,
        verbose=False
    )


def warmup_extension() -> None:
    """Eagerly compile/load the CUDA extension so first-step latency isn't skewed."""
    _load_extension()

def skinny_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute x @ weight.T + bias for 2 <= M <= 16 using the sm_75 skinny-M CUDA kernel."""
    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    out_2d = _load_extension().skinny_gemm_fp16(x_2d, weight, bias)
    return out_2d.reshape(*orig_shape[:-1], weight.shape[0])