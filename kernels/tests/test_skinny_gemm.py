"""Parity and microbenchmark suite for the sm_75 skinny-M FP16 CUDA kernel."""

from __future__ import annotations

import time
import torch
import torch.nn.functional as F

from kernels.skinny_gemm import skinny_linear, warmup_extension

QWEN_SHAPES = [
    ("q_proj / o_proj", 896, 896, True),
    ("k_proj / v_proj", 896, 128, True),
    ("gate_proj / up_proj", 896, 4864, False),
    ("down_proj", 4864, 896, False),
    ("lm_head", 896, 151936, False),
]

def test_parity() -> None:
    torch.manual_seed(42)
    device = torch.device("cuda")
    dtype = torch.float16

    for name, K, N, has_bias in QWEN_SHAPES:
        weight = torch.randn((N, K), device=device, dtype=dtype) * 0.02
        bias = torch.randn((N,), device=device, dtype=dtype) * 0.02 if has_bias else None

        max_diff_overall = 0.0
        for M in range(2, 17):
            x = torch.randn((M, 1, K), device=device, dtype=dtype)
            ref = F.linear(x, weight, bias)
            out = skinny_linear(x, weight, bias)

            assert out.shape == ref.shape, f"{name} M={M}: shape {out.shape} != {ref.shape}"
            assert out.dtype == torch.float16
            assert torch.isfinite(out).all(), f"{name} M={M}: non-finite values"

            diff = (out - ref).abs().max().item()
            max_diff_overall = max(max_diff_overall, diff)
            # FP16 tolerance accounts for slightly different FP32 reduction order
            assert diff < 0.05, f"{name} M={M}: max_diff={diff:.5f} >= 0.05"

        print(f"[PASS] {name:<22} (K={K:<4}, N={N:<6}, bias={str(has_bias):<5}) | M=2..16 max_diff={max_diff_overall:.5f}")


def _bench_op(fn, iters: int = 200, warmup: int = 30) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1000.0 / iters

def benchmark_shapes() -> None:
    device = torch.device("cuda")
    dtype = torch.float16
    print("\n--- Per-Layer Microbenchmark: cuBLAS (F.linear) vs Skinny-M (sm_75) ---")
    print(f"{'Projection':<22} {'M':>3} | {'cuBLAS ms':>10} {'Skinny ms':>10} {'Speedup':>8} | {'Skinny GB/s':>11}")
    print("-" * 76)

    for name, K, N, has_bias in QWEN_SHAPES:
        weight = torch.randn((N, K), device=device, dtype=dtype) * 0.02
        bias = torch.randn((N,), device=device, dtype=dtype) * 0.02 if has_bias else None
        bytes_moved = (N * K * 2) + (16 * K * 2)  # dominated by weight read

        for M in (2, 4, 8, 16):
            x = torch.randn((M, K), device=device, dtype=dtype)
            cublas_ms = _bench_op(lambda: F.linear(x, weight, bias))
            skinny_ms = _bench_op(lambda: skinny_linear(x, weight, bias))
            speedup = cublas_ms / skinny_ms
            gb_s = (weight.numel() * 2) / (skinny_ms * 1e-3) / 1e9
            print(f"{name:<22} {M:>3} | {cublas_ms:>10.3f} {skinny_ms:>10.3f} {speedup:>7.2f}x | {gb_s:>10.1f}")


if __name__ == "__main__":
    print("Compiling/loading skinny_gemm_ext for sm_75...")
    warmup_extension()
    test_parity()
    benchmark_shapes()