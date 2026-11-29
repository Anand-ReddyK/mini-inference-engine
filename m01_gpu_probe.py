"""Milestone 1: Environment Setup & GPU/PCIe Baseline Probe.

Session 1 implements `--section env`:
- Python, PyTorch, driver, and `nvcc` visibility
- Turing `sm_75` architecture & FP16 vs BF16 support
- Real allocatable VRAM via `torch.cuda.mem_get_info()`
- FP16 matmul sanity check

Sessions 2 and 3 will extend this file with `--section memory` and `--section pcie`.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import os
import shutil
import subprocess
import sys

def _find_nvcc() -> str | None:
    """Locate `nvcc` on PATH or in standard `/usr/local/cuda*` directories."""
    on_path = shutil.which("nvcc")
    if on_path:
        return on_path
    for candidate in (
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.9/bin/nvcc",
        "/usr/local/cuda-12/bin/nvcc",
    ):
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return None


def _query_driver_version() -> str:
    """Query the installed NVIDIA driver version via `nvidia-smi`."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out.splitlines()[0] if out else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unavailable"

@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    label: str
    num_layers: int
    num_attention_heads: int
    num_kv_heads: int
    head_dim: int
    approx_weights_mib: float
    kv_dtype_bytes: int = 2 # FP16 KV cache = 2 bytes/element


_QWEN_PRESETS: tuple[tuple[ModelSpec, str], ...] = (
    (
        ModelSpec(
            model_id="Qwen/Qwen2.5-0.5B-Instruct",
            label="Qwen2.5-0.5B (FP16 weights, M2-M7)",
            num_layers=24,
            num_attention_heads=14,
            num_kv_heads=2,
            head_dim=64,
            approx_weights_mib=950.0,
        ),
        "preset",
    ),
    (
        ModelSpec(
            model_id="Qwen/Qwen2.5-1.5B-Instruct",
            label="Qwen2.5-1.5B (INT4 weights preview, M8)",
            num_layers=28,
            num_attention_heads=12,
            num_kv_heads=2,
            head_dim=128,
            approx_weights_mib=1000.0,
        ),
        "preset",
    ),
)

def _resolve_model_spec(fallback: ModelSpec) -> tuple[ModelSpec, str]:
    """Read architecture dims from local HF cache if present, else use verified present."""
    try:
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(fallback.model_id, local_files_only=True)
        head_dim = getattr(cfg, "head_dim", None) or (
            cfg.hidden_size // cfg.num_attention_heads
        )
        return (
            ModelSpec(
                model_id=fallback.model_id,
                label=fallback.label,
                num_layers=int(cfg.num_hidden_layers),
                num_attention_heads=int(cfg.num_attention_heads),
                num_kv_heads=int(cfg.num_key_value_heads),
                head_dim=int(head_dim),
                approx_weights_mib=fallback.approx_weights_mib,
                kv_dtype_bytes=fallback.kv_dtype_bytes,
            ),
            "hf-cache",
        )
    except Exception as e:
        # print(f"Failed to read local HF cache ({e}); falling back to preset")
        return fallback, "preset"


def _print_kv_budget(
        free_mib: float,
        spec: ModelSpec,
        source: str,
        block_size: int = 16,
        activation_reserve_mib: float = 256.0,
    ) -> None:
    """Compute and print KV cache capacity for a model given current free VRAM."""
    kv_bytes_per_tok = (
        2 * spec.num_layers * spec.num_kv_heads * spec.head_dim * spec.kv_dtype_bytes
    )
    kv_bytes_per_block = kv_bytes_per_tok * block_size
    gqa_ratio = spec.num_attention_heads // spec.num_kv_heads

    kv_budget_mib = max(0.0, free_mib - spec.approx_weights_mib - activation_reserve_mib)
    kv_budget_bytes = int(kv_budget_mib * 1024 * 1024)
    max_blocks = kv_budget_bytes // kv_bytes_per_block
    max_tokens = max_blocks * block_size

    print(f"\n  [{spec.label}] (dims from {source})")
    print(
        f"    Arch              : {spec.num_layers}L, {spec.num_attention_heads}Q / "
        f"{spec.num_kv_heads}KV heads ({gqa_ratio}:1 GQA), head_dim={spec.head_dim}"
    )
    print(
        f"    KV footprint      : {kv_bytes_per_tok:,} B/tok "
        f"({kv_bytes_per_tok / 1024:.1f} KiB/tok) | "
        f"{kv_bytes_per_block / 1024:.1f} KiB/block ({block_size} tok)"
    )
    print(
        f"    VRAM budget       : {free_mib:.1f} free - {spec.approx_weights_mib:.0f} weights "
        f"- {activation_reserve_mib:.0f} reserve = {kv_budget_mib:.1f} MiB for KV"
    )
    print(
        f"    KV pool capacity  : {max_blocks:,} blocks ({max_tokens:,} concurrent tokens)"
    )



def run_env_section() -> None:
    """Verify CUDA visibility, `sm_75` architecture, real VRAM headroom, and FP16 execution."""
    import torch

    print("=== [1] Python & CUDA Environment ===")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {sys.version.split()[0]}")
    print(f"PyTorch version   : {torch.__version__}")
    print(f"PyTorch CUDA ver  : {torch.version.cuda}")
    print(f"NVIDIA driver ver : {_query_driver_version()}")

    nvcc_path = _find_nvcc()
    if nvcc_path:
        print(f"CUDA compiler     : {nvcc_path}")
    else:
        cuda_dir = "/usr/local/cuda-12.9" if os.path.isdir("/usr/local/cuda-12.9") else "none"
        print(
            f"CUDA compiler     : nvcc NOT found (toolkit dir={cuda_dir}; "
            "needed later for Milestone 9 custom CUDA kernels)"
        )
    
    if not torch.cuda.is_available():
        raise RuntimeError(
            "torch.cuda.is_available() is False. "
            "Check NVIDIA driver and CUDA PyTorch wheel installation."
        )
    
    device_idx = 0
    props = torch.cuda.get_device_properties(device_idx)
    sm_arch = f"sm_{props.major}{props.minor}"
    native_bf16 = (props.major, props.minor) >= (8, 0)

    print("\n=== [2] GPU Architecture & Precision Support ===")
    print(f"Device [{device_idx}]        : {props.name}")
    print(f"Compute capability: {props.major}.{props.minor} ({sm_arch})")
    print(f"SM count          : {props.multi_processor_count}")
    print(
        f"Native FP16       : {props.major >= 7} "
        "(Turing sm_75: 2x FP16 rate; GTX 1650S TU116 has FP16 cores, no Tensor Cores)"
    )
    print(
        f"Native BF16       : {native_bf16} "
        "(requires Ampere sm_80+; GTX 1650 SUPER uses FP16)"
    )

    free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
    mib = 1024 * 1024
    free_mib = free_bytes / mib
    total_mib = total_bytes / mib
    used_mib = total_mib - free_mib

    print("\n=== [3] Real VRAM Headroom (post-CUDA-context init) ===")
    print(f"Total VRAM        : {total_mib:8.1f} MiB ({total_bytes:,} bytes)")
    print(f"Occupied / Context: {used_mib:8.1f} MiB (resident workloads + CUDA context)")
    print(f"Free / Allocatable: {free_mib:8.1f} MiB ({free_bytes:,} bytes)")

    print("\n=== [4] FP16 Matmul Sanity Check ===")
    torch.manual_seed(0)
    n = 1024
    a_fp32 = torch.randn((n, n), device="cuda", dtype=torch.float32) * 0.05
    b_fp32 = torch.randn((n, n), device="cuda", dtype=torch.float32) * 0.05
    a_fp16 = a_fp32.to(torch.float16)
    b_fp16 = b_fp32.to(torch.float16)

    ref = a_fp32 @ b_fp32
    out = a_fp16 @ b_fp16
    torch.cuda.synchronize()

    if not torch.isfinite(out).all():
        raise RuntimeError("FP16 matmul produced NaN/Inf on GPU")
    
    max_abs_err = (out.float() - ref).abs().max().item()
    mean_abs_err = (out.float() - ref).abs().mean().item()

    print(f"Matmul shape      : ({n}, {n}) @ ({n}, {n}) in {out.dtype}")
    print(f"Finite check      : PASS")
    print(f"Max |FP16 - FP32| : {max_abs_err:.6f}")
    print(f"Mean|FP16 - FP32| : {mean_abs_err:.6f}")

def _benchmark_d2d_bandwidth(
        size_mib: int = 256,
        warmup: int = 5,
        iters: int = 20,
    ) -> tuple[float, float]:
    """Measure sustained GDDR6 Device-to-Device copy bandwidth (GB/s)."""
    import torch
    
    num_bytes = size_mib * 1024 * 1024
    # Allocate raw uint8 buffers so element count == byte count cleanly.
    src = torch.empty(num_bytes, device="cuda", dtype=torch.uint8)
    dst = torch.empty(num_bytes, device="cuda", dtype=torch.uint8)
    src.fill_(1)

    for _ in range(warmup):
        dst.copy_(src)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    end.synchronize()

    avg_ms = start.elapsed_time(end) / iters
    # D2D copy reads `num_bytes` from src AND writes `num_bytes` to dst across GDDR6.
    bytes_moved_per_iter = 2 * num_bytes
    bw_gb_s = (bytes_moved_per_iter / 1e9) / (avg_ms / 1e3)
    return avg_ms, bw_gb_s


def _query_pcie_link() -> tuple[int, int, float]:
    """Return (max_gen, max_width, theoretical_unidirectional_gb_s) via nvidia-smi."""
    # Per-lane effective unidirectional payload rates (GB/s, accounting for 8b/10b or 128b/130b):
    gen_per_lane_gb_s = {
        1: 0.250,           # 2.5 GT/s * 8/10 / 8
        2: 0.500,           # 5.0 GT/s * 8/10 / 8
        3: 8.0 * (128 / 130) / 8,   # ~0.9846 GB/s
        4: 16.0 * (128 / 130) / 8,  # ~1.9692 GB/s
        5: 32.0 * (128 / 130) / 8,  # ~3.9385 GB/s
    }
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=pcie.link.gen.max,pcie.link.width.max",
                "--format=csv,noheader",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        gen_str, width_str = [part.strip() for part in out.splitlines()[0].split(",")]
        gen, width = int(gen_str), int(width_str)
        peak = gen_per_lane_gb_s.get(gen, 0.0) * width
        return gen, width, peak
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0, 0, 0.0

def _benchmark_pcie_copy(
        src,
        dst,
        stream,
        warmup: int = 5,
        iters: int = 20,
    ) -> tuple[float, float]:
    """Time unidirectional Host<->Device transfer on `stream`, returning (avg_ms, GB/s)."""
    import torch

    num_bytes = src.numel() * src.element_size()
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            dst.copy_(src, non_blocking=True)
        stream.synchronize()

        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record(stream)
        for _ in range(iters):
            dst.copy_(src, non_blocking=True)
        end.record(stream)
        end.synchronize()
    
    avg_ms = start.elapsed_time(end) / iters
    bw_gb_s = (num_bytes / 1e9) / (avg_ms / 1e3)
    return avg_ms, bw_gb_s



def run_memory_section() -> None:
    """Compute Qwen2.5 KV pool capacity from free VRAM and benchmark GDDR6 D2D bandwidth."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for `--section memory`.")

    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    mib = 1024 * 1024
    free_mib = free_bytes / mib
    total_mib = total_bytes / mib

    print("\n=== [5] VRAM Budget & Qwen2.5 KV Cache Capacity ===")
    print(
        f"Current GPU headroom : {free_mib:.1f} MiB free / {total_mib:.1f} MiB CUDA-visible"
    )
    for preset, _ in _QWEN_PRESETS:
        spec, src = _resolve_model_spec(preset)
        _print_kv_budget(free_mib=free_mib, spec=spec, source=src)

    print("\n=== [6] GDDR6 Device-to-Device (D2D) Bandwidth Baseline ===")
    theoretical_peak_gb_s = 192.0  # GTX 1650 SUPER: 128-bit bus @ 12 Gbps GDDR6
    avg_ms, d2d_gb_s = _benchmark_d2d_bandwidth(size_mib=256, warmup=5, iters=20)
    efficiency_pct = (d2d_gb_s / theoretical_peak_gb_s) * 100.0

    # Ideal batch=1 decode reads all FP16 weights (~950 MiB = 0.996 GB) once per token
    qwen_05b_weight_gb = (950.0 * 1024 * 1024) / 1e9
    decode_ceiling_tok_s = d2d_gb_s / qwen_05b_weight_gb

    print(f"Buffer size           : 256 MiB (512 MiB GDDR6 read+write per copy)")
    print(f"Avg copy time         : {avg_ms:.3f} ms")
    print(f"Measured D2D BW       : {d2d_gb_s:.2f} GB/s")
    print(
        f"Theoretical peak      : {theoretical_peak_gb_s:.1f} GB/s "
        f"({efficiency_pct:.1f}% achieved)"
    )
    print(
        f"Decode BW ceiling     : ~{decode_ceiling_tok_s:.1f} tok/s "
        "(Qwen2.5-0.5B FP16 weights-only @ batch=1)"
    )

def run_pcie_section() -> None:
    """Benchmark pageable vs. pinned Host<->Device PCIe bandwidth and KV swap latency."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for `--section pcie`.")
    
    gen, width, peak_gb_s = _query_pcie_link()
    copy_stream = torch.cuda.Stream()
    
    sizes = (
        ("192 KiB (1 KV block)", 192 * 1024),
        ("3 MiB (16 KV blocks)", 3 * 1024 * 1024),
        ("64 MiB (bulk batch)", 64 * 1024 * 1024),
    )

    print("\n=== [7] Host<->Device PCIe Bandwidth (Pageable vs. Pinned) ===")
    if gen > 0:
        print(
            f"PCIe max link         : Gen {gen} x{width} "
            f"(theoretical unidirectional peak: {peak_gb_s:.2f} GB/s)"
        )
    
    print(
        f"\n{'Size':<22} | {'Mem Type':<8} | {'H2D ms':>8} | {'H2D GB/s':>9} | "
        f"{'D2H ms':>8} | {'D2H GB/s':>9}"
    )
    print("-" * 79)

    pinned_results: dict[int, tuple[float, float, float, float]] = {}

    for label, num_bytes in sizes:
        gpu_buf = torch.empty(num_bytes, device="cuda", dtype=torch.uint8)
        gpu_buf.fill_(1)

        for mem_type, is_pinned in (("pageable", False), ("pinned", True)):
            cpu_buf = torch.empty(
                num_bytes, device="cpu", dtype=torch.uint8, pin_memory=is_pinned
            )
            cpu_buf.fill_(1)

            h2d_ms, h2d_gb_s = _benchmark_pcie_copy(cpu_buf, gpu_buf, copy_stream)
            d2h_ms, d2h_gb_s = _benchmark_pcie_copy(gpu_buf, cpu_buf, copy_stream)

            print(
                f"{label:<22} | {mem_type:<8} | {h2d_ms:8.3f} | {h2d_gb_s:9.2f} | "
                f"{d2h_ms:8.3f} | {d2h_gb_s:9.2f}"
            )
            if is_pinned:
                pinned_results[num_bytes] = (h2d_ms, h2d_gb_s, d2h_ms, d2h_gb_s)
            
            del cpu_buf
        del gpu_buf
    
    # Preview Milestone 5 KV block swap latency (192 KiB = 1 Qwen2.5-0.5B 16-token block)
    block_bytes = 192 * 1024
    bulk_bytes = 64 * 1024 * 1024
    single_h2d_ms, _, single_d2h_ms, _ = pinned_results[block_bytes]
    _, bulk_h2d_gb_s, _, bulk_d2h_gb_s = pinned_results[bulk_bytes]

    amortized_h2d_ms = ((block_bytes / 1e9) / bulk_h2d_gb_s) * 1e3
    amortized_d2h_ms = ((block_bytes / 1e9) / bulk_d2h_gb_s) * 1e3

    print("\n=== [8] Milestone 5 KV Swap Preview (Qwen2.5-0.5B: 192 KiB/block) ===")
    if peak_gb_s > 0:
        print(
            f"Sustained pinned peak : H2D {bulk_h2d_gb_s:.2f} GB/s "
            f"({bulk_h2d_gb_s / peak_gb_s * 100:.1f}%), "
            f"D2H {bulk_d2h_gb_s:.2f} GB/s ({bulk_d2h_gb_s / peak_gb_s * 100:.1f}%)"
        )
    print(
        f"1-block unbatched     : swap_in (H2D) = {single_h2d_ms:.3f} ms | "
        f"swap_out (D2H) = {single_d2h_ms:.3f} ms"
    )
    print(
        f"1-block batched rate  : swap_in (H2D) = {amortized_h2d_ms:.3f} ms | "
        f"swap_out (D2H) = {amortized_d2h_ms:.3f} ms (at 64 MiB sustained BW)"
    )


    


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Milestone 1: Environment Setup & GPU/PCIe Baseline Probe"
    )
    parser.add_argument(
        "--section",
        choices=("env", "memory", "pcie", "all"),
        default="all",
        help="Which baseline probe section to run (default: all).",
    )
    return parser.parse_args()

def main() -> None:
    args = parse_args()
    if args.section in ("env", "all"):
        run_env_section()
        
    if args.section in ("memory", "all"):
        run_memory_section()
    
    if args.section in ("pcie", "all"):
        run_pcie_section()

if __name__ == "__main__":
    main()