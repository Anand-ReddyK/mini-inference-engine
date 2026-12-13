"""Side-by-side comparison runner: old cuBLAS GEMM (F.linear) vs. Skinny-M CUDA kernel."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

from engine.paged_kv_cache import PagedKVCache
from kernels.linear import set_skinny_gemm_enabled
from kernels.skinny_gemm import warmup_extension
from models.qwen2 import QwenModel
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights
from runners.paged_generate import (
    DEFAULT_PROMPTS,
    PagedBatchReport,
    _decode_step_flops,
    _gpu_theoretical_peaks,
    generate_paged_batch,
)


def _measure_batch_step(
    model: QwenModel,
    paged_cache: PagedKVCache,
    bsz: int,
    seq_len: int,
    iters: int,
    use_skinny: bool,
) -> tuple[float, float, float, float, float]:
    """Return (step_ms, per_seq_tok_s, agg_tok_s, eff_bw_gbs, peak_mib) for one GEMM mode."""
    set_skinny_gemm_enabled(use_skinny)
    bm = paged_cache.block_manager
    seq_ids = list(range(bsz))
    for sid in seq_ids:
        bm.allocate_sequence(sid, seq_len)

    block_tables, context_lens = bm.build_block_tables(seq_ids, device=model.device)
    positions = torch.full((bsz,), seq_len - 1, device=model.device, dtype=torch.long)
    next_tokens = torch.ones((bsz, 1), device=model.device, dtype=torch.long)

    for _ in range(2):
        _ = model.decode_step_paged(next_tokens, positions, paged_cache, block_tables, context_lens)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for _ in range(iters):
        _ = model.decode_step_paged(next_tokens, positions, paged_cache, block_tables, context_lens)
    end_ev.record()
    end_ev.synchronize()

    step_ms = start_ev.elapsed_time(end_ev) / iters
    step_s = step_ms / 1000.0
    per_seq_tok_s = 1000.0 / step_ms
    agg_tok_s = (bsz * 1000.0) / step_ms
    _, weight_bytes = _decode_step_flops(model, bsz, seq_len)
    eff_bw_gbs = (weight_bytes / step_s) / 1e9
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

    for sid in seq_ids:
        bm.free_sequence(sid)

    return step_ms, per_seq_tok_s, agg_tok_s, eff_bw_gbs, peak_mib


def compare_batch_scaling(
    model: QwenModel,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 12, 16, 32, 64),
    seq_len: int = 128,
    iters: int = 10,
    num_blocks: int | None = None,
) -> None:
    """Compare old cuBLAS GEMM vs. Skinny-M CUDA decode latency and tok/s across batch sizes."""
    max_batch = max(batch_sizes)
    blocks_per_seq = (seq_len + 15) // 16
    needed_blocks = (max_batch * blocks_per_seq) + 4
    pool_blocks = needed_blocks if num_blocks is None else max(num_blocks, needed_blocks)

    paged_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=pool_blocks
    )
    paged_cache.pool.zero_()

    gpu_name, fp16_tflops, fp32_tflops, mem_gb_s, sms, boost_ghz = _gpu_theoretical_peaks(model.device)
    print(
        f"\nGPU Peak ({gpu_name}, {sms} SMs @ {boost_ghz:.2f} GHz): "
        f"FP16={fp16_tflops:.2f} TFLOP/s | FP32={fp32_tflops:.2f} TFLOP/s | MemBW={mem_gb_s:.1f} GB/s"
    )
    print(
        f"Side-by-Side Batch Scaling: Old cuBLAS (F.linear) vs. Skinny-M CUDA (2 <= M <= 16) "
        f"[seq_len={seq_len}, iters={iters}]"
    )
    print(
        f"{'Batch':>5s} | {'cuBLAS ms':>10s} {'(agg tok/s)':>12s} | "
        f"{'Skinny ms':>10s} {'(agg tok/s)':>12s} | "
        f"{'Per-Seq tok/s (Old->New)':>24s} | {'Speedup':>8s} | {'Skinny BW':>9s}"
    )
    print("-" * 106)

    for bsz in batch_sizes:
        if bsz * blocks_per_seq > paged_cache.num_blocks:
            print(f"{bsz:5d} | skipped (needs {bsz * blocks_per_seq} blocks, pool has {paged_cache.num_blocks})")
            break

        old_ms, old_seq_tps, old_agg_tps, _, _ = _measure_batch_step(
            model, paged_cache, bsz, seq_len, iters, use_skinny=False
        )
        new_ms, new_seq_tps, new_agg_tps, new_bw, _ = _measure_batch_step(
            model, paged_cache, bsz, seq_len, iters, use_skinny=True
        )
        speedup = old_ms / new_ms
        per_seq_str = f"{old_seq_tps:6.2f} -> {new_seq_tps:6.2f}"
        print(
            f"{bsz:5d} | {old_ms:8.2f}ms {old_agg_tps:10.2f}/s | "
            f"{new_ms:8.2f}ms {new_agg_tps:10.2f}/s | "
            f"{per_seq_str:>24s} | {speedup:7.2f}x | {new_bw:6.1f} GB/s"
        )

    set_skinny_gemm_enabled(True)


def _summarize_report(report: PagedBatchReport) -> tuple[int, float, float, float]:
    """Return (decode_tokens, decode_ms, mean_step_ms, agg_tok_s) from a PagedBatchReport."""
    decode_tokens = sum(max(0, len(r.generated_ids) - 1) for r in report.results)
    decode_ms = sum(report.decode_step_times_ms)
    mean_step_ms = (
        decode_ms / len(report.decode_step_times_ms) if report.decode_step_times_ms else 0.0
    )
    agg_tok_s = (decode_tokens * 1000.0 / decode_ms) if decode_ms > 0 else 0.0
    return decode_tokens, decode_ms, mean_step_ms, agg_tok_s


def compare_generation(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 128,
    num_blocks: int | None = None,
) -> None:
    """Run generate_paged_batch() back-to-back with cuBLAS vs. Skinny-M and print tok/s delta."""
    paged_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=num_blocks
    )

    set_skinny_gemm_enabled(False)
    old_report = generate_paged_batch(
        model, tokenizer, paged_cache, prompts=prompts, max_new_tokens=max_new_tokens, warmup=True
    )
    old_toks, old_dec_ms, old_step_ms, old_tps = _summarize_report(old_report)

    set_skinny_gemm_enabled(True)
    new_report = generate_paged_batch(
        model, tokenizer, paged_cache, prompts=prompts, max_new_tokens=max_new_tokens, warmup=True
    )
    new_toks, new_dec_ms, new_step_ms, new_tps = _summarize_report(new_report)

    speedup = (new_tps / old_tps) if old_tps > 0 else 0.0
    tps_gain_pct = ((new_tps - old_tps) / old_tps * 100.0) if old_tps > 0 else 0.0
    n_seq = len(prompts)

    print(f"\nEnd-to-End Multi-Sequence Generation Comparison (B={n_seq}, max_new_tokens={max_new_tokens})")
    print("-" * 92)
    print(
        f"  Old cuBLAS (F.linear): prefill={old_report.prefill_ms:6.2f} ms | "
        f"decode={old_dec_ms:7.2f} ms ({old_toks} toks, mean step={old_step_ms:6.2f} ms) | "
        f"agg={old_tps:6.2f} tok/s | leaked={old_report.leaked_blocks}"
    )
    print(
        f"  New Skinny-M (sm_75) : prefill={new_report.prefill_ms:6.2f} ms | "
        f"decode={new_dec_ms:7.2f} ms ({new_toks} toks, mean step={new_step_ms:6.2f} ms) | "
        f"agg={new_tps:6.2f} tok/s | leaked={new_report.leaked_blocks}"
    )
    print(
        f"  Result               : {old_tps:.2f} -> {new_tps:.2f} agg tok/s "
        f"({speedup:.2f}x faster, +{tps_gain_pct:.1f}%)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare old cuBLAS GEMM vs. Skinny-M CUDA kernel.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--num-blocks", type=int, default=None)
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--gen-batch", type=int, default=4, help="Number of concurrent prompts for generation compare.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--skip-gen", action="store_true")
    args = parser.parse_args()

    warmup_extension()
    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    if not args.skip_sweep:
        batches = tuple(args.batch_sizes) if args.batch_sizes is not None else (1, 2, 4, 8, 12, 16, 32, 64)
        compare_batch_scaling(
            model,
            batch_sizes=batches,
            seq_len=args.seq_len,
            iters=args.iters,
            num_blocks=args.num_blocks,
        )

    if not args.skip_gen:
        base_prompts = args.prompts if args.prompts is not None else DEFAULT_PROMPTS
        prompts = [base_prompts[i % len(base_prompts)] for i in range(args.gen_batch)]
        compare_generation(
            model,
            tokenizer,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            num_blocks=args.num_blocks,
        )


if __name__ == "__main__":
    main()
