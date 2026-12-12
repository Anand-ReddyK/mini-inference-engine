"""Multi-sequence paged KV runner and contiguous vs. paged benchmark."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from engine.kv_cache import ContiguousKVCache
from engine.paged_kv_cache import PagedKVCache
from engine.sampler import sample_next_token
from models.qwen2 import QwenModel
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights
from runners.naive_generate import _stop_token_ids

DEFAULT_PROMPTS = [
    # "What is 2+2? Answer with just the number.",
    # "Name the four seasons in one short sentence.",
    "Explain in 3 sentences why GPUs excel at matrix multiplication.",
    "List 4 key differences between CPU and GPU architectures with brief explanations.",
]


@dataclass
class PagedSequenceResult:
    """Completed sequence telemetry and generated text."""
    seq_id: int
    prompt: str
    prompt_tokens: int
    generated_ids: list[int]
    text: str
    final_block_table: list[int]
    finish_reason: str


@dataclass
class PagedBatchReport:
    """Aggregate pool utilization, fragmentation, and timing stats for a paged batch."""

    results: list[PagedSequenceResult]
    pool_num_blocks: int
    pool_bytes: int
    prefill_ms: float
    decode_step_times_ms: list[float]
    peak_allocated_blocks: int
    peak_live_tokens: int
    peak_allocated_slots: int
    peak_internal_frag_pct: float
    peak_vram_mib: float
    leaked_blocks: int

@dataclass
class _ActiveSequence:
    seq_id: int
    prompt: str
    prompt_tokens: int
    generated_ids: list[int] = field(default_factory=list)
    last_token: int = 0


def _warmup_paged_path(model: QwenModel, paged_cache: PagedKVCache) -> None:
    """Warm up paged prefill and decode kernels outside timed runs."""
    bm = paged_cache.block_manager
    warmup_seq_id = -1
    bm.allocate_sequence(warmup_seq_id, num_tokens=8)
    warmup_ids = torch.ones((1, 8), device=model.device, dtype=torch.long)
    _ = model.prefill_paged(warmup_ids, paged_cache, seq_id=warmup_seq_id)

    pos, _ = bm.append_slots(warmup_seq_id, num_new_tokens=1)
    bt, ctx = bm.build_block_tables([warmup_seq_id], device=model.device)
    _ = model.decode_step_paged(
        warmup_ids[:, :1],
        positions=torch.tensor([pos], device=model.device, dtype=torch.long),
        paged_cache=paged_cache,
        block_tables=bt,
        context_lens=ctx
    )
    torch.cuda.synchronize()
    bm.free_sequence(warmup_seq_id)

def _record_peak_stats(
    bm_stats: dict[str, float | int],
    peak_blocks: int,
    peak_live: int,
    peak_slots: int,
    peak_frag_pct: float,
) -> tuple[int, int, int, float]:
    alloc_blocks = int(bm_stats["allocated_blocks"])
    if alloc_blocks > peak_blocks:
        return (
            alloc_blocks,
            int(bm_stats["live_tokens"]),
            int(bm_stats["allocated_slots"]),
            float(bm_stats["internal_frag_pct"]),
        )
    return peak_blocks, peak_live, peak_slots, peak_frag_pct

def generate_paged_batch(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    paged_cache: PagedKVCache,
    prompts: list[str],
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_k: int = 0,
    warmup: bool = True,
) -> PagedBatchReport:
    """Prefill mixed-length prompts into a shared PagedKVCache and decode with immediate EOS reclamation."""
    if warmup:
        _warmup_paged_path(model, paged_cache)
    
    bm = paged_cache.block_manager
    stop_ids = _stop_token_ids(tokenizer)
    torch.cuda.reset_peak_memory_stats()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    active: list[_ActiveSequence] = []
    finished: dict[int, PagedSequenceResult] = {}

    peak_blocks = 0
    peak_live = 0
    peak_slots = 0
    peak_frag_pct = 0.0

    # 1. Prefill each prompt into dynamically allocated 16-token blocks.
    torch.cuda.synchronize()
    start_ev.record()
    for seq_id, prompt in enumerate(prompts):
        chat_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(chat_text, add_special_tokens=False)
        bm.allocate_sequence(seq_id=seq_id, num_tokens=len(prompt_ids))

        input_ids = torch.tensor([prompt_ids], device=model.device, dtype=torch.long)
        logits = model.prefill_paged(input_ids, paged_cache, seq_id=seq_id)
        first_tok = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)

        peak_blocks, peak_live, peak_slots, peak_frag_pct = _record_peak_stats(
            bm.fragmentation_stats(), peak_blocks, peak_live, peak_slots, peak_frag_pct
        )

        if max_new_tokens <= 0 or first_tok in stop_ids:
            seq_blocks = list(bm.get_sequence(seq_id).block_table)
            bm.free_sequence(seq_id)
            finished[seq_id] = PagedSequenceResult(
                seq_id=seq_id,
                prompt=prompt,
                prompt_tokens=len(prompt_ids),
                generated_ids=[],
                text="",
                final_block_table=seq_blocks,
                finish_reason="eos" if first_tok in stop_ids else "length",
            )
        elif max_new_tokens == 1:
            seq_blocks = list(bm.get_sequence(seq_id).block_table)
            bm.free_sequence(seq_id)
            finished[seq_id] = PagedSequenceResult(
                seq_id=seq_id,
                prompt=prompt,
                prompt_tokens=len(prompt_ids),
                generated_ids=[first_tok],
                text=tokenizer.decode([first_tok], skip_special_tokens=True),
                final_block_table=seq_blocks,
                finish_reason="length",
            )
        else:
            active.append(
                _ActiveSequence(
                    seq_id=seq_id,
                    prompt=prompt,
                    prompt_tokens=len(prompt_ids),
                    generated_ids=[first_tok],
                    last_token=first_tok,
                )
            )
    end_ev.record()
    end_ev.synchronize()
    prefill_ms = start_ev.elapsed_time(end_ev)

    # 2. Batched heterogeneous decode: step active sequences together, freeing blocks on EOS.
    decode_step_times_ms: list[float] = []
    for _ in range(1, max_new_tokens):
        if not active:
            break

        positions_list: list[int] = []
        next_tokens_list: list[list[int]] = []
        seq_ids: list[int] = []

        for active_seq in active:
            pos, _ = bm.append_slots(active_seq.seq_id, num_new_tokens=1)
            positions_list.append(pos)
            next_tokens_list.append([active_seq.last_token])
            seq_ids.append(active_seq.seq_id)
        
        peak_blocks, peak_live, peak_slots, peak_frag_pct = _record_peak_stats(
            bm.fragmentation_stats(), peak_blocks, peak_live, peak_slots, peak_frag_pct
        )

        block_tables, context_lens = bm.build_block_tables(seq_ids, device=model.device)
        positions = torch.tensor(positions_list, device=model.device, dtype=torch.long)
        next_token_ids = torch.tensor(next_tokens_list, device=model.device, dtype=torch.long)

        start_ev.record()
        logits = model.decode_step_paged(
            next_token_ids=next_token_ids,
            positions=positions,
            paged_cache=paged_cache,
            block_tables=block_tables,
            context_lens=context_lens,
        )
        end_ev.record()
        end_ev.synchronize()
        decode_step_times_ms.append(start_ev.elapsed_time(end_ev))

        still_active: list[_ActiveSequence] = []
        for idx, active_seq in enumerate(active):
            next_tok = sample_next_token(logits[idx, -1], temperature=temperature, top_k=top_k)
            if next_tok in stop_ids:
                seq_blocks = list(bm.get_sequence(active_seq.seq_id).block_table)
                bm.free_sequence(active_seq.seq_id)
                finished[active_seq.seq_id] = PagedSequenceResult(
                    seq_id=active_seq.seq_id,
                    prompt=active_seq.prompt,
                    prompt_tokens=active_seq.prompt_tokens,
                    generated_ids=active_seq.generated_ids,
                    text=tokenizer.decode(active_seq.generated_ids, skip_special_tokens=True),
                    final_block_table=seq_blocks,
                    finish_reason="eos",
                )
            else:
                active_seq.generated_ids.append(next_tok)
                active_seq.last_token = next_tok
                still_active.append(active_seq)
        active = still_active
    
    for active_seq in active:
        seq_blocks = list(bm.get_sequence(active_seq.seq_id).block_table)
        bm.free_sequence(active_seq.seq_id)
        finished[active_seq.seq_id] = PagedSequenceResult(
            seq_id=active_seq.seq_id,
            prompt=active_seq.prompt,
            prompt_tokens=active_seq.prompt_tokens,
            generated_ids=active_seq.generated_ids,
            text=tokenizer.decode(active_seq.generated_ids, skip_special_tokens=True),
            final_block_table=seq_blocks,
            finish_reason="length",
        )
    
    peak_vram_mib = torch.cuda.max_memory_allocated() / (1024**2)
    ordered_results = [finished[i] for i in range(len(prompts))]

    return PagedBatchReport(
        results=ordered_results,
        pool_num_blocks=paged_cache.num_blocks,
        pool_bytes=paged_cache.memory_bytes(),
        prefill_ms=prefill_ms,
        decode_step_times_ms=decode_step_times_ms,
        peak_allocated_blocks=peak_blocks,
        peak_live_tokens=peak_live,
        peak_allocated_slots=peak_slots,
        peak_internal_frag_pct=peak_frag_pct,
        peak_vram_mib=peak_vram_mib,
        leaked_blocks=bm.allocator.num_allocated_blocks,
    )


def print_batch_report(report: PagedBatchReport, block_size: int, bytes_per_block: int) -> None:
    """Print per-sequence block tables, generated replies, and pool fragmentation summary."""
    print(
        f"\n[Paged Batch Run: sequences={len(report.results)} | "
        f"pool={report.pool_num_blocks:,} blocks ({report.pool_bytes / (1024**2):.1f} MiB, "
        f"{bytes_per_block / 1024:.1f} KiB/block)]"
    )
    for res in report.results:
        total_toks = res.prompt_tokens + len(res.generated_ids)
        tail_waste = (len(res.final_block_table) * block_size) - total_toks
        print(
            f"\n  Seq {res.seq_id} ({res.finish_reason}) | prompt={res.prompt_tokens} + gen={len(res.generated_ids)} "
            f"= {total_toks} tok | blocks={len(res.final_block_table)} {res.final_block_table} "
            f"(tail waste={tail_waste} slots)"
        )
        print(f"    Prompt: {res.prompt}")
        print(f"    Reply : {res.text}")

    total_gen = sum(len(r.generated_ids) for r in report.results)
    decode_ms = sum(report.decode_step_times_ms)
    agg_tok_s = (total_gen / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0
    mean_step_ms = (decode_ms / len(report.decode_step_times_ms)) if report.decode_step_times_ms else 0.0
    peak_kv_mib = (report.peak_allocated_blocks * bytes_per_block) / (1024**2)

    print("\n--- Paged Batch Summary ---")
    print(f"  Prefill total     : {report.prefill_ms:.2f} ms ({len(report.results)} prompts)")
    print(
        f"  Decode aggregate  : {total_gen} tokens in {len(report.decode_step_times_ms)} steps | "
        f"{agg_tok_s:.2f} tok/s (mean step={mean_step_ms:.2f} ms)"
    )
    print(
        f"  Peak KV footprint : {report.peak_allocated_blocks} blocks ({peak_kv_mib:.2f} MiB) | "
        f"live={report.peak_live_tokens}/{report.peak_allocated_slots} slots | "
        f"internal frag={report.peak_internal_frag_pct:.2f}% "
        f"({report.peak_allocated_slots - report.peak_live_tokens} tail slots)"
    )
    print(f"  Peak VRAM alloc   : {report.peak_vram_mib:.1f} MiB | Leaked blocks: {report.leaked_blocks}")


def benchmark_contiguous_vs_paged(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    max_new_tokens: int = 128,
    max_seq_len: int = 2048,
    num_blocks: int | None = None,
) -> None:
    """Compare ContiguousKVCache (batch=N reservation) vs. shared-pool PagedKVCache."""
    n_seq = len(prompts)

    # 1. Measure ContiguousKVCache reservation & single-stream decode baseline before allocating PagedKVCache.
    kv_batch = ContiguousKVCache.from_config(model.config, batch_size=n_seq, max_seq_len=max_seq_len)
    contig_reserved_mib = kv_batch.memory_bytes() / (1024**2)
    contig_total_slots = n_seq * max_seq_len
    del kv_batch
    torch.cuda.empty_cache()

    kv_single = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=128)
    warm_ids = torch.ones((1, 42), device=model.device, dtype=torch.long)
    _ = model.prefill(warm_ids, kv_single)
    _ = model.decode_step(warm_ids[:, :1], start_pos=42, kv_cache=kv_single)
    torch.cuda.synchronize()

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    start_ev.record()
    for step in range(32):
        _ = model.decode_step(warm_ids[:, :1], start_pos=42 + step, kv_cache=kv_single)
    end_ev.record()
    end_ev.synchronize()
    contig_b1_tpot_ms = start_ev.elapsed_time(end_ev) / 32.0
    del kv_single
    torch.cuda.empty_cache()

    # 2. Run the mixed-length workload on a shared PagedKVCache pool.
    paged_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=num_blocks
    )
    report = generate_paged_batch(
        model, tokenizer, paged_cache, prompts=prompts, max_new_tokens=max_new_tokens
    )
    print_batch_report(report, paged_cache.block_size, paged_cache.bytes_per_block())

    # Contiguous requires reserving max_seq_len for every sequence simultaneously.
    total_live_tokens = sum(r.prompt_tokens + len(r.generated_ids) for r in report.results)
    contig_frag_pct = (1.0 - (total_live_tokens / contig_total_slots)) * 100.0
    paged_peak_mib = (report.peak_allocated_blocks * paged_cache.bytes_per_block()) / (1024**2)
    paged_saved_mib = contig_reserved_mib - paged_peak_mib
    decode_ms = sum(report.decode_step_times_ms)
    total_gen = sum(len(r.generated_ids) for r in report.results)
    paged_agg_tok_s = (total_gen / (decode_ms / 1000.0)) if decode_ms > 0 else 0.0

    print("\n--- Contiguous vs. Paged Comparison ---")
    print(
        f"  Contiguous (B={n_seq}, max_seq={max_seq_len}): reserved={contig_reserved_mib:.2f} MiB "
        f"({contig_total_slots:,} slots) | live={total_live_tokens:,} | internal frag={contig_frag_pct:.2f}%"
    )
    print(
        f"  Paged (16-tok blocks)        : peak={paged_peak_mib:.2f} MiB "
        f"({report.peak_allocated_blocks} blocks / {report.peak_allocated_slots} slots) | "
        f"peak internal frag={report.peak_internal_frag_pct:.2f}% | saved={paged_saved_mib:.2f} MiB "
        f"({contig_reserved_mib / max(paged_peak_mib, 1e-6):.1f}x less KV)"
    )
    print(
        f"  Throughput (B=1 vs B={n_seq} paged): Contig B=1={1000.0 / contig_b1_tpot_ms:.2f} tok/s "
        f"({contig_b1_tpot_ms:.2f} ms/tok) | Paged B<={n_seq} aggregate={paged_agg_tok_s:.2f} tok/s"
    )


def profile_paged_decode(
    model: QwenModel,
    seq_lengths: tuple[int, ...] = (33, 65, 129, 257, 513, 1025, 2049, 4097, 8193),
    iters: int = 10,
    compare_contiguous: bool = False,
    num_blocks: int | None = None,
) -> None:
    """Measure per-length fragmentation, latency overhead, and Peak VRAM across 33 -> 8193+ tokens."""
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    max_seq = max(seq_lengths) + 4
    next_tok = torch.ones((1, 1), device=model.device, dtype=torch.long)

    # Phase 1 (optional): Measure ContiguousKVCache BEFORE allocating PagedKVCache.
    contig_stats: dict[int, tuple[float, float, float, float, float] | None] = {}
    base_contig_mib = 0.0
    contig_buf_mib = 0.0
    if compare_contiguous:
        kv_contig = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=max_seq)
        contig_buf_mib = kv_contig.memory_bytes() / (1024**2)
        warm = torch.ones((1, 8), device=model.device, dtype=torch.long)
        _ = model.prefill(warm, kv_contig)
        _ = model.decode_step(next_tok, start_pos=8, kv_cache=kv_contig)
        torch.cuda.synchronize()
        base_contig_mib = torch.cuda.memory_allocated() / (1024**2)

        for seq_len in seq_lengths:
            prefix_ids = torch.ones((1, seq_len - 1), device=model.device, dtype=torch.long)
            try:
                _ = model.prefill(prefix_ids, kv_contig)
                _ = model.decode_step(next_tok, start_pos=seq_len - 1, kv_cache=kv_contig)
                torch.cuda.synchronize()

                torch.cuda.reset_peak_memory_stats()
                start_ev.record()
                for _ in range(iters):
                    _ = model.decode_step(next_tok, start_pos=seq_len - 1, kv_cache=kv_contig)
                end_ev.record()
                end_ev.synchronize()

                c_ms = start_ev.elapsed_time(end_ev) / iters
                c_tok_s = 1000.0 / c_ms
                c_peak = torch.cuda.max_memory_allocated() / (1024**2)
                c_act = c_peak - base_contig_mib
                c_frag = (1.0 - (seq_len / max_seq)) * 100.0
                contig_stats[seq_len] = (c_ms, c_tok_s, c_peak, c_act, c_frag)
            except torch.OutOfMemoryError:
                contig_stats[seq_len] = None
            finally:
                del prefix_ids
                torch.cuda.empty_cache()

        del kv_contig
        torch.cuda.empty_cache()
    
    # Phase 2: Allocate PagedKVCache (sized to fit max_seq + prefill activation headroom) and sweep.
    needed_blocks = ((max_seq + 15) // 16) + 4
    pool_blocks = needed_blocks if num_blocks is None else max(num_blocks, needed_blocks)
    paged_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=512.0, utilization=0.90, max_blocks=pool_blocks
    )
    _warmup_paged_path(model, paged_cache)
    bm = paged_cache.block_manager

    base_paged_mib = torch.cuda.memory_allocated() / (1024**2)
    pool_mib = paged_cache.memory_bytes() / (1024**2)

    print(
        f"\nPaged Decode Scaling Profile (iters={iters}, pool={paged_cache.num_blocks} blocks / "
        f"{pool_mib:.2f} MiB, block_size={paged_cache.block_size})"
    )
    if compare_contiguous:
        print(
            f"Baselines: contiguous(max_seq={max_seq}, buf={contig_buf_mib:.2f} MiB)={base_contig_mib:.1f} MiB | "
            f"paged={base_paged_mib:.1f} MiB"
        )
        print(
            f"{'SeqLen':>6s} | {'Contig ms (tok/s)':>20s} | {'Paged ms (tok/s)':>20s} | "
            f"{'Gather Δ':>15s} | {'Contig Frag%':>12s} | {'Paged KV (Frag%)':>22s} | "
            f"{'Contig Dec (+Act)':>17s} | {'Paged Dec (+Act)':>17s}"
        )
        print("-" * 149)
    else:
        print(
            f"{'SeqLen':>6s} | {'Paged ms (tok/s)':>20s} | {'Blocks':>6s} | "
            f"{'Paged KV (Waste)':>20s} | {'Frag %':>7s} | {'Prefill Peak (+Act)':>20s} | "
            f"{'Decode Peak (+Act)':>19s}"
        )
        print("-" * 116)
    

    for seq_len in seq_lengths:
        prefix_ids = torch.ones((1, seq_len - 1), device=model.device, dtype=torch.long)
        bm.allocate_sequence(seq_id=0, num_tokens=seq_len - 1)

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _ = model.prefill_paged(prefix_ids, paged_cache, seq_id=0)
        torch.cuda.synchronize()
        prefill_peak = torch.cuda.max_memory_allocated() / (1024**2)
        prefill_act = prefill_peak - base_paged_mib

        pos, _ = bm.append_slots(seq_id=0, num_new_tokens=1)
        bt, ctx = bm.build_block_tables([0], device=model.device)
        pos_tensor = torch.tensor([pos], device=model.device, dtype=torch.long)

        _ = model.decode_step_paged(next_tok, pos_tensor, paged_cache, bt, ctx)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start_ev.record()
        for _ in range(iters):
            _ = model.decode_step_paged(next_tok, pos_tensor, paged_cache, bt, ctx)
        end_ev.record()
        end_ev.synchronize()

        p_ms = start_ev.elapsed_time(end_ev) / iters
        p_tok_s = 1000.0 / p_ms
        p_peak = torch.cuda.max_memory_allocated() / (1024**2)
        p_act = p_peak - base_paged_mib

        stats = bm.fragmentation_stats()
        alloc_blocks = int(stats["allocated_blocks"])
        wasted_slots = int(stats["wasted_slots"])
        frag_pct = float(stats["internal_frag_pct"])
        paged_kv_mib = (alloc_blocks * paged_cache.bytes_per_block()) / (1024**2)

        bm.free_sequence(0)
        del prefix_ids

        p_perf = f"{p_ms:6.2f} ms ({p_tok_s:6.2f})"
        p_dec_mem = f"{p_peak:6.1f} (+{p_act:5.1f})"

        if compare_contiguous:
            c_stat = contig_stats[seq_len]
            if c_stat is None:
                c_perf = "OOM"
                delta_str = "N/A"
                c_frag_str = "N/A"
                c_mem_str = "OOM"
            else:
                c_ms, c_tok_s, c_peak, c_act, c_frag = c_stat
                diff_ms = p_ms - c_ms
                diff_pct = (diff_ms / c_ms) * 100.0
                c_perf = f"{c_ms:6.2f} ms ({c_tok_s:6.2f})"
                delta_str = f"{diff_ms:+5.2f}ms ({diff_pct:+5.1f}%)"
                c_frag_str = f"{c_frag:10.2f}%"
                c_mem_str = f"{c_peak:6.1f} (+{c_act:5.1f})"
            
            kv_str = f"{paged_kv_mib:6.2f} MiB ({frag_pct:5.2f}%)"
            print(
                f"{seq_len:6d} | {c_perf:>20s} | {p_perf:>20s} | {delta_str:>15s} | "
                f"{c_frag_str:>12s} | {kv_str:>22s} | {c_mem_str:>17s} | {p_dec_mem:>17s}"
            )
        else:
            kv_waste_str = f"{paged_kv_mib:6.2f} MiB ({wasted_slots:2d}t)"
            pre_mem = f"{prefill_peak:6.1f} (+{prefill_act:5.1f})"
            print(
                f"{seq_len:6d} | {p_perf:>20s} | {alloc_blocks:6d} | {kv_waste_str:>20s} | "
                f"{frag_pct:6.2f}% | {pre_mem:>20s} | {p_dec_mem:>19s}"
            )


def _decode_step_flops(model: QwenModel, batch_size: int, seq_len: int) -> tuple[int, int]:
    """Return (total_flops, linear_weight_bytes) for one paged decode step."""
    cfg = model.config
    q_dim = cfg.num_attention_heads * cfg.head_dim
    kv_dim = cfg.num_key_value_heads * cfg.head_dim
    layer_linear_params = (
        cfg.hidden_size * q_dim       # q_proj
        + cfg.hidden_size * kv_dim    # k_proj
        + cfg.hidden_size * kv_dim    # v_proj
        + q_dim * cfg.hidden_size     # o_proj
        + 3 * cfg.hidden_size * cfg.intermediate_size  # gate, up, down
    )
    total_linear_params = (cfg.num_hidden_layers * layer_linear_params) + (cfg.hidden_size * cfg.vocab_size)
    attn_flops_per_tok = cfg.num_hidden_layers * (4 * cfg.num_attention_heads * seq_len * cfg.head_dim)
    total_flops = batch_size * ((2 * total_linear_params) + attn_flops_per_tok)
    return total_flops, total_linear_params * 2


def _gpu_theoretical_peaks(device: torch.device) -> tuple[str, float, float, float, int, float]:
    """Return (name, fp16_tflops, fp32_tflops, mem_gb_s, sms, boost_ghz) for CUDA device."""
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    boost_ghz = props.clock_rate / 1e6
    # Turing (sm_75) has 64 FP32 cores/SM (2 FLOPs/FMA) and 2x native FP16 rate on CUDA cores.
    fp32_tflops = (sms * 64 * 2 * boost_ghz) / 1000.0
    fp16_tflops = fp32_tflops * (2.0 if (props.major, props.minor) >= (7, 0) else 1.0)
    mem_gb_s = (props.memory_clock_rate * 1e3 * 2.0 * (props.memory_bus_width / 8.0)) / 1e9
    return props.name, fp16_tflops, fp32_tflops, mem_gb_s, sms, boost_ghz


def profile_batch_scaling(
    model: QwenModel,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    seq_len: int = 128,
    iters: int = 10,
    num_blocks: int | None = None,
) -> None:
    """Measure per-sequence and aggregate decode throughput across batch sizes."""
    max_batch = max(batch_sizes)
    blocks_per_seq = (seq_len + 15) // 16
    needed_blocks = (max_batch * blocks_per_seq) + 4
    pool_blocks = needed_blocks if num_blocks is None else max(num_blocks, needed_blocks)

    paged_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=pool_blocks
    )
    paged_cache.pool.zero_()
    bm = paged_cache.block_manager

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)
    pool_mib = paged_cache.memory_bytes() / (1024**2)
    gpu_name, fp16_tflops, fp32_tflops, mem_gb_s, sms, boost_ghz = _gpu_theoretical_peaks(model.device)

    print(
        f"\nGPU Theoretical Peak ({gpu_name}, {sms} SMs @ {boost_ghz:.2f} GHz): "
        f"FP16={fp16_tflops:.2f} TFLOP/s (CUDA cores) | FP32={fp32_tflops:.2f} TFLOP/s | MemBW={mem_gb_s:.1f} GB/s"
    )
    print(
        f"Paged Batch Scaling Profile (seq_len={seq_len}, iters={iters}, "
        f"pool={paged_cache.num_blocks} blocks / {pool_mib:.2f} MiB)"
    )
    print(
        f"{'Batch':>5s} | {'Step ms':>9s} | {'Per-Seq tok/s':>13s} | "
        f"{'Batch Agg tok/s':>15s} | {'GFLOP/s':>8s} | {'FP16 Util':>9s} | {'Eff BW':>8s} | {'Peak VRAM':>10s}"
    )
    print("-" * 98)

    for bsz in batch_sizes:
        if bsz * blocks_per_seq > paged_cache.num_blocks:
            print(f"{bsz:5d} | skipped (needs {bsz * blocks_per_seq} blocks, pool has {paged_cache.num_blocks})")
            break
        seq_ids = list(range(bsz))
        for sid in seq_ids:
            bm.allocate_sequence(sid, seq_len)

        block_tables, context_lens = bm.build_block_tables(seq_ids, device=model.device)
        positions = torch.full((bsz,), seq_len - 1, device=model.device, dtype=torch.long)
        next_tokens = torch.ones((bsz, 1), device=model.device, dtype=torch.long)

        # Warmup at this exact batch size so cuBLAS selects/caches its kernel for M=bsz.
        for _ in range(2):
            _ = model.decode_step_paged(next_tokens, positions, paged_cache, block_tables, context_lens)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start_ev.record()
        for _ in range(iters):
            _ = model.decode_step_paged(next_tokens, positions, paged_cache, block_tables, context_lens)
        end_ev.record()
        end_ev.synchronize()

        step_ms = start_ev.elapsed_time(end_ev) / iters
        step_s = step_ms / 1000.0
        per_seq_tok_s = 1000.0 / step_ms
        agg_tok_s = (bsz * 1000.0) / step_ms
        step_flops, weight_bytes = _decode_step_flops(model, bsz, seq_len)
        gflops = (step_flops / step_s) / 1e9
        fp16_util_pct = (gflops / (fp16_tflops * 1000.0)) * 100.0
        eff_bw_gbs = (weight_bytes / step_s) / 1e9
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)

        for sid in seq_ids:
            bm.free_sequence(sid)

        print(
            f"{bsz:5d} | {step_ms:7.2f}ms | {per_seq_tok_s:13.2f} | "
            f"{agg_tok_s:15.2f} | {gflops:8.1f} | {fp16_util_pct:8.2f}% | {eff_bw_gbs:6.1f}GB | {peak_mib:8.1f} M"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-sequence paged KV runner and fragmentation profiler.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prompts", nargs="+", default=None, help="Custom prompts to run concurrently.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--num-blocks", type=int, default=None, help="Cap physical KV pool block count.")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--compare-contiguous", action="store_true", help="Compare ContiguousKVCache vs. PagedKVCache.")
    parser.add_argument("--profile-decode", action="store_true", help="Sweep sequence lengths for frag, latency, and VRAM.")
    parser.add_argument("--profile-batch", action="store_true", help="Sweep batch sizes for per-seq and aggregate throughput.")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None, help="Custom batch sizes for --profile-batch.")
    parser.add_argument("--seq-lengths", type=int, nargs="+", default=None, help="Custom sequence lengths for --profile-decode.")
    parser.add_argument("--iters", type=int, default=10, help="Decode iterations per sequence length in --profile-decode.")
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)
    prompts = args.prompts if args.prompts is not None else DEFAULT_PROMPTS

    if args.profile_batch:
        batches = tuple(args.batch_sizes) if args.batch_sizes is not None else (1, 2, 4, 8, 16, 32, 64, 80, 128, 150, 200)
        profile_batch_scaling(
            model,
            batch_sizes=batches,
            iters=args.iters,
            num_blocks=args.num_blocks,
        )
    elif args.profile_decode:
        lengths = tuple(args.seq_lengths) if args.seq_lengths is not None else (33, 65, 129, 257, 513, 1025, 2049, 4097, 8193)
        profile_paged_decode(
            model,
            seq_lengths=lengths,
            iters=args.iters,
            compare_contiguous=args.compare_contiguous,
            num_blocks=args.num_blocks,
        )
    elif args.compare_contiguous:
        benchmark_contiguous_vs_paged(
            model,
            tokenizer,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            num_blocks=args.num_blocks,
        )
    else:
        paged_cache = PagedKVCache.from_vram_headroom(
            model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=args.num_blocks
        )
        report = generate_paged_batch(
            model,
            tokenizer,
            paged_cache,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print_batch_report(report, paged_cache.block_size, paged_cache.bytes_per_block())


if __name__ == "__main__":
    main()