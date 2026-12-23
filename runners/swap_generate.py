"""Oversubscribed multi-sequence paged KV runner with CPU RAM preemption & swap telemetry."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from engine.block_manager import OutOfKVBlocksError
from engine.paged_kv_cache import PagedKVCache
from engine.preemption import PreemptionManager, PreemptionStats
from engine.sampler import sample_next_token
from engine.swap_manager import SwapManager, SwapStats
from models.qwen2 import QwenModel
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights
from runners.naive_generate import _stop_token_ids
from runners.paged_generate import (
    DEFAULT_PROMPTS,
    PagedSequenceResult,
    _ActiveSequence,
    _warmup_paged_path,
    generate_paged_batch,
)

DEFAULT_SWAP_PROMPTS = DEFAULT_PROMPTS + [
    "Summarize the difference between SRAM caches and DRAM main memory in 3 sentences.",
    "Describe how virtual memory paging works in an operating system in 4 bullet points.",
    "Explain why PCIe bandwidth is much lower than GPU memory bandwidth in 3 sentences.",
    "List 3 reasons batching improves GPU inference throughput.",
]

@dataclass(frozen=True)
class SwapEvent:
    """Chronological record of a single preemption or restoration event."""

    step: int
    action: str  # "SWAP_OUT" or "SWAP_IN"
    seq_id: int
    num_blocks: int
    context_len: int
    free_gpu_blocks_after: int

@dataclass
class SwapBatchReport:
    """End-to-end serving, preemption, and PCIe swap bandwidth telemetry."""

    results: list[PagedSequenceResult]
    gpu_num_blocks: int
    gpu_pool_bytes: int
    prefill_ms: float
    decode_wall_ms: float
    decode_step_times_ms: list[float]
    peak_gpu_blocks: int
    peak_total_kv_blocks: int
    peak_vram_mib: float
    leaked_gpu_blocks: int
    leaked_host_blocks: int
    preemption_stats: PreemptionStats
    swap_stats: SwapStats
    events: list[SwapEvent]

def _warmup_swap_path(model: QwenModel, paged_cache: PagedKVCache) -> None:
    """Warm up paged model kernels and CUDA copy stream outside timed runs."""
    _warmup_paged_path(model, paged_cache)
    warm_swap = SwapManager.from_gpu_cache(paged_cache, num_host_blocks=1)
    hids = warm_swap.swap_out(paged_cache, [0], sync=True)
    warm_swap.swap_in(paged_cache, hids, [0], free_host=True, sync=True)

def generate_with_swapping(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    paged_cache: PagedKVCache,
    swap_manager: SwapManager,
    prompts: list[str],
    max_new_tokens: int = 128,
    headroom_blocks: int = 2,
    temperature: float = 0.0,
    top_k: int = 0,
    warmup: bool = True,
) -> SwapBatchReport:
    """Serve `prompts` on a tight `PagedKVCache` by swapping preempted KV blocks to pinned RAM."""
    if warmup:
        _warmup_swap_path(model, paged_cache)

    bm = paged_cache.block_manager
    preempt = PreemptionManager(paged_cache, swap_manager)
    stop_ids = _stop_token_ids(tokenizer)

    active: list[_ActiveSequence] = []
    swapped_meta: dict[int, _ActiveSequence] = {}
    finished: dict[int, PagedSequenceResult] = {}
    events: list[SwapEvent] = []

    peak_gpu_blocks = 0
    peak_total_kv_blocks = 0

    def _update_peaks() -> None:
        nonlocal peak_gpu_blocks, peak_total_kv_blocks
        gpu_used = bm.allocator.num_allocated_blocks
        host_used = swap_manager.host_allocator.num_allocated_blocks
        peak_gpu_blocks = max(peak_gpu_blocks, gpu_used)
        peak_total_kv_blocks = max(peak_total_kv_blocks, gpu_used + host_used)

    def _finish_sequence(seq: _ActiveSequence, reason: str) -> None:
        seq_blocks = list(bm.get_sequence(seq.seq_id).block_table)
        bm.free_sequence(seq.seq_id)
        finished[seq.seq_id] = PagedSequenceResult(
            seq_id=seq.seq_id,
            prompt=seq.prompt,
            prompt_tokens=seq.prompt_tokens,
            generated_ids=seq.generated_ids,
            text=tokenizer.decode(seq.generated_ids, skip_special_tokens=True),
            final_block_table=seq_blocks,
            finish_reason=reason,
        )

    def _record_preempted(step_idx: int, states: list) -> None:
        nonlocal active
        evicted_ids = {s.seq_id for s in states}
        remaining: list[_ActiveSequence] = []
        for seq in active:
            if seq.seq_id in evicted_ids:
                swapped_meta[seq.seq_id] = seq
            else:
                remaining.append(seq)
        active = remaining
        for st in states:
            events.append(
                SwapEvent(
                    step=step_idx,
                    action="SWAP_OUT",
                    seq_id=st.seq_id,
                    num_blocks=st.num_blocks,
                    context_len=st.context_len,
                    free_gpu_blocks_after=bm.allocator.num_free_blocks,
                )
            )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    prefill_t0 = time.perf_counter()

    try:
        # 1. Prefill each prompt; preempt tail active sequences if prompts alone exceed GPU blocks.
        for seq_id, prompt in enumerate(prompts):
            chat_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = tokenizer.encode(chat_text, add_special_tokens=False)
            needed = (len(prompt_ids) + paged_cache.block_size - 1) // paged_cache.block_size
            if bm.allocator.num_free_blocks < needed:
                evicted = preempt.ensure_free_blocks(
                    required_blocks=needed,
                    running_seq_ids=[s.seq_id for s in active],
                    sync=True,
                )
                _record_preempted(step_idx=0, states=evicted)

            bm.allocate_sequence(seq_id=seq_id, num_tokens=len(prompt_ids))
            input_ids = torch.tensor([prompt_ids], device=model.device, dtype=torch.long)
            logits = model.prefill_paged(input_ids, paged_cache, seq_id=seq_id)
            first_tok = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)
            _update_peaks()

            seq_obj = _ActiveSequence(
                seq_id=seq_id,
                prompt=prompt,
                prompt_tokens=len(prompt_ids),
                generated_ids=[],
                last_token=first_tok,
            )
            if max_new_tokens <= 0 or first_tok in stop_ids:
                _finish_sequence(seq_obj, "eos" if first_tok in stop_ids else "length")
            elif max_new_tokens == 1:
                seq_obj.generated_ids.append(first_tok)
                _finish_sequence(seq_obj, "length")
            else:
                seq_obj.generated_ids.append(first_tok)
                active.append(seq_obj)

        torch.cuda.synchronize()
        prefill_ms = (time.perf_counter() - prefill_t0) * 1000.0

        # 2. Decode loop with LIFO preemption on boundary pressure and FIFO swap-in on headroom.
        decode_step_times_ms: list[float] = []
        decode_t0 = time.perf_counter()
        step_idx = 1

        while active or preempt.has_swapped:
            # Restore oldest swapped sequences when enough free GPU blocks (+ hysteresis) exist.
            while preempt.has_swapped:
                eff_headroom = 0 if not active else headroom_blocks
                if not preempt.can_restore_next(headroom_blocks=eff_headroom):
                    break
                restored = preempt.restore_next(headroom_blocks=eff_headroom, sync=True)
                assert restored is not None
                active.append(swapped_meta.pop(restored.seq_id))
                events.append(
                    SwapEvent(
                        step=step_idx,
                        action="SWAP_IN",
                        seq_id=restored.seq_id,
                        num_blocks=restored.num_blocks,
                        context_len=restored.context_len,
                        free_gpu_blocks_after=bm.allocator.num_free_blocks,
                    )
                )
                _update_peaks()

            # Reserve 1 decode slot per active sequence in priority order, preempting tail on OOM.
            step_seqs: list[_ActiveSequence] = []
            positions_list: list[int] = []
            tokens_list: list[list[int]] = []

            idx = 0
            while idx < len(active):
                seq = active[idx]
                if len(seq.generated_ids) >= max_new_tokens:
                    _finish_sequence(seq, "length")
                    active.pop(idx)
                    continue

                needed = bm.blocks_needed_for_append(seq.seq_id, 1)
                if needed > bm.allocator.num_free_blocks:
                    if idx == len(active) - 1:
                        st = preempt.preempt_sequence(seq.seq_id, sync=True)
                        swapped_meta[seq.seq_id] = seq
                        active.pop(idx)
                        events.append(
                            SwapEvent(
                                step=step_idx,
                                action="SWAP_OUT",
                                seq_id=st.seq_id,
                                num_blocks=st.num_blocks,
                                context_len=st.context_len,
                                free_gpu_blocks_after=bm.allocator.num_free_blocks,
                            )
                        )
                        continue
                    protected = {s.seq_id for s in active[: idx + 1]}
                    evicted = preempt.ensure_free_blocks(
                        required_blocks=needed,
                        running_seq_ids=[s.seq_id for s in active],
                        protected_seq_ids=protected,
                        sync=True,
                    )
                    _record_preempted(step_idx=step_idx, states=evicted)

                pos, _ = bm.append_slots(seq.seq_id, 1)
                step_seqs.append(seq)
                positions_list.append(pos)
                tokens_list.append([seq.last_token])
                idx += 1

            _update_peaks()
            if not step_seqs:
                continue

            block_tables, context_lens = bm.build_block_tables(
                [s.seq_id for s in step_seqs], device=model.device
            )
            step_t0 = time.perf_counter()
            logits = model.decode_step_paged(
                next_token_ids=torch.tensor(tokens_list, device=model.device, dtype=torch.long),
                positions=torch.tensor(positions_list, device=model.device, dtype=torch.long),
                paged_cache=paged_cache,
                block_tables=block_tables,
                context_lens=context_lens,
            )
            torch.cuda.synchronize()
            decode_step_times_ms.append((time.perf_counter() - step_t0) * 1000.0)

            still_active: list[_ActiveSequence] = []
            for row, seq in enumerate(step_seqs):
                next_tok = sample_next_token(logits[row, -1], temperature=temperature, top_k=top_k)
                if next_tok in stop_ids:
                    _finish_sequence(seq, "eos")
                elif len(seq.generated_ids) + 1 >= max_new_tokens:
                    seq.generated_ids.append(next_tok)
                    _finish_sequence(seq, "length")
                else:
                    seq.generated_ids.append(next_tok)
                    seq.last_token = next_tok
                    still_active.append(seq)
            active = still_active
            step_idx += 1

        decode_wall_ms = (time.perf_counter() - decode_t0) * 1000.0
    finally:
        for seq in active:
            if seq.seq_id in bm._sequences:
                bm.free_sequence(seq.seq_id)
        preempt.free_all_swapped()

    sstats = swap_manager.stats()
    pstats = preempt.stats()
    return SwapBatchReport(
        results=[finished[i] for i in range(len(prompts))],
        gpu_num_blocks=paged_cache.num_blocks,
        gpu_pool_bytes=paged_cache.memory_bytes(),
        prefill_ms=prefill_ms,
        decode_wall_ms=decode_wall_ms,
        decode_step_times_ms=decode_step_times_ms,
        peak_gpu_blocks=peak_gpu_blocks,
        peak_total_kv_blocks=peak_total_kv_blocks,
        peak_vram_mib=torch.cuda.max_memory_allocated() / (1024**2),
        leaked_gpu_blocks=bm.allocator.num_allocated_blocks,
        leaked_host_blocks=sstats.allocated_host_blocks,
        preemption_stats=pstats,
        swap_stats=sstats,
        events=events,
    )

def print_swap_report(report: SwapBatchReport, block_size: int, bytes_per_block: int) -> None:
    """Print chronological preemption events, replies, and PCIe swap telemetry."""
    gpu_mib = report.gpu_pool_bytes / (1024**2)
    peak_demand_mib = (report.peak_total_kv_blocks * bytes_per_block) / (1024**2)
    print(
        f"\n[Swapping Paged Run: sequences={len(report.results)} | "
        f"GPU pool={report.gpu_num_blocks} blocks ({gpu_mib:.2f} MiB, "
        f"{report.gpu_num_blocks * block_size} slots) | "
        f"Host pool={report.swap_stats.num_host_blocks} blocks "
        f"({report.swap_stats.host_pool_bytes / (1024**2):.1f} MiB)]"
    )

    if report.events:
        print("\n--- Preemption & Restoration Timeline ---")
        for ev in report.events:
            print(
                f"  step={ev.step:>3d} | {ev.action:<8s} | seq={ev.seq_id} | "
                f"blocks={ev.num_blocks:>2d} ({ev.context_len:>3d} tok) | "
                f"free_gpu_after={ev.free_gpu_blocks_after}"
            )

    for res in report.results:
        total_toks = res.prompt_tokens + len(res.generated_ids)
        print(
            f"\n  Seq {res.seq_id} ({res.finish_reason}) | prompt={res.prompt_tokens} + "
            f"gen={len(res.generated_ids)} = {total_toks} tok"
        )
        print(f"    Prompt: {res.prompt}")
        print(f"    Reply : {res.text}")

    total_gen = sum(len(r.generated_ids) for r in report.results)
    decode_compute_ms = sum(report.decode_step_times_ms)
    total_swap_ms = report.swap_stats.swap_out_ms + report.swap_stats.swap_in_ms
    swap_pct = (total_swap_ms / report.decode_wall_ms * 100.0) if report.decode_wall_ms > 0 else 0.0
    agg_tok_s = (total_gen / (report.decode_wall_ms / 1000.0)) if report.decode_wall_ms > 0 else 0.0

    print("\n--- Swapping Summary ---")
    print(
        f"  Peak KV demand    : {report.peak_total_kv_blocks} blocks ({peak_demand_mib:.2f} MiB) "
        f"vs GPU cap {report.gpu_num_blocks} blocks ({gpu_mib:.2f} MiB) | "
        f"oversubscription={report.peak_total_kv_blocks / max(report.gpu_num_blocks, 1):.2f}x"
    )
    print(
        f"  Prefill / Decode  : prefill={report.prefill_ms:.2f} ms | "
        f"decode_wall={report.decode_wall_ms:.2f} ms (compute={decode_compute_ms:.2f} ms, "
        f"{len(report.decode_step_times_ms)} steps) | {total_gen} toks ({agg_tok_s:.2f} agg tok/s)"
    )
    print(
        f"  Preemptions       : swap_out={report.preemption_stats.preemptions} "
        f"({report.swap_stats.swap_out_blocks} blks, {report.swap_stats.swap_out_ms:.2f} ms, "
        f"{report.swap_stats.swap_out_gbps:.2f} GB/s) | "
        f"swap_in={report.preemption_stats.restores} "
        f"({report.swap_stats.swap_in_blocks} blks, {report.swap_stats.swap_in_ms:.2f} ms, "
        f"{report.swap_stats.swap_in_gbps:.2f} GB/s)"
    )
    print(
        f"  Swap DMA overhead : {total_swap_ms:.2f} ms ({swap_pct:.2f}% of decode wall) | "
        f"Peak VRAM={report.peak_vram_mib:.1f} MiB | "
        f"Leaked GPU={report.leaked_gpu_blocks}, Host={report.leaked_host_blocks}"
    )


def benchmark_swap_vs_unconstrained(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
    num_blocks: int,
    host_blocks: int,
    headroom_blocks: int,
    max_new_tokens: int,
) -> None:
    """Compare unconstrained PagedKVCache vs. oversubscribed tight-pool swapping."""
    unconstrained_cache = PagedKVCache.from_vram_headroom(
        model.config, block_size=16, reserve_mib=256.0, utilization=0.90, max_blocks=512
    )
    base_report = generate_paged_batch(
        model, tokenizer, unconstrained_cache, prompts=prompts, max_new_tokens=max_new_tokens
    )
    del unconstrained_cache
    torch.cuda.empty_cache()

    tight_cache = PagedKVCache.from_config(
        model.config, num_blocks=num_blocks, block_size=16, device=model.device
    )
    swap_mgr = SwapManager.from_gpu_cache(tight_cache, num_host_blocks=host_blocks)
    swap_report = generate_with_swapping(
        model,
        tokenizer,
        tight_cache,
        swap_mgr,
        prompts=prompts,
        max_new_tokens=max_new_tokens,
        headroom_blocks=headroom_blocks,
    )
    print_swap_report(swap_report, tight_cache.block_size, tight_cache.bytes_per_block())

    base_gen = sum(len(r.generated_ids) for r in base_report.results)
    base_decode_ms = sum(base_report.decode_step_times_ms)
    base_tok_s = (base_gen / (base_decode_ms / 1000.0)) if base_decode_ms > 0 else 0.0

    swap_gen = sum(len(r.generated_ids) for r in swap_report.results)
    swap_tok_s = (swap_gen / (swap_report.decode_wall_ms / 1000.0)) if swap_report.decode_wall_ms > 0 else 0.0
    exact_matches = sum(
        1 for a, b in zip(base_report.results, swap_report.results) if a.generated_ids == b.generated_ids
    )

    print("\n--- Unconstrained vs. Oversubscribed Swapping ---")
    print(
        f"  Unconstrained ({base_report.pool_num_blocks} blks, peak={base_report.peak_allocated_blocks} blks): "
        f"{base_gen} toks in {base_decode_ms:.2f} ms ({base_tok_s:.2f} agg tok/s) | "
        f"Peak VRAM={base_report.peak_vram_mib:.1f} MiB"
    )
    print(
        f"  Swapping      ({swap_report.gpu_num_blocks} blks, peak={swap_report.peak_total_kv_blocks} blks): "
        f"{swap_gen} toks in {swap_report.decode_wall_ms:.2f} ms ({swap_tok_s:.2f} agg tok/s) | "
        f"Peak VRAM={swap_report.peak_vram_mib:.1f} MiB | "
        f"Greedy matches={exact_matches}/{len(prompts)}"
    )


def benchmark_capped_oom_sweep(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    num_blocks: int = 80,
    host_blocks: int = 512,
    headroom_blocks: int = 2,
    max_new_tokens: int = 128,
    batch_sizes: tuple[int, ...] = (2, 4, 6, 8, 10, 12),
) -> None:
    """Compare Paged (OOMs past pool cap) vs. Swapped survival under identical GPU block caps."""
    # Cycle longer prompts (~11 blocks each at 128 tok) so pool demand scales steadily with B.
    long_prompts = DEFAULT_SWAP_PROMPTS[2:]
    pool_mib = (num_blocks * 196_608) / (1024**2)

    print(
        f"\n[Fair Capped-VRAM Survival Sweep: GPU cap={num_blocks} blocks ({pool_mib:.2f} MiB, "
        f"{num_blocks * 16} slots), max_new_tokens={max_new_tokens}]"
    )
    print(
        f"{'Batch':>5} | {'Demand':>8} | {'Paged Status':>14} | {'Paged tok/s':>11} | "
        f"{'Swap Status':>12} | {'Preempts':>8} | {'DMA ms':>8} | {'Swap tok/s':>10}"
    )
    print("-" * 96)

    for bsz in batch_sizes:
        prompts = [long_prompts[i % len(long_prompts)] for i in range(bsz)]

        # 1. Pure PagedKVCache capped to the exact same `num_blocks`.
        paged_cache = PagedKVCache.from_config(
            model.config, num_blocks=num_blocks, block_size=16, device=model.device
        )
        paged_status = "OK"
        paged_tok_s_str = "-"
        try:
            paged_rep = generate_paged_batch(
                model, tokenizer, paged_cache, prompts=prompts, max_new_tokens=max_new_tokens
            )
            paged_status = f"OK ({bsz}/{bsz})"
            paged_gen = sum(len(r.generated_ids) for r in paged_rep.results)
            paged_ms = sum(paged_rep.decode_step_times_ms)
            paged_tok_s = (paged_gen / (paged_ms / 1000.0)) if paged_ms > 0 else 0.0
            paged_tok_s_str = f"{paged_tok_s:8.2f}"
        except OutOfKVBlocksError:
            paged_status = "OOM (crashed)"
        finally:
            del paged_cache
            torch.cuda.empty_cache()

        # 2. Swapping PagedKVCache under the exact same GPU block cap.
        tight_cache = PagedKVCache.from_config(
            model.config, num_blocks=num_blocks, block_size=16, device=model.device
        )
        swap_mgr = SwapManager.from_gpu_cache(tight_cache, num_host_blocks=host_blocks)
        swap_rep = generate_with_swapping(
            model,
            tokenizer,
            tight_cache,
            swap_mgr,
            prompts=prompts,
            max_new_tokens=max_new_tokens,
            headroom_blocks=headroom_blocks,
        )
        swap_gen = sum(len(r.generated_ids) for r in swap_rep.results)
        swap_tok_s = (swap_gen / (swap_rep.decode_wall_ms / 1000.0)) if swap_rep.decode_wall_ms > 0 else 0.0
        dma_ms = swap_rep.swap_stats.swap_out_ms + swap_rep.swap_stats.swap_in_ms
        demand_str = f"{swap_rep.peak_total_kv_blocks:>3d} blks"
        print(
            f"{bsz:>5} | {demand_str:>8} | {paged_status:>14} | {paged_tok_s_str:>11} | "
            f"{f'OK ({bsz}/{bsz})':>12} | {swap_rep.preemption_stats.preemptions:>8} | "
            f"{dma_ms:>7.2f} | {swap_tok_s:>10.2f}"
        )
        del tight_cache, swap_mgr
        torch.cuda.empty_cache()


def benchmark_swap_context_scaling(
    model: QwenModel,
    batch_size: int = 4,
    context_lengths: tuple[int, ...] = (128, 256, 512, 1024, 2048),
    iters: int = 10,
) -> None:
    """
    Isolate pure PCIe swap throughput degradation across context lengths with `batch_size`
    held constant (zero batch-shrink penalty).
    """
    print(
        f"\n[Pure Swap Overhead vs. Context Length (Fixed B={batch_size}, iters={iters})]"
    )
    print(
        f"{'Ctx T':>6} | {'Blks (MiB)':>14} | {'In-VRAM ms (tok/s)':>19} | "
        f"{'H2D ms':>7} | {'+H2D ms (tok/s, slowdown)':>26} | "
        f"{'D2H+H2D':>7} | {'+RT ms (tok/s, slowdown)':>25}"
    )
    print("-" * 120)

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    for ctx_len in context_lengths:
        blocks_per_seq = (ctx_len + 15) // 16
        total_blocks = batch_size * blocks_per_seq
        gpu_cache = PagedKVCache.from_config(
            model.config, num_blocks=total_blocks, block_size=16, device=model.device
        )
        gpu_cache.pool.normal_()
        swap_mgr = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=total_blocks)
        bm = gpu_cache.block_manager

        seq_ids = list(range(batch_size))
        all_gpu_blocks: list[int] = []
        for sid in seq_ids:
            seq = bm.allocate_sequence(sid, ctx_len)
            all_gpu_blocks.extend(seq.block_table)

        block_tables, context_lens = bm.build_block_tables(seq_ids, device=model.device)
        positions = torch.full((batch_size,), ctx_len - 1, device=model.device, dtype=torch.long)
        next_tokens = torch.ones((batch_size, 1), device=model.device, dtype=torch.long)

        # Warmup compute + PCIe paths.
        for _ in range(3):
            _ = model.decode_step_paged(next_tokens, positions, gpu_cache, block_tables, context_lens)
            h_warm = swap_mgr.swap_out(gpu_cache, all_gpu_blocks, sync=True)
            swap_mgr.swap_in(gpu_cache, h_warm, all_gpu_blocks, free_host=True, sync=True)
        torch.cuda.synchronize()

        # 1. Pure In-VRAM decode step (baseline).
        ev_start.record()
        for _ in range(iters):
            _ = model.decode_step_paged(next_tokens, positions, gpu_cache, block_tables, context_lens)
        ev_end.record()
        ev_end.synchronize()
        vram_ms = ev_start.elapsed_time(ev_end) / iters
        vram_tok_s = (batch_size * 1000.0) / vram_ms

        # 2. Swap-In (H2D) + Decode step (restoring context from CPU RAM at fixed B).
        staged_host = swap_mgr.swap_out(gpu_cache, all_gpu_blocks, sync=True)
        h2d_start = swap_mgr.stats().swap_in_ms
        ev_start.record()
        for _ in range(iters):
            swap_mgr.swap_in(
                gpu_cache, staged_host, all_gpu_blocks, free_host=False, sync=True
            )
            _ = model.decode_step_paged(next_tokens, positions, gpu_cache, block_tables, context_lens)
        ev_end.record()
        ev_end.synchronize()
        with_h2d_ms = ev_start.elapsed_time(ev_end) / iters
        h2d_only_ms = (swap_mgr.stats().swap_in_ms - h2d_start) / iters
        h2d_tok_s = (batch_size * 1000.0) / with_h2d_ms
        h2d_slowdown = with_h2d_ms / vram_ms
        swap_mgr.free_host_blocks(staged_host)

        # 3. Full Round-Trip (D2H + H2D) + Decode step.
        rt_out_start = swap_mgr.stats().swap_out_ms
        rt_in_start = swap_mgr.stats().swap_in_ms
        ev_start.record()
        for _ in range(iters):
            hids = swap_mgr.swap_out(gpu_cache, all_gpu_blocks, sync=True)
            swap_mgr.swap_in(gpu_cache, hids, all_gpu_blocks, free_host=True, sync=True)
            _ = model.decode_step_paged(next_tokens, positions, gpu_cache, block_tables, context_lens)
        ev_end.record()
        ev_end.synchronize()
        with_rt_ms = ev_start.elapsed_time(ev_end) / iters
        st_now = swap_mgr.stats()
        rt_dma_ms = ((st_now.swap_out_ms - rt_out_start) + (st_now.swap_in_ms - rt_in_start)) / iters
        rt_tok_s = (batch_size * 1000.0) / with_rt_ms
        rt_slowdown = with_rt_ms / vram_ms

        size_mib = (total_blocks * gpu_cache.bytes_per_block()) / (1024**2)
        print(
            f"{ctx_len:>6} | {f'{total_blocks} ({size_mib:.1f}M)':>14} | "
            f"{f'{vram_ms:5.2f} ({vram_tok_s:6.1f})':>19} | "
            f"{h2d_only_ms:>7.2f} | "
            f"{f'{with_h2d_ms:5.2f} ({h2d_tok_s:5.1f}, {h2d_slowdown:.2f}x)':>26} | "
            f"{rt_dma_ms:>7.2f} | "
            f"{f'{with_rt_ms:5.2f} ({rt_tok_s:5.1f}, {rt_slowdown:.2f}x)':>25}"
        )

        for sid in seq_ids:
            bm.free_sequence(sid)
        del gpu_cache, swap_mgr
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Oversubscribed paged KV runner with CPU RAM swapping.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prompts", nargs="+", default=None)
    parser.add_argument("--num-blocks", type=int, default=48, help="Tight GPU KV block budget.")
    parser.add_argument("--host-blocks", type=int, default=512, help="Pinned CPU host KV block budget.")
    parser.add_argument("--headroom-blocks", type=int, default=2, help="Free-block hysteresis for swap-in.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--compare-unconstrained", action="store_true")
    parser.add_argument("--compare-oom-sweep", action="store_true")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    parser.add_argument("--profile-swap-context", action="store_true")
    parser.add_argument("--swap-batch-size", type=int, default=4)
    parser.add_argument("--context-lengths", type=int, nargs="+", default=None)
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)
    prompts = args.prompts if args.prompts is not None else DEFAULT_SWAP_PROMPTS

    if args.compare_oom_sweep:
        benchmark_capped_oom_sweep(
            model,
            tokenizer,
            num_blocks=args.num_blocks,
            host_blocks=args.host_blocks,
            headroom_blocks=args.headroom_blocks,
            max_new_tokens=args.max_new_tokens,
            batch_sizes=tuple(args.batch_sizes) if args.batch_sizes else (2, 4, 6, 8, 10, 12),
        )
        return

    if args.profile_swap_context:
        benchmark_swap_context_scaling(
            model,
            batch_size=args.swap_batch_size,
            context_lengths=tuple(args.context_lengths) if args.context_lengths else (128, 256, 512, 1024, 2048),
        )
        return

    if args.compare_unconstrained:
        benchmark_swap_vs_unconstrained(
            model,
            tokenizer,
            prompts=prompts,
            num_blocks=args.num_blocks,
            host_blocks=args.host_blocks,
            headroom_blocks=args.headroom_blocks,
            max_new_tokens=args.max_new_tokens,
        )
        return

    tight_cache = PagedKVCache.from_config(
        model.config, num_blocks=args.num_blocks, block_size=16, device=model.device
    )
    swap_mgr = SwapManager.from_gpu_cache(tight_cache, num_host_blocks=args.host_blocks)
    report = generate_with_swapping(
        model,
        tokenizer,
        tight_cache,
        swap_mgr,
        prompts=prompts,
        max_new_tokens=args.max_new_tokens,
        headroom_blocks=args.headroom_blocks,
    )
    print_swap_report(report, tight_cache.block_size, tight_cache.bytes_per_block())


if __name__ == "__main__":
    main()