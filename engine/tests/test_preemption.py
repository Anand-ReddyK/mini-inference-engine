"""Tests for LIFO/FIFO preemption policy and Qwen2.5-0.5B forced swap parity."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoTokenizer

from engine.paged_kv_cache import PagedKVCache
from engine.preemption import InsufficientKVPoolError, PreemptionManager
from engine.swap_manager import SwapManager
from models.qwen2 import QwenModel
from models.qwen_config import QwenConfig
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights, resolve_model_dir


def _load_qwen_config() -> QwenConfig:
    return QwenConfig.from_dir(resolve_model_dir(DEFAULT_MODEL_ID))


def _encode_chat(tokenizer: AutoTokenizer, prompt: str) -> list[int]:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tokenizer.encode(text, add_special_tokens=False)


def test_lifo_eviction_fifo_restore_and_impossible_request() -> None:
    config = _load_qwen_config()
    gpu_cache = PagedKVCache.from_config(config, num_blocks=6, block_size=16)
    swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=8)
    preempt = PreemptionManager(gpu_cache, swap)
    bm = gpu_cache.block_manager

    for sid in (0, 1, 2):
        bm.allocate_sequence(seq_id=sid, num_tokens=20)  # 2 blocks each -> 6/6 used
    assert bm.allocator.num_free_blocks == 0

    # Evict tail (seq 2) first to free 2 GPU blocks for seq 0.
    evicted = preempt.ensure_free_blocks(required_blocks=2, running_seq_ids=[0, 1, 2], protected_seq_ids={0})
    assert [s.seq_id for s in evicted] == [2]
    assert preempt.swapped_seq_ids() == [2]
    assert bm.allocator.num_free_blocks == 2

    # Requesting 3 blocks must also evict seq 1 (leaving 4 free blocks).
    evicted_more = preempt.ensure_free_blocks(required_blocks=3, running_seq_ids=[0, 1], protected_seq_ids={0})
    assert [s.seq_id for s in evicted_more] == [1]
    assert preempt.swapped_seq_ids() == [2, 1]
    assert bm.allocator.num_free_blocks == 4

    # Requesting more blocks than total pool capacity must fail cleanly.
    try:
        preempt.ensure_free_blocks(required_blocks=10, running_seq_ids=[0], protected_seq_ids={0})
        raise AssertionError("Expected InsufficientKVPoolError")
    except InsufficientKVPoolError:
        pass

    # Finish seq 0, then restore FIFO (seq 2 first, then seq 1).
    bm.free_sequence(0)
    r1 = preempt.restore_next()
    r2 = preempt.restore_next()
    assert r1 is not None and r1.seq_id == 2
    assert r2 is not None and r2.seq_id == 1
    assert not preempt.has_swapped

    bm.free_sequence(2)
    bm.free_sequence(1)
    assert bm.allocator.num_allocated_blocks == 0
    assert swap.stats().allocated_host_blocks == 0
    print("[PASS] LIFO eviction, FIFO restore, InsufficientKVPoolError & 0-leak cleanup")


def test_single_sequence_mid_decode_bitwise_parity(
    model: QwenModel,
    tokenizer: AutoTokenizer,
) -> None:
    prompt_ids = _encode_chat(tokenizer, "Explain in 3 sentences why GPUs excel at matrix multiplication.")
    steps = 24

    # 1. Reference unconstrained single-sequence run.
    ref_cache = PagedKVCache.from_config(model.config, num_blocks=32, device=model.device)
    ref_bm = ref_cache.block_manager
    ref_bm.allocate_sequence(0, len(prompt_ids))
    logits = model.prefill_paged(torch.tensor([prompt_ids], device=model.device, dtype=torch.long), ref_cache, seq_id=0)

    ref_tokens: list[int] = []
    ref_logits: list[torch.Tensor] = []
    for step in range(steps):
        ref_logits.append(logits[0, -1].float().clone())
        tok = int(torch.argmax(logits[0, -1]).item())
        ref_tokens.append(tok)
        if step + 1 < steps:
            pos, _ = ref_bm.append_slots(0, 1)
            bt, ctx = ref_bm.build_block_tables([0], device=model.device)
            logits = model.decode_step_paged(
                torch.tensor([[tok]], device=model.device, dtype=torch.long),
                positions=torch.tensor([pos], device=model.device, dtype=torch.long),
                paged_cache=ref_cache,
                block_tables=bt,
                context_lens=ctx,
            )
    ref_bm.free_sequence(0)

    # 2. Forced mid-decode swap-out, full VRAM poison, and swap-in to fresh blocks.
    test_cache = PagedKVCache.from_config(model.config, num_blocks=16, device=model.device)
    swap = SwapManager.from_gpu_cache(test_cache, num_host_blocks=16)
    preempt = PreemptionManager(test_cache, swap)
    bm = test_cache.block_manager

    # Allocate a dummy block first so seq 0 gets shifted physical blocks after restore.
    bm.allocate_sequence(99, 1)
    bm.allocate_sequence(0, len(prompt_ids))
    logits = model.prefill_paged(torch.tensor([prompt_ids], device=model.device, dtype=torch.long), test_cache, seq_id=0)

    max_diff = 0.0
    for step in range(steps):
        diff = float((logits[0, -1].float() - ref_logits[step]).abs().max().item())
        max_diff = max(max_diff, diff)
        tok = int(torch.argmax(logits[0, -1]).item())
        assert tok == ref_tokens[step], f"Token mismatch at step {step}: {tok} vs {ref_tokens[step]}"

        if step == 9:
            pre_blocks = list(bm.get_sequence(0).block_table)
            preempt.preempt_sequence(0, sync=True)
            bm.free_sequence(99)  # Free block 0 so restore lands on different block IDs!
            test_cache.pool.fill_(-77.0)  # Poison entire GPU KV pool
            restored = preempt.restore_next(sync=True)
            assert restored is not None and restored.seq_id == 0
            post_blocks = list(bm.get_sequence(0).block_table)
            assert post_blocks != pre_blocks, "Expected restored sequence to occupy fresh GPU blocks"

        if step + 1 < steps:
            pos, _ = bm.append_slots(0, 1)
            bt, ctx = bm.build_block_tables([0], device=model.device)
            logits = model.decode_step_paged(
                torch.tensor([[tok]], device=model.device, dtype=torch.long),
                positions=torch.tensor([pos], device=model.device, dtype=torch.long),
                paged_cache=test_cache,
                block_tables=bt,
                context_lens=ctx,
            )

    bm.free_sequence(0)
    assert max_diff == 0.0, f"Expected bitwise-exact logits after swap round-trip, got max_diff={max_diff}"
    assert bm.allocator.num_allocated_blocks == 0
    assert swap.stats().allocated_host_blocks == 0
    print(f"[PASS] Single-seq mid-decode swap parity: {steps}/{steps} tokens | max_logit_diff={max_diff:.5f} | 0 leaks")


def _run_unconstrained_reference(
    model: QwenModel,
    prompt_ids: list[int],
    steps: int,
) -> list[int]:
    cache = PagedKVCache.from_config(model.config, num_blocks=32, device=model.device)
    bm = cache.block_manager
    bm.allocate_sequence(0, len(prompt_ids))
    logits = model.prefill_paged(torch.tensor([prompt_ids], device=model.device, dtype=torch.long), cache, seq_id=0)

    tokens: list[int] = []
    for step in range(steps):
        tok = int(torch.argmax(logits[0, -1]).item())
        tokens.append(tok)
        if step + 1 < steps:
            pos, _ = bm.append_slots(0, 1)
            bt, ctx = bm.build_block_tables([0], device=model.device)
            logits = model.decode_step_paged(
                torch.tensor([[tok]], device=model.device, dtype=torch.long),
                positions=torch.tensor([pos], device=model.device, dtype=torch.long),
                paged_cache=cache,
                block_tables=bt,
                context_lens=ctx,
            )
    bm.free_sequence(0)
    return tokens


def test_forced_two_sequence_preemption_parity(
    model: QwenModel,
    tokenizer: AutoTokenizer,
) -> None:
    prompts = [
        "Explain in 3 sentences why GPUs excel at matrix multiplication.",
        "List 4 key differences between CPU and GPU architectures with brief explanations.",
    ]
    encoded = [_encode_chat(tokenizer, p) for p in prompts]
    steps = 24
    ref_tokens = [_run_unconstrained_reference(model, toks, steps) for toks in encoded]

    # Tight pool: enough for both prompts + just 1 extra block -> forces preemption during decode.
    blocks_needed = [(len(toks) + 15) // 16 for toks in encoded]
    tight_blocks = sum(blocks_needed) + 1
    gpu_cache = PagedKVCache.from_config(model.config, num_blocks=tight_blocks, block_size=16, device=model.device)
    swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=32)
    preempt = PreemptionManager(gpu_cache, swap)
    bm = gpu_cache.block_manager

    running: list[int] = []
    generated: dict[int, list[int]] = {0: [], 1: []}
    last_tok: dict[int, int] = {}

    for sid, toks in enumerate(encoded):
        bm.allocate_sequence(sid, len(toks))
        logits = model.prefill_paged(torch.tensor([toks], device=model.device, dtype=torch.long), gpu_cache, seq_id=sid)
        first = int(torch.argmax(logits[0, -1]).item())
        generated[sid].append(first)
        last_tok[sid] = first
        running.append(sid)

    while running or preempt.has_swapped:
        # Restore oldest swapped sequence once enough blocks are free.
        while preempt.can_restore_next(headroom_blocks=1):
            restored = preempt.restore_next(headroom_blocks=1, sync=True)
            assert restored is not None
            running.append(restored.seq_id)

        # Reserve slots in priority order; evict lower-priority tail sequences if VRAM runs dry.
        step_seq_ids: list[int] = []
        positions_list: list[int] = []
        tokens_list: list[list[int]] = []

        idx = 0
        while idx < len(running):
            sid = running[idx]
            if len(generated[sid]) >= steps:
                bm.free_sequence(sid)
                running.pop(idx)
                continue

            needed = bm.blocks_needed_for_append(sid, 1)
            if needed > bm.allocator.num_free_blocks:
                # Protect sid and all higher-priority sequences ahead of it; evict tail victims first.
                protected = set(running[: idx + 1])
                if idx == len(running) - 1:
                    # sid itself is the lowest-priority tail sequence -> preempt sid.
                    preempt.preempt_sequence(sid, sync=True)
                    running.pop(idx)
                    continue
                evicted = preempt.ensure_free_blocks(
                    needed, running_seq_ids=running, protected_seq_ids=protected, sync=True
                )
                evicted_ids = {s.seq_id for s in evicted}
                running = [r for r in running if r not in evicted_ids]

            pos, _ = bm.append_slots(sid, 1)
            step_seq_ids.append(sid)
            positions_list.append(pos)
            tokens_list.append([last_tok[sid]])
            idx += 1

        if not step_seq_ids:
            continue

        bt, ctx = bm.build_block_tables(step_seq_ids, device=model.device)
        logits = model.decode_step_paged(
            torch.tensor(tokens_list, device=model.device, dtype=torch.long),
            positions=torch.tensor(positions_list, device=model.device, dtype=torch.long),
            paged_cache=gpu_cache,
            block_tables=bt,
            context_lens=ctx,
        )

        for row, sid in enumerate(step_seq_ids):
            tok = int(torch.argmax(logits[row, -1]).item())
            generated[sid].append(tok)
            last_tok[sid] = tok
            if len(generated[sid]) >= steps:
                bm.free_sequence(sid)
                running.remove(sid)

    pstats = preempt.stats()
    sstats = swap.stats()
    assert pstats.preemptions >= 1 and pstats.restores >= 1, f"Expected preemption, got {pstats}"
    assert bm.allocator.num_allocated_blocks == 0
    assert sstats.allocated_host_blocks == 0
    assert generated[0] == ref_tokens[0], f"Seq 0 mismatch: {generated[0]} vs {ref_tokens[0]}"
    assert generated[1] == ref_tokens[1], f"Seq 1 mismatch: {generated[1]} vs {ref_tokens[1]}"
    print(
        f"[PASS] Forced 2-seq contention parity ({tight_blocks}-block pool): "
        f"preemptions={pstats.preemptions}, restores={pstats.restores}, "
        f"swapped={pstats.blocks_swapped_out} out / {pstats.blocks_swapped_in} in | "
        f"D2H={sstats.swap_out_gbps:.2f} GB/s, H2D={sstats.swap_in_gbps:.2f} GB/s | 0 leaks"
    )


def main() -> None:
    test_lifo_eviction_fifo_restore_and_impossible_request()
    weights, model_dir = load_qwen_weights(DEFAULT_MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)
    test_single_sequence_mid_decode_bitwise_parity(model, tokenizer)
    test_forced_two_sequence_preemption_parity(model, tokenizer)


if __name__ == "__main__":
    main()