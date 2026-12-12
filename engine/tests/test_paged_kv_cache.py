"""Tests for PagedKVCache VRAM sizing, block table paging, and scatter/gather."""

from __future__ import annotations

import torch

from engine.block_manager import OutOfKVBlocksError
from engine.paged_kv_cache import PagedKVCache
from models.qwen_config import QwenConfig
from models.qwen_weights import DEFAULT_MODEL_ID, resolve_model_dir


def _load_qwen_config() -> QwenConfig:
    model_dir = resolve_model_dir(DEFAULT_MODEL_ID)
    return QwenConfig.from_dir(model_dir)


def test_vram_headroom_and_pool_accounting() -> None:
    config = _load_qwen_config()

    # Warm up CUDA context before measuring exact pool allocation delta.
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated()

    # 1. Capped pool check (exact VRAM allocation delta & per-block bytes).
    cache = PagedKVCache.from_vram_headroom(
        config,
        block_size=16,
        reserve_mib=256.0,
        utilization=0.90,
        max_blocks=128,
    )
    torch.cuda.synchronize()
    delta_bytes = torch.cuda.memory_allocated() - before_bytes

    print(f"Capped pool shape : {tuple(cache.pool.shape)} ({cache.pool.dtype}, {cache.pool.device})")
    print(
        f"Bytes/tok / block : {cache.bytes_per_token():,} B ({cache.bytes_per_token() / 1024:.1f} KiB) | "
        f"{cache.bytes_per_block():,} B ({cache.bytes_per_block() / 1024:.1f} KiB)"
    )
    print(
        f"Allocated VRAM    : {cache.memory_bytes() / (1024 ** 2):.2f} MiB | "
        f"CUDA delta={delta_bytes / (1024 ** 2):.2f} MiB"
    )

    assert cache.pool.shape == (128, 2, 24, 2, 16, 64)
    assert cache.bytes_per_token() == 12_288
    assert cache.bytes_per_block() == 196_608
    assert delta_bytes == cache.memory_bytes()

    del cache
    torch.cuda.empty_cache()

    # 2. Uncapped live-headroom capacity check on GTX 1650 SUPER.
    full_cache = PagedKVCache.from_vram_headroom(config, block_size=16, reserve_mib=256.0, utilization=0.90)
    print(
        f"Live headroom pool: {full_cache.num_blocks:,} blocks "
        f"({full_cache.num_blocks * full_cache.block_size:,} token slots, "
        f"{full_cache.memory_bytes() / (1024 ** 2):.1f} MiB)"
    )
    del full_cache
    torch.cuda.empty_cache()


def test_interleaved_block_allocation_and_reclamation() -> None:
    config = _load_qwen_config()
    cache = PagedKVCache.from_config(config, num_blocks=6, block_size=16)
    bm = cache.block_manager

    # Interleave two sequences so seq 1 gets non-contiguous physical blocks.
    seq1 = bm.allocate_sequence(seq_id=1, num_tokens=15)  # 1 block: [0]
    seq2 = bm.allocate_sequence(seq_id=2, num_tokens=20)  # 2 blocks: [1, 2]
    assert seq1.block_table == [0]
    assert seq2.block_table == [1, 2]

    # Token 16 still fits inside block 0 (no new physical block allocated).
    start_pos, seq1 = bm.append_slots(seq_id=1, num_new_tokens=1)
    assert start_pos == 15 and seq1.context_len == 16 and seq1.block_table == [0]

    # Token 17 crosses the 16-token boundary -> allocates physical block 3.
    start_pos, seq1 = bm.append_slots(seq_id=1, num_new_tokens=1)
    assert start_pos == 16 and seq1.context_len == 17 and seq1.block_table == [0, 3]
    assert bm.allocator.num_free_blocks == 2

    # Atomic exhaustion check: requesting 3 blocks when 2 remain must leave state untouched.
    try:
        bm.allocate_sequence(seq_id=3, num_tokens=33)
        raise AssertionError("Expected OutOfKVBlocksError")
    except OutOfKVBlocksError:
        pass
    assert bm.allocator.num_free_blocks == 2

    # Reclaiming seq 1 frees [0, 3] immediately, allowing seq 3 (3 blocks) to fit without compaction.
    bm.free_sequence(seq_id=1)
    assert bm.allocator.num_free_blocks == 4
    seq3 = bm.allocate_sequence(seq_id=3, num_tokens=33)
    assert seq3.num_blocks() == 3

    stats = bm.fragmentation_stats()
    print(
        f"After interleaved alloc: active={stats['active_sequences']}, "
        f"blocks={stats['allocated_blocks']}/{stats['total_blocks']}, "
        f"live={stats['live_tokens']}/{stats['allocated_slots']} slots, "
        f"internal_frag={stats['internal_frag_pct']:.2f}% ({stats['wasted_slots']} tail slots)"
    )
    assert stats["wasted_slots"] < stats["active_sequences"] * cache.block_size

    bm.free_sequence(seq_id=2)
    bm.free_sequence(seq_id=3)
    assert bm.allocator.num_allocated_blocks == 0
    assert bm.allocator.num_free_blocks == 6


def test_paged_write_and_gather_roundtrip() -> None:
    config = _load_qwen_config()
    cache = PagedKVCache.from_config(config, num_blocks=8, block_size=16)
    bm = cache.block_manager

    bm.allocate_sequence(seq_id=1, num_tokens=15)  # block [0]
    bm.allocate_sequence(seq_id=2, num_tokens=20)  # blocks [1, 2]

    # Reference tensors for seq 1 (15 prefill + 3 decode = 18 tokens) and seq 2 (20 prefill).
    ref_k1 = torch.randn((1, config.num_key_value_heads, 18, config.head_dim), device="cuda", dtype=torch.float16)
    ref_v1 = torch.randn_like(ref_k1)
    ref_k2 = torch.randn((1, config.num_key_value_heads, 20, config.head_dim), device="cuda", dtype=torch.float16)
    ref_v2 = torch.randn_like(ref_k2)

    # Prefill writes on layer 0 and layer 23.
    bt1, _ = bm.build_block_tables([1], device="cuda")
    pos1 = torch.arange(0, 15, device="cuda", dtype=torch.long).unsqueeze(0)
    phys1, off1 = cache.compute_slot_mapping(bt1, pos1)

    bt2, _ = bm.build_block_tables([2], device="cuda")
    pos2 = torch.arange(0, 20, device="cuda", dtype=torch.long).unsqueeze(0)
    phys2, off2 = cache.compute_slot_mapping(bt2, pos2)

    for layer_idx in (0, config.num_hidden_layers - 1):
        cache.write_kv(layer_idx, phys1, off1, ref_k1[:, :, :15, :], ref_v1[:, :, :15, :])
        cache.write_kv(layer_idx, phys2, off2, ref_k2, ref_v2)

    # Append 3 decode tokens to seq 1 (crossing block boundary 15 -> 16 -> 17).
    for step_idx in range(15, 18):
        pos, _ = bm.append_slots(seq_id=1, num_new_tokens=1)
        assert pos == step_idx
        bt1_step, _ = bm.build_block_tables([1], device="cuda")
        p_blk, p_off = cache.compute_slot_mapping(
            bt1_step, torch.tensor([pos], device="cuda", dtype=torch.long)
        )
        for layer_idx in (0, config.num_hidden_layers - 1):
            cache.write_kv(
                layer_idx,
                p_blk,
                p_off,
                ref_k1[:, :, pos : pos + 1, :],
                ref_v1[:, :, pos : pos + 1, :],
            )

    # Gather both sequences together into a padded [2, H_kv, 32, d] view and verify exact equality.
    block_tables, context_lens = bm.build_block_tables([1, 2], device="cuda")
    assert tuple(block_tables.shape) == (2, 2)
    assert context_lens.tolist() == [18, 20]

    for layer_idx in (0, config.num_hidden_layers - 1):
        k_g, v_g = cache.gather_kv(layer_idx, block_tables)
        assert tuple(k_g.shape) == (2, config.num_key_value_heads, 32, config.head_dim)
        assert torch.equal(k_g[0, :, :18, :], ref_k1[0])
        assert torch.equal(v_g[0, :, :18, :], ref_v1[0])
        assert torch.equal(k_g[1, :, :20, :], ref_k2[0])
        assert torch.equal(v_g[1, :, :20, :], ref_v2[0])

    print("PagedKVCache scatter/gather roundtrip (non-contiguous + boundary crossing): PASS")


if __name__ == "__main__":
    test_vram_headroom_and_pool_accounting()
    test_interleaved_block_allocation_and_reclamation()
    test_paged_write_and_gather_roundtrip()