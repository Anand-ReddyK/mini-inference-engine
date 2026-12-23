"""Tests and PCIe bandwidth microbenchmarks for SwapManager."""

from __future__ import annotations

import torch

from engine.paged_kv_cache import PagedKVCache
from engine.swap_manager import OutOfHostBlocksError, SwapManager
from models.qwen_config import QwenConfig
from models.qwen_weights import DEFAULT_MODEL_ID, resolve_model_dir


def _load_qwen_config() -> QwenConfig:
    model_dir = resolve_model_dir(DEFAULT_MODEL_ID)
    return QwenConfig.from_dir(model_dir)


def test_roundtrip_and_remapped_blocks() -> None:
    config = _load_qwen_config()
    gpu_cache = PagedKVCache.from_config(config, num_blocks=8, block_size=16)
    swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=16)

    assert swap.host_pool.is_pinned(), "host_pool must be page-locked (pin_memory=True)"
    assert swap.host_pool.shape == (16, 2, 24, 2, 16, 64)
    assert swap.bytes_per_block == 196_608

    src_gpu_blocks = [5, 1, 6, 2]
    torch.manual_seed(42)
    payload = torch.randn(
        (len(src_gpu_blocks), *gpu_cache.pool.shape[1:]),
        device=gpu_cache.device,
        dtype=gpu_cache.dtype,
    )
    for idx, gid in enumerate(src_gpu_blocks):
        gpu_cache.pool[gid].copy_(payload[idx])
    torch.cuda.synchronize()

    host_blocks = swap.swap_out(gpu_cache, src_gpu_blocks, sync=True)
    assert len(host_blocks) == len(src_gpu_blocks)
    assert swap.host_allocator.num_free_blocks == 12

    # Simulate freeing and overwriting the original GPU blocks by another sequence.
    for gid in src_gpu_blocks:
        gpu_cache.pool[gid].fill_(-99.0)

    # Restore into completely different physical GPU block IDs.
    dst_gpu_blocks = [0, 7, 3, 4]
    swap.swap_in(gpu_cache, host_blocks, dst_gpu_blocks, free_host=True, sync=True)

    for idx, gid in enumerate(dst_gpu_blocks):
        assert torch.equal(gpu_cache.pool[gid], payload[idx]), (
            f"Mismatch after swap round-trip at dst_gpu_block={gid}"
        )

    stats = swap.stats()
    assert stats.allocated_host_blocks == 0
    assert stats.free_host_blocks == 16
    assert stats.swap_out_blocks == 4
    assert stats.swap_in_blocks == 4
    print(
        f"[PASS] Round-trip & remapped GPU blocks: 4 blocks ({stats.swap_out_bytes / 1024:.1f} KiB) | "
        f"D2H={stats.swap_out_gbps:.2f} GB/s | H2D={stats.swap_in_gbps:.2f} GB/s"
    )


def test_async_stream_ordering_and_exhaustion() -> None:
    config = _load_qwen_config()
    gpu_cache = PagedKVCache.from_config(config, num_blocks=8, block_size=16)
    swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=4)

    src_blocks = [0, 2, 4]
    torch.manual_seed(7)
    expected = torch.randn(
        (len(src_blocks), *gpu_cache.pool.shape[1:]),
        device=gpu_cache.device,
        dtype=gpu_cache.dtype,
    )
    for idx, gid in enumerate(src_blocks):
        gpu_cache.pool[gid].copy_(expected[idx])

    # Enqueue non-blocking D2H without CPU sync, then immediately overwrite GPU blocks on compute_stream.
    host_blocks = swap.swap_out(gpu_cache, src_blocks, sync=False)
    for gid in src_blocks:
        gpu_cache.pool[gid].zero_()

    # Immediately swap back into different GPU blocks with sync=False, then consume on compute_stream.
    dst_blocks = [1, 3, 5]
    swap.swap_in(gpu_cache, host_blocks, dst_blocks, free_host=True, sync=False)
    torch.cuda.synchronize()

    for idx, gid in enumerate(dst_blocks):
        assert torch.equal(gpu_cache.pool[gid], expected[idx]), (
            f"Stream-ordering race detected on dst_gpu_block={gid}"
        )

    # Atomic host exhaustion check: requesting 5 blocks when only 4 exist must leave allocator clean.
    held_host = swap.swap_out(gpu_cache, [0, 1], sync=True)  # 2 of 4 host blocks used
    try:
        swap.swap_out(gpu_cache, [2, 3, 4], sync=True)
        raise AssertionError("Expected OutOfHostBlocksError")
    except OutOfHostBlocksError:
        pass

    assert swap.host_allocator.num_allocated_blocks == 2
    assert swap.host_allocator.num_free_blocks == 2
    swap.free_host_blocks(held_host)
    assert swap.stats().allocated_host_blocks == 0
    print("[PASS] Async stream ordering (sync=False WAR/RAW safety) & atomic OutOfHostBlocksError")


def benchmark_swap_bandwidth() -> None:
    config = _load_qwen_config()
    max_blocks = 1024
    gpu_cache = PagedKVCache.from_config(config, num_blocks=max_blocks, block_size=16)
    gpu_cache.pool.normal_()
    torch.cuda.synchronize()

    print("\nPCIe Swap Bandwidth Sweep (GTX 1650 SUPER, PCIe Gen 3 x16 peak = 15.75 GB/s):")
    print(
        f"{'Blocks':>6} | {'Size':>9} | {'D2H ms':>8} | {'D2H GB/s':>8} | "
        f"{'H2D ms':>8} | {'H2D GB/s':>8} | {'per block (avg)':>22}"
    )
    print("-" * 78)

    for n_blocks in (1, 8, 16, 64, 128, 256, 512, 1024):
        # Use non-contiguous order to mirror real paged-KV block tables.
        gpu_ids = list(reversed(range(n_blocks)))
        warmup_iters = 5
        bench_iters = 20

        warmup_swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=n_blocks)
        for _ in range(warmup_iters):
            hids = warmup_swap.swap_out(gpu_cache, gpu_ids, sync=True)
            warmup_swap.swap_in(gpu_cache, hids, gpu_ids, free_host=True, sync=True)

        swap = SwapManager.from_gpu_cache(gpu_cache, num_host_blocks=n_blocks)
        for _ in range(bench_iters):
            hids = swap.swap_out(gpu_cache, gpu_ids, sync=True)
            swap.swap_in(gpu_cache, hids, gpu_ids, free_host=True, sync=True)

        st = swap.stats()
        d2h_ms = st.swap_out_ms / bench_iters
        h2d_ms = st.swap_in_ms / bench_iters
        size_mib = (n_blocks * swap.bytes_per_block) / (1024 ** 2)
        ms_per_block = ((d2h_ms + h2d_ms) / 2.0) / n_blocks
        us_per_block = ms_per_block * 1000.0
        print(
            f"{n_blocks:>6} | {size_mib:>6.2f} MiB | {d2h_ms:>8.3f} | {st.swap_out_gbps:>8.2f} | "
            f"{h2d_ms:>8.3f} | {st.swap_in_gbps:>8.2f} | {us_per_block:>11.1f} us ({ms_per_block:.4f} ms)"
        )


def main() -> None:
    test_roundtrip_and_remapped_blocks()
    test_async_stream_ordering_and_exhaustion()
    benchmark_swap_bandwidth()


if __name__ == "__main__":
    main()