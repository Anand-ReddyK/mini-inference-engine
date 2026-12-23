"""Pinned CPU host-RAM KV block pool and sync CUDA PCIe swap manager."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from engine.block_manager import BlockAllocator, OutOfKVBlocksError
from engine.paged_kv_cache import PagedKVCache

class OutOfHostBlocksError(RuntimeError):
    """Raised when the pinned CPU host-RAM KV block pool is exhausted."""

@dataclass(frozen=True)
class SwapStats:
    """Cumulative PCIe block-swap counts, bytes, latency, and effective bandwidth."""

    num_host_blocks: int
    free_host_blocks: int
    allocated_host_blocks: int
    host_pool_bytes: int
    swap_out_calls: int
    swap_out_blocks: int
    swap_out_bytes: int
    swap_out_ms: float
    swap_in_calls: int
    swap_in_blocks: int
    swap_in_bytes: int
    swap_in_ms: float

    @property
    def swap_out_gbps(self) -> float:
        if self.swap_out_ms <= 0.0:
            return 0.0
        return (self.swap_out_bytes / 1e9) / (self.swap_out_ms / 1e3)

    @property
    def swap_in_gbps(self) -> float:
        if self.swap_in_ms <= 0.0:
            return 0.0
        return (self.swap_in_bytes / 1e9) / (self.swap_in_ms / 1e3)


class SwapManager:
    """
    Manages a bounded page-locked CPU KV block pool and async DMA transfers
    between GPU `PagedKVCache.pool` and pinned host RAM on a dedicated CUDA stream.
    """

    def __init__(
        self,
        num_host_blocks: int,
        num_layers: int,
        num_kv_heads: int,
        block_size: int = 16,
        head_dim: int = 64,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cuda"
    ) -> None:
        if num_host_blocks <= 0:
            raise ValueError(f"num_host_blocks must be > 0, got {num_host_blocks}")

        target_device = torch.device(device)
        if target_device.type != "cuda":
            raise ValueError(f"SwapManager device must be CUDA, got {target_device}")

        self.device = target_device
        self.num_host_blocks = num_host_blocks
        self.block_shape = (2, num_layers, num_kv_heads, block_size, head_dim)
        self.dtype = dtype

        # pin_memory=True invokes cudaHostAlloc so GPU DMA reads/writes directly over PCIe
        # without OS page relocation or synchronous driver staging copies.
        self.host_pool = torch.empty(
            (num_host_blocks, *self.block_shape),
            device="cpu",
            dtype=self.dtype,
            pin_memory=True
        )
        self.bytes_per_block = (
            self.host_pool[0].numel() * self.host_pool.element_size()
        )
        self.host_allocator = BlockAllocator(num_host_blocks)
        self.copy_stream = torch.cuda.Stream(device=self.device)

        self._swap_out_calls = 0
        self._swap_out_blocks = 0
        self._swap_out_ms = 0.0
        self._swap_in_calls = 0
        self._swap_in_blocks = 0
        self._swap_in_ms = 0.0
        self._pending_out_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        self._pending_in_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []


    @classmethod
    def from_gpu_cache(
        cls,
        gpu_cache: PagedKVCache,
        num_host_blocks: int = 512,
    ) -> SwapManager:
        """Create a SwapManager whose host block shape and dtype match `gpu_cache`."""
        return cls(
            num_host_blocks=num_host_blocks,
            num_layers=gpu_cache.num_layers,
            num_kv_heads=gpu_cache.num_kv_heads,
            block_size=gpu_cache.block_size,
            head_dim=gpu_cache.head_dim,
            dtype=gpu_cache.dtype,
            device=gpu_cache.device
        )

    def _validate_gpu_cache(self, gpu_cache: PagedKVCache) -> None:
        if gpu_cache.pool.shape[1:] != self.block_shape or gpu_cache.dtype != self.dtype:
            raise ValueError(
                f"GPU pool block shape/dtype {(tuple(gpu_cache.pool.shape[1:]), gpu_cache.dtype)} "
                f"does not match host pool {(self.block_shape, self.dtype)}"
            )

    def _validate_block_ids(self, block_ids: list[int], limit: int, label: str) -> None:
        for bid in block_ids:
            if not (0 <= bid < limit):
                raise IndexError(f"{label} block_id={bid} out of range [0, {limit})")

    def _flush_timings(self) -> None:
        for start_ev, end_ev in self._pending_out_events:
            end_ev.synchronize()
            self._swap_out_ms += start_ev.elapsed_time(end_ev)
        self._pending_out_events.clear()

        for start_ev, end_ev in self._pending_in_events:
            end_ev.synchronize()
            self._swap_in_ms += start_ev.elapsed_time(end_ev)
        self._pending_in_events.clear()

    def swap_out(
        self,
        gpu_cache: PagedKVCache,
        gpu_block_ids: list[int],
        sync: bool = True
    ) -> list[int]:
        """
        Copy `gpu_block_ids` from GPU VRAM into newly allocated pinned host blocks.
        Returns the matching `host_block_ids` in the same logical block order.
        """
        self._validate_gpu_cache(gpu_cache)
        if not gpu_block_ids:
            return []
        self._validate_block_ids(gpu_block_ids, gpu_cache.num_blocks, "GPU")

        try:
            host_block_ids = self.host_allocator.allocate(len(gpu_block_ids))
        except OutOfKVBlocksError as exc:
            raise OutOfHostBlocksError(str(exc)) from exc

        compute_stream = torch.cuda.current_stream(device=self.device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        # Wait for prior GPU KV writes on compute_stream before starting D2H DMA
        self.copy_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self.copy_stream):
            start_ev.record()
            for gid, hid in zip(gpu_block_ids, host_block_ids):
                self.host_pool[hid].copy_(gpu_cache.pool[gid], non_blocking=True)
            end_ev.record(self.copy_stream)

        # Prevent subsequent GPU writes on compute_stream from overwriting recycled GPU blocks early.
        compute_stream.wait_stream(self.copy_stream)

        self._swap_out_calls += 1
        self._swap_out_blocks += len(gpu_block_ids)
        if sync:
            end_ev.synchronize()
            self._swap_out_ms += start_ev.elapsed_time(end_ev)
        else:
            self._pending_out_events.append((start_ev, end_ev))

        return host_block_ids


    def swap_in(
        self,
        gpu_cache: PagedKVCache,
        host_block_ids: list[int],
        gpu_block_ids: list[int],
        free_host: bool = True,
        sync: bool = True
    ) -> None:
        """
        Copy `host_block_ids` from pinned CPU RAM into `gpu_block_ids` on GPU.
        Optionally frees `host_blocks_ids` once enqueued on the FIFO copy stream.
        """
        self._validate_gpu_cache(gpu_cache)
        if len(host_block_ids) != len(gpu_block_ids):
            raise ValueError(
                f"Length mismatch: host_block_ids={len(host_block_ids)} vs gpu_block_ids={len(gpu_block_ids)}"
            )

        if not host_block_ids:
            return

        self._validate_block_ids(host_block_ids, self.num_host_blocks, "Host")
        self._validate_block_ids(gpu_block_ids, gpu_cache.num_blocks, "GPU")

        compute_stream = torch.cuda.current_stream(device=self.device)
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        # Ensure any earlier GPU use of target gpu_block_ids finished before H2D overwrites them.
        self.copy_stream.wait_stream(compute_stream)
        with torch.cuda.stream(self.copy_stream):
            start_ev.record(self.copy_stream)
            for hid, gid in zip(host_block_ids, gpu_block_ids):
                gpu_cache.pool[gid].copy_(self.host_pool[hid], non_blocking=True)
            end_ev.record(self.copy_stream)

        # Attention on compute_stream must wait until H2D lands in gpu_cache.pool.
        compute_stream.wait_stream(self.copy_stream)

        if free_host:
            # Safe even with sync=False because future swap_outs use this same FIFO copy_stream.
            self.host_allocator.free(host_block_ids)

        self._swap_in_calls += 1
        self._swap_in_blocks += len(gpu_block_ids)
        if sync:
            end_ev.synchronize()
            self._swap_in_ms += start_ev.elapsed_time(end_ev)
        else:
            self._pending_in_events.append((start_ev, end_ev))


    def free_host_blocks(self, host_block_ids: list[int]) -> None:
        """Release host blocks belonging to a finished or cancelled swapped sequence."""
        if host_block_ids:
            self.host_allocator.free(host_block_ids)

    def stats(self) -> SwapStats:
        """Synchronize pending DMA events and return cumulative swap telemetry."""
        self._flush_timings()
        return SwapStats(
            num_host_blocks=self.num_host_blocks,
            free_host_blocks=self.host_allocator.num_free_blocks,
            allocated_host_blocks=self.host_allocator.num_allocated_blocks,
            host_pool_bytes=self.host_pool.numel() * self.host_pool.element_size(),
            swap_out_calls=self._swap_out_calls,
            swap_out_blocks=self._swap_out_blocks,
            swap_out_bytes=self._swap_out_blocks * self.bytes_per_block,
            swap_out_ms=self._swap_out_ms,
            swap_in_calls=self._swap_in_calls,
            swap_in_blocks=self._swap_in_blocks,
            swap_in_bytes=self._swap_in_blocks * self.bytes_per_block,
            swap_in_ms=self._swap_in_ms,
        )