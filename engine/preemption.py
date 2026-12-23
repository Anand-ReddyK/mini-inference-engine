"""LIFO victim preemption and FIFO swap-in coordination for PagedKVCache."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from engine.paged_kv_cache import PagedKVCache
from engine.swap_manager import SwapManager

class InsufficientKVPoolError(RuntimeError):
    """Raise when a single sequence requires more blocks than the entire GPU KV pool."""


@dataclass(frozen=True)
class SwappedSequenceState:
    """Host-resident KV metadata needed to restore a preempted sequence."""

    seq_id: int
    host_block_ids: list[int]
    context_len: int

    @property
    def num_blocks(self) -> int:
        return len(self.host_block_ids)

@dataclass(frozen=True)
class PreemptionStats:
    """Cumulative preemption and restoration counters."""

    preemptions: int
    restores: int
    currently_swapped: int
    blocks_swapped_out: int
    blocks_swapped_in: int


class PreemptionManager:
    """
    Coordinates GPU<->Host KV preemption using:
      - LIFO victim selection (evict newest/tail running sequences so oldest finish first)
      - FIFO restoration (swap in oldest preempted sequence once GPU headroom allows)
    """

    def __init__(self, gpu_cache: PagedKVCache, swap_manager: SwapManager) -> None:
        self.gpu_cache = gpu_cache
        self.swap_manager = swap_manager
        self._swapped: deque[SwappedSequenceState] = deque()
        self._swapped_ids: set[int] = set()

        self._preemptions = 0
        self._restores = 0
        self._blocks_swapped_out = 0
        self._blocks_swapped_in = 0

    @property
    def swapped_count(self) -> int:
        return len(self._swapped)

    @property
    def has_swapped(self) -> bool:
        return bool(self._swapped)

    def swapped_seq_ids(self) -> list[int]:
        return [item.seq_id for item in self._swapped]

    def next_restore_blocks(self) -> int:
        """Number of GPU blocks needed to restore the next swapped sequence, or 0 if empty."""
        return self._swapped[0].num_blocks if self._swapped else 0

    def preempt_sequence(self, seq_id: int, sync: bool = True) -> SwappedSequenceState:
        """Swap out `seq_id` from GPU VRAM to pinned host RAM and free its GPU blocks."""
        if seq_id in self._swapped_ids:
            raise ValueError(f"seq_id={seq_id} is already swapped out")

        bm = self.gpu_cache.block_manager
        seq = bm.get_sequence(seq_id)
        gpu_blocks = list(seq.block_table)
        context_len = seq.context_len

        host_blocks = self.swap_manager.swap_out(self.gpu_cache, gpu_blocks, sync=sync)
        bm.free_sequence(seq_id)

        state = SwappedSequenceState(
            seq_id=seq_id,
            host_block_ids=host_blocks,
            context_len=context_len,
        )
        self._swapped.append(state)
        self._swapped_ids.add(seq_id)
        self._preemptions += 1
        self._blocks_swapped_out += len(gpu_blocks)
        return state

    def ensure_free_blocks(
        self,
        required_blocks: int,
        running_seq_ids: list[int],
        protected_seq_ids: set[int] | None = None,
        sync: bool = True
    ) -> list[SwappedSequenceState]:
        """
        Preempt tail sequences from `running_seq_ids` until at least `required_blocks`
        GPU blocks are free. Never evicts IDs in `protected_seq_ids`.
        """
        if required_blocks <= 0:
            return []

        bm = self.gpu_cache.block_manager
        if bm.allocator.num_free_blocks >= required_blocks:
            return []

        protected = protected_seq_ids or set()
        victims = [sid for sid in reversed(running_seq_ids) if sid not in protected]

        preempted: list[SwappedSequenceState] = []
        for victim_id in victims:
            if bm.allocator.num_free_blocks >= required_blocks:
                break
            preempted.append(self.preempt_sequence(victim_id, sync=sync))

        if bm.allocator.num_free_blocks < required_blocks:
            raise InsufficientKVPoolError(
                f"Need {required_blocks} GPU KV blocks, only {bm.allocator.num_free_blocks}/"
                f"{self.gpu_cache.num_blocks} free after preempting {len(preempted)} sequence(s)."
            )
        return preempted

    def can_restore_next(self, headroom_blocks: int = 0) -> bool:
        """Return True if enough GPU blocks are free to restore the oldest swapped sequence."""
        if not self._swapped:
            return False
        needed = self._swapped[0].num_blocks + max(0, headroom_blocks)
        return self.gpu_cache.block_manager.allocator.num_free_blocks >= needed

    def restore_next(
        self,
        headroom_blocks: int = 0,
        sync: bool = True,
    ) -> SwappedSequenceState | None:
        """Restore the oldest swapped sequence back into fresh GPU blocks if headroom allows."""
        if not self.can_restore_next(headroom_blocks=headroom_blocks):
            return None

        state = self._swapped[0]
        bm = self.gpu_cache.block_manager
        restored_seq = bm.restore_sequence(
            seq_id=state.seq_id,
            num_blocks=state.num_blocks,
            context_len=state.context_len,
        )
        self.swap_manager.swap_in(
            self.gpu_cache,
            host_block_ids=state.host_block_ids,
            gpu_block_ids=restored_seq.block_table,
            free_host=True,
            sync=sync,
        )

        self._swapped.popleft()
        self._swapped_ids.remove(state.seq_id)
        self._restores += 1
        self._blocks_swapped_in += state.num_blocks
        return state

    def free_all_swapped(self) -> None:
        """Release all host blocks held by swapped sequences (cleanup on abort/reset)."""
        while self._swapped:
            state = self._swapped.popleft()
            self._swapped_ids.discard(state.seq_id)
            self.swap_manager.free_host_blocks(state.host_block_ids)

    def stats(self) -> PreemptionStats:
        return PreemptionStats(
            preemptions=self._preemptions,
            restores=self._restores,
            currently_swapped=len(self._swapped),
            blocks_swapped_out=self._blocks_swapped_out,
            blocks_swapped_in=self._blocks_swapped_in,
        )