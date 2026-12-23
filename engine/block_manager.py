"""Virtual-to-physical KV block allocator and per-sequence block table manager."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

class OutOfKVBlocksError(RuntimeError):
    """Raised when the physical KV block has insufficent free blocks."""


class BlockAllocator:
    """O(1) LIFO free-list allocator for fixed-size physical KV blocks."""

    def __init__(self, num_blocks: int) -> None:
        if num_blocks <= 0:
            raise ValueError(f"num_blocks must be positive, got {num_blocks}")
        
        self.num_blocks = num_blocks
        # Storing in reverse so .pop() hands out 0, 1, 2... (cleaner debugging)
        self._free_blocks: list[int] = list(range(num_blocks-1, -1, -1))
        self._allocated: set[int] = set()
    
    @property
    def num_free_blocks(self) -> int:
        return len(self._free_blocks)
    
    @property
    def num_allocated_blocks(self) -> int:
        return len(self._allocated)
    
    def allocate(self, count: int = 1) -> list[int]:
        """Atomically allocates 'count' physical block IDs or raise OutOfKVBlocksError"""
        if count < 0:
            raise ValueError(f"count must be non-negative, got {count}")
        if count == 0:
            return []
        if len(self._free_blocks) < count:
            raise OutOfKVBlocksError(f"Requested {count} KV blocks, but only {len(self._free_blocks)}/{self.num_blocks} free.")
        
        blocks = [self._free_blocks.pop() for _ in range(count)]
        self._allocated.update(blocks)
        return blocks
    
    def free(self, block_ids: list[int]) -> None:
        """Returns physical block IDs to the free stack."""
        for bid in block_ids:
            if bid not in self._allocated:
                raise ValueError(f"Cannot free unallocated or invalid block_id={bid}")
        
        for bid in block_ids:
            self._allocated.remove(bid)
            self._free_blocks.append(bid)


@dataclass
class SequenceBlocks:
    """Logical-to-physical KV block table and live token count for one sequence."""

    seq_id: int
    block_table: list[int] = field(default_factory=list)
    context_len: int = 0

    def num_blocks(self) -> int:
        return len(self.block_table)
    
    def wasted_slots(self, block_size: int) -> int:
        return (len(self.block_table) * block_size) - self.context_len


class BlockManager:
    """Manages per-sequence block tables over a shared physical BlockAllocator."""

    def __init__(self, num_blocks: int, block_size: int = 16) -> None:
        if block_size <= 0:
            raise ValueError(f"block_size must be positive, got {block_size}")
        
        self.block_size = block_size
        self.allocator = BlockAllocator(num_blocks)
        self._sequences: dict[int, SequenceBlocks] = {}
    
    def _blocks_needed(self, num_tokens: int) -> int:
        if num_tokens <= 0:
            return 0
        
        return (num_tokens + self.block_size - 1) // self.block_size
    
    def can_allocate(self, num_tokens: int) -> bool:
        return self.allocator.num_free_blocks >= self._blocks_needed(num_tokens)
    
    def allocate_sequence(self, seq_id: int, num_tokens: int) -> SequenceBlocks:
        """Reserve initial blocks for a new sequence of `num_tokens` prompt tokens."""
        if seq_id in self._sequences:
            raise ValueError(f"seq_id={seq_id} is already registered")
        if num_tokens < 0:
            raise ValueError(f"num_tokens must be non-negative, got {num_tokens}")
        
        blocks = self.allocator.allocate(self._blocks_needed(num_tokens))
        seq = SequenceBlocks(seq_id=seq_id, block_table=blocks, context_len=num_tokens)
        self._sequences[seq_id] = seq
        return seq
    
    def append_slots(self, seq_id: int, num_new_tokens: int = 1) -> tuple[int, SequenceBlocks]:
        """
        Advaqnce sequence length by `num_new_tokens`, allocating blocks only on boundary crossing.
        Returns `(start_pos, updated_seq_blocks)` where `start_pos` is the write offset before append.
        """
        if num_new_tokens < 0:
            raise ValueError(f"num_new_tokens must be non-negative, got {num_new_tokens}")
        
        seq = self._sequences[seq_id]

        start_pos = seq.context_len
        new_len = start_pos + num_new_tokens
        needed_total = self._blocks_needed(new_len)
        additional = needed_total - len(seq.block_table)

        if additional > 0:
            new_blocks = self.allocator.allocate(additional)
            seq.block_table.extend(new_blocks)
        
        seq.context_len = new_len
        return start_pos, seq

    def blocks_needed_for_append(self, seq_id: int, num_new_tokens: int = 1) -> int:
        """Return additional physical GPU blocks needed to append `num_new_tokens`."""
        if num_new_tokens < 0:
            raise ValueError(f"num_new_tokens must be non-negative, got {num_new_tokens}")
        seq = self.get_sequence(seq_id)
        return max(0, self._blocks_needed(seq.context_len + num_new_tokens) - len(seq.block_table))

    def restore_sequence(
        self,
        seq_id: int,
        num_blocks: int,
        context_len: int,
    ) -> SequenceBlocks:
        """Allocate `num_blocks` fresh GPU blocks for a swapped sequence returning from host RAM."""
        if seq_id in self._sequences:
            raise ValueError(f"seq_id={seq_id} is already registered")
        if context_len < 0:
            raise ValueError(f"context_len must be non-negative, got {context_len}")

        expected_blocks = self._blocks_needed(context_len)
        if num_blocks != expected_blocks:
            raise ValueError(
                f"num_blocks={num_blocks} does not match context_len={context_len} (expected {expected_blocks})"
            )

        blocks = self.allocator.allocate(num_blocks)
        seq = SequenceBlocks(seq_id=seq_id, block_table=blocks, context_len=context_len)
        self._sequences[seq_id] = seq
        return seq
    
    def free_sequence(self, seq_id: int) -> None:
        """Immediately reclaim all physical blocks held by `seq_id`."""
        seq = self._sequences.pop(seq_id, None)
        if seq is None:
            raise KeyError(f"Unknown seq_id={seq_id}")
        self.allocator.free(seq.block_table)
    
    def get_sequence(self, seq_id: int) -> SequenceBlocks:
        seq = self._sequences.get(seq_id)
        if seq is None:
            raise KeyError(f"Unknown seq_id={seq_id}")
        return seq
    
    def build_block_tables(
        self,
        seq_ids: list[int],
        device: str | torch.device = "cuda"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build padded `[B, max_blocks]` int32 block_tabels and `[B]` int32 context_lens."""
        if not seq_ids:
            raise ValueError("seq_ids must not be empty")
        seqs = [self.get_sequence(sid) for sid in seq_ids]
        max_blocks = max(seq.num_blocks() for seq in seqs)

        # Pad shoeter block tables with 0; attention masks out positions >= context_lens[i]
        rows = [
            seq.block_table + [0] * (max_blocks - len(seq.block_table))
            for seq in seqs
        ]
        lens = [seq.context_len for seq in seqs]

        blocks_tabels = torch.tensor(rows, device=device, dtype=torch.int32)
        context_lens = torch.tensor(lens, device=device, dtype=torch.int32)
        return blocks_tabels, context_lens
    
    def fragmentation_stats(self) -> dict[str, float | int]:
        """Summarize physical pool usage and per-sequence internal fragmentation."""
        live_tokens = sum(seq.context_len for seq in self._sequences.values())
        allocated_blocks = self.allocator.num_allocated_blocks
        allocated_slots = allocated_blocks * self.block_size
        wasted_slots = allocated_slots - live_tokens
        internal_frag_pct = (wasted_slots / allocated_slots * 100.0) if allocated_slots >0 else 0.0
        pool_util_pct = (allocated_blocks / self.allocator.num_blocks) * 100.0

        return {
            "active_sequences": len(self._sequences),
            "allocated_blocks": allocated_blocks,
            "free_blocks": self.allocator.num_free_blocks,
            "total_blocks": self.allocator.num_blocks,
            "live_tokens": live_tokens,
            "allocated_slots": allocated_slots,
            "wasted_slots": wasted_slots,
            "internal_frag_pct": internal_frag_pct,
            "pool_util_pct": pool_util_pct,
        }