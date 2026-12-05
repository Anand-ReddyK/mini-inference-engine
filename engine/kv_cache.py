"""pre-allocated contiguous KV cache for single-stream and static-batch inference."""

from __future__ import annotations

import torch

from models.qwen_config import QwenConfig

class ContiguousKVCache:
    """
    Pre-allocated 6D GPU KV buffer:
                   [k, v]
                     ^
                     |
        [num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim]
    where dim 1 index 0 stores post-RoPE and index 1 stores V.
    """

    def __init__(
            self,
            num_layers: int,
            batch_size: int,
            num_kv_heads: int,
            max_seq_len: int,
            head_dim: int,
            device: str | torch.device = "cuda",
            dtype: torch.dtype = torch.float16
        ) -> None:
        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.seq_len = 0

        # torch.empty avoids zero-filling unused tail slots. Attention only slices [:end_pos]
        self.buffer = torch.empty(
            (num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim),
            device=device,
            dtype=dtype
        )
    
    @classmethod
    def from_config(
            cls,
            config: QwenConfig,
            batch_size: int = 1,
            max_seq_len: int = 2048,
            device: str | torch.device = "cuda",
            dtype: torch.dtype = torch.float16
        ) -> ContiguousKVCache:
        return cls (
            num_layers=config.num_hidden_layers,
            batch_size=batch_size,
            num_kv_heads=config.num_key_value_heads,
            max_seq_len=max_seq_len,
            head_dim=config.head_dim,
            device=device,
            dtype=dtype
        )
    
    def update(
            self,
            layer_idx: int,
            k: torch.Tensor,
            v: torch.Tensor,
            start_pos: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write new [B, H_kv, S, d] K/V slice at start_pos and return [B, H_kv, end_pos, d] views."""
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.num_layers}]")
        if k.shape != v.shape or k.ndim != 4:
            raise ValueError(f"Expected matching 4D K/V tensors, got {tuple(k.shape)} and {tuple(v.shape)}")
        
        bsz, n_kv, incoming_len, h_dim = k.shape
        if (bsz, n_kv, h_dim) != (self.batch_size, self.num_kv_heads, self.head_dim):
            raise ValueError(
                f"K/V shape {(bsz, n_kv, incoming_len, h_dim)} incompatible with cache "
                f"batch={self.batch_size}, kv_heads={self.num_kv_heads}, head_dim={self.head_dim}"
            )
        
        end_pos = start_pos + incoming_len
        if start_pos < 0 or end_pos > self.max_seq_len:
            raise ValueError(f"KV cache overflow: range [{start_pos}, {end_pos}) exceeds max_seq_len={self.max_seq_len}")
        
        # In-place copy into the pre-allocated GPU slab (no new VRAM allocation)
        self.buffer[layer_idx, 0, :, :, start_pos:end_pos, :] = k
        self.buffer[layer_idx, 1, :, :, start_pos:end_pos, :] = v

        # Idempotent across all layers 0..num_layers-1 for the same forward pass
        self.seq_len = end_pos

        # Zero-copy views of all active positions [0 : end_pos] (contiguous along head_dim)
        return (
            self.buffer[layer_idx, 0, :, :, :end_pos, :],
            self.buffer[layer_idx, 1, :, :, :end_pos, :]
        )
    
    def get_kv(self, layer_idx: int, end_pos: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Return active [B, H_kv, length, d] K/V views without modifying the cache."""
        length = self.seq_len if end_pos is None else end_pos
        if not (0 <= length <= self.max_seq_len):
            raise ValueError(f"Invalid end_pos={length} for max_seq_len={self.max_seq_len}")
        
        return (
            self.buffer[layer_idx, 0, :, :, :length, :],
            self.buffer[layer_idx, 1, :, :, :length, :]
        )
    
    def bytes_per_token(self) -> int:
        """Exact KV bytes per token for one sequence across all layers."""
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.buffer.element_size()
    
    def memory_bytes(self) -> int:
        """Total GPU bytes reserved by the full pre-allocated buffer."""
        return self.buffer.numel() * self.buffer.element_size()
    
    def used_bytes(self) -> int:
        """Bytes holding live tokens across the current batch."""
        return self.seq_len * self.batch_size * self.bytes_per_token()
    
    def utilization(self) -> float:
        """Fraction of pre-allocated sequence slots currently populated."""
        return self.seq_len / self.max_seq_len
    
    def reset(self) -> None:
        """Logically clear cached sequence positions in O(1) without freeing VRAM."""
        self.seq_len = 0