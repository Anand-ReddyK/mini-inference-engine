"""Global 16-token paged GPU KV cache pool and scatter/gather operations."""

from __future__ import annotations

import torch

from engine.block_manager import BlockManager
from models.qwen_config import QwenConfig

class PagedKVCache:
    """
    Global 6D paged GPU KV pool:
        [num_blocks, 2, num_layers, num_kv_heads, block_size, head_dim]

    where dim 1 index 0 stores post-RoPE K and index 1 stores V.
    Putting `num_blocks` outer keeps every physical block (`192 KiB`) contiguous
    for single-slice PCIe swaps, while `head_dim` inner keeps loads coalesced.
    """

    def __init__(
        self,
        num_blocks: int,
        num_layers: int,
        num_kv_heads: int,
        block_size: int = 16,
        head_dim: int = 64,
        device = 'cuda',
        dtype: torch.dtype = torch.float16,
    ) -> None:
        if num_blocks <= 0 or num_layers <= 0 or num_kv_heads <= 0 or block_size <= 0 or head_dim <= 0:
            raise ValueError("All PagedKVCache dimensions must be positive.")
        
        self.num_blocks = num_blocks
        self.num_layers = num_layers
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.device = device
        self.dtype = dtype

        self.pool = torch.empty(
            (num_blocks, 2, num_layers, num_kv_heads, block_size, head_dim),
            device=self.device,
            dtype=dtype,
        )
        self.block_manager = BlockManager(num_blocks=num_blocks, block_size=block_size)
    
    @classmethod
    def from_config(
        cls,
        config: QwenConfig,
        num_blocks: int,
        block_size: int = 16,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16
    ) -> PagedKVCache:
        return cls(
            num_blocks=num_blocks,
            num_layers=config.num_hidden_layers,
            num_kv_heads=config.num_key_value_heads,
            block_size=block_size,
            head_dim=config.head_dim,
            device=device,
            dtype=dtype
        )
    
    @classmethod
    def from_vram_headroom(
        cls,
        config: QwenConfig,
        block_size: int = 16,
        reserve_mib: float = 256.0,
        utilization: float = 0.90,
        max_blocks: int | None = None,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> PagedKVCache:
        """Size the global KV block pool dynamically from live free VRAM."""
        if not (0.0 < utilization <= 1.0):
            raise ValueError(f"utilization must be in (0, 1), got {utilization}")
        
        elem_size = torch.empty((), dtype=dtype).element_size()
        bytes_per_block = (
            block_size * 2 * config.num_hidden_layers * config.num_key_value_heads * config.head_dim * elem_size
        )

        target_device = torch.device(device)
        if target_device.type == "cuda":
            torch.cuda.synchronize(target_device)
            torch.cuda.empty_cache()
            free_bytes, _ = torch.cuda.mem_get_info(target_device)
        else:
            raise ValueError(f"from_vram_headroom required a CUDA device, got {device}")
        
        available_bytes = max(0, free_bytes - int(reserve_mib * (1024 ** 2)))
        budget_bytes = int(available_bytes * utilization)
        num_blocks = budget_bytes // bytes_per_block

        if max_blocks is not None:
            num_blocks = min(num_blocks, max_blocks)
        if num_blocks <= 0:
            raise RuntimeError(
                f"Insufficient free VRAM ({free_bytes / (1024**2):.1f} MiB) after "
                f"{reserve_mib:.1f} MiB reserve for even 1 KV block ({bytes_per_block / 1024:.1f} KiB)."
            )
        
        return cls.from_config(
            config=config,
            num_blocks=num_blocks,
            block_size=block_size,
            device=target_device,
            dtype=dtype
        )
    

    def compute_slot_mapping(
        self,
        block_tables: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map `[B]` or `[B, S]` token positions to flat `(phys_blocks, block_offsets)` of shape `[B * S]`."""
        pos_2d = positions.unsqueeze(1) if positions.ndim == 1 else positions
        if pos_2d.ndim != 2 or pos_2d.shape[0] != block_tables.shape[0]:
            raise ValueError(
                f"Incompatible block_tables={tuple(block_tables.shape)} and positions={tuple(positions.shape)}"
            )
        
        bsz = pos_2d.shape[0]
        logical_blocks = pos_2d // self.block_size
        block_offsets = pos_2d % self.block_size
        batch_idx = torch.arange(bsz, device=block_tables.device, dtype=torch.long).unsqueeze(1)
        phys_blocks = block_tables[batch_idx, logical_blocks]
        return phys_blocks.reshape(-1), block_offsets.reshape(-1)
    
    def write_kv(
        self,
        layer_idx: int,
        phys_blocks: torch.Tensor,
        block_offsets: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> None:
        """Scatter `[B, H_kv, S, head_dim]` K and V into physical blocks at `(phys_blocks, block_offsets)`."""
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.num_layers}]")
        if k.shape != v.shape or k.ndim != 4:
            raise ValueError(f"Expected matching 4D K/V tensors, got {tuple(k.shape)} and {tuple(v.shape)}")
        
        k_flat = k.permute(0, 2, 1, 3).reshape(-1, self.num_kv_heads, self.head_dim)
        v_flat = v.permute(0, 2, 1, 3).reshape(-1, self.num_kv_heads, self.head_dim)
        if k_flat.shape[0] != phys_blocks.shape[0]:
            raise ValueError(f"Token count mismatch: K/V has {k_flat.shape[0]} tokens, mapping has {phys_blocks.shape[0]}")
        
        self.pool[phys_blocks, 0, layer_idx, :, block_offsets, :] = k_flat
        self.pool[phys_blocks, 1, layer_idx, :, block_offsets, :] = v_flat
    
    def gather_kv(self, layer_idx: int, block_tables: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather physical blocks into `[B, H_kv, max_blocks * block_size, head_dim]` views for PyTorch attention."""
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx={layer_idx} out of range [0, {self.num_layers}]")
        
        if block_tables.ndim != 2:
            raise ValueError(f"Expected 2D block_tables [B, max_blocks], got {tuple(block_tables.shape)}")
        
        bsz, max_blocks = block_tables.shape
        kv_len = max_blocks * self.block_size

        # pool[block_tabels, k/v, layer_idx] -> [B, max_blocks, H_kv, block_size, head_dim]
        k = self.pool[block_tables, 0, layer_idx].permute(0, 2, 1, 3, 4).reshape(
            bsz, self.num_kv_heads, kv_len, self.head_dim
        )
        v = self.pool[block_tables, 1, layer_idx].permute(0, 2, 1, 3, 4).reshape(
            bsz, self.num_kv_heads, kv_len, self.head_dim
        )
        return k, v

    def bytes_per_token(self) -> int:
        return 2 * self.num_layers * self.num_kv_heads * self.head_dim * self.pool.element_size()
    
    def bytes_per_block(self) -> int:
        return self.block_size * self.bytes_per_token()

    def memory_bytes(self) -> int:
        return self.pool.numel() * self.pool.element_size()

    def used_bytes(self) -> int:
        stats = self.block_manager.fragmentation_stats()
        return int(stats["live_tokens"]) * self.bytes_per_token()

    def allocated_block_bytes(self) -> int:
        stats = self.block_manager.fragmentation_stats()
        return int(stats["allocated_blocks"]) * self.bytes_per_block()