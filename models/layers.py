"""Stateless Qwen2.5 Transformer building blocks for inference"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from kernels.linear import linear_fp16

from engine.kv_cache import ContiguousKVCache
from engine.paged_kv_cache import PagedKVCache
from .qwen_weights import LayerWeights

def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Root Mean Square Layer Normalization with FP32 variance accumulation."""
    x_fp32 = x.float()
    inv_rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x_fp32 * inv_rms).to(x.dtype) * weight

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Split last dim in half: [x1, x2] -> [-x2, x1] (HF/Qwen2 RoPE convention)."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

class RotaryEmbedding:
    """Precomputed and dynamically grown RoPE cos/sin table."""

    def __init__(
            self,
            head_dim: int,
            rope_theta: float,
            device: torch.device,
            dtype: torch.dtype,
            initial_max_seq_len: int = 2048,
        ) -> None:
        self.head_dim = head_dim
        self.rope_theta = rope_theta
        self.device = device
        self.dtype = dtype

        # Keep inverse frequencies in FP32 so high rope_theta (1e6) stays accurate.
        exponent = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
        self.inv_freq = 1.0 / (rope_theta ** exponent) # [head_dim // 2]

        self._cos: torch.Tensor
        self._sin: torch.Tensor
        self._build_cache(initial_max_seq_len)
    
    def _build_cache(self, max_seq_len: int) -> None:
        positions = torch.arange(max_seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(positions, self.inv_freq)   # [max_seq_len, head_dim // 2]
        emb = torch.cat((freqs, freqs), dim=-1)         # [max_seq_len, head_dim]
        self._cos = emb.cos().to(self.dtype)
        self._sin = emb.sin().to(self.dtype)
    
    def get_cos_sin(self, seq_len: int, start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos, sin for [start_pos, start_pos + seq_len] broadcastable to [B, num_heads, seq_len, head_dim]"""
        end_pos = start_pos + seq_len
        if end_pos > self._cos.shape[0]:
            self._build_cache(end_pos)
        cos = self._cos[start_pos:end_pos].unsqueeze(0).unsqueeze(0) # [1, 1, T, head_dim]
        sin = self._sin[start_pos:end_pos].unsqueeze(0).unsqueeze(0)
        return cos, sin
    
    def get_cos_sin_positions(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cos, sin for `[B]` or `[B, S]` positions shaped `[B, 1, S, head_dim]`."""
        pos_2d = positions.unsqueeze(1) if positions.ndim == 1 else positions
        if pos_2d.ndim != 2:
            raise ValueError(f"Expected 1D [B] or 2D [B, S] positions, got {tuple(positions.shape)}")

        max_pos = int(pos_2d.max().item()) + 1
        if max_pos > self._cos.shape[0]:
            self._build_cache(max_pos)

        cos = self._cos[pos_2d].unsqueeze(1)  # [B, 1, S, head_dim]
        sin = self._sin[pos_2d].unsqueeze(1)
        return cos, sin


def apply_rope(
        q: torch.Tensor,
        k: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate Q and K tensors in-place of positions; V stays unrotated."""
    q_rot = (q * cos) + (_rotate_half(q) * sin)
    k_rot = (k * cos) + (_rotate_half(k) * sin)
    return q_rot, k_rot


def grouped_query_attention(
        x: torch.Tensor,
        layer: LayerWeights,
        cos: torch.Tensor,
        sin: torch.Tensor,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        chunk_size: int = 512,
    ) -> torch.Tensor:
    """Full-sequence casual Grouped_Query Attention (no KV cache)."""
    bsz, seq_len, hidden_size = x.shape
    gqa_group_size = num_heads // num_kv_heads

    # 1. QKV linear projections: [B, T, D] -> [B, H, T, d]
    q = F.linear(x, layer.q_proj, layer.q_bias)
    k = F.linear(x, layer.k_proj, layer.k_bias)
    v = F.linear(x, layer.v_proj, layer.v_bias)

    q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)
    k = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    # 2. Apply RoPE to Q and K
    q, k = apply_rope(q, k, cos, sin)

    # 3. Expand KV heads to match Q heads (7:1 for Qwen2.5-0.5B)
    if gqa_group_size > 1:
        k = k.repeat_interleave(gqa_group_size, dim=1)
        v = v.repeat_interleave(gqa_group_size, dim=1)
    
    # 4. Scaled casual attention: [B, H_q, T, d] @ [B, H_q, d, T] -> [B, H_q, T, T]
    # Chunked along query rows to bound VRAM
    scale = 1.0 / math.sqrt(head_dim)
    attn_out = torch.empty_like(q)
    for q_start in range(0, seq_len, chunk_size):
        q_end = min(q_start + chunk_size, seq_len)
        q_chunk = q[:, :, q_start:q_end, :]
        k_slice = k[:, :, :q_end, :]
        v_slice = v[:, :, :q_end, :]
        scores = torch.matmul(q_chunk, k_slice.transpose(-2, -1)) * scale

        # Upper triangle (j > i) masked to -inf; diagonal stays valid so softmax never gets all -inf.
        casual_mask = torch.triu(
            torch.ones((q_end - q_start, q_end), device=x.device, dtype=torch.bool),
            diagonal=1,
        )
        scores = scores.masked_fill_(casual_mask, float('-inf'))

        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out[:, :, q_start:q_end, :] = torch.matmul(probs, v_slice)

    # 5. Merge heads and project back to hidden_size (Qwen2.5 o_proj has no bias)
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_size)
    return F.linear(attn_out, layer.o_proj)


def cached_grouped_query_attention(
        x: torch.Tensor,
        layer: LayerWeights,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: ContiguousKVCache,
        layer_idx: int,
        start_pos: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int
    ) -> torch.Tensor:
    """KV-cached Groupred-Query Attention supporting both prefill (S > 1) and decode (S == 1)."""
    bsz, seq_len, hidden_size = x.shape
    gqa_group_size = num_heads // num_kv_heads

    # 1. Project Q, K, V only for the incoming 'seq_len' tokens.
    q = F.linear(x, layer.q_proj, layer.q_bias)
    k = F.linear(x, layer.k_proj, layer.k_bias)
    v = F.linear(x, layer.v_proj, layer.v_bias)

    q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)       # [B, H_q, S, d]
    k = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)
    v = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    # 2. Rotate only incoming Q and K at absolute positions [start_pos : start_pos + S].
    q, k = apply_rope(q, k, cos, sin)

    # 3. Store post-RoPE K and V in cache, then read all active history [0: total_len]
    k_all, v_all = kv_cache.update(layer_idx, k, v, start_pos=start_pos)
    total_len = k_all.shape[2]

    # 4. Expand KV heads to match Q heads (7:1 for Qwen2.5-0.5B).
    if gqa_group_size > 1:
        k_all = k_all.repeat_interleave(gqa_group_size, dim=1)
        v_all = v_all.repeat_interleave(gqa_group_size, dim=1)
    
    # 5. Scaled dot-product attetion: [B, H_q, S, d] @ [B, H_q, d, total_len] -> [B, H_q, S, total_len]
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k_all.transpose(-2, -1)) * scale

    # Decode (S == 1) attends to all past + self tokens, so no causal mask is needed
    if seq_len > 1:
        causal_mask = torch.triu(
            torch.ones((seq_len, total_len), device=x.device, dtype=torch.bool),
            diagonal=start_pos + 1
        )
        scores = scores.masked_fill_(causal_mask, float('-inf'))
    
    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_out = torch.matmul(probs, v_all) # [B, H_q, S, d]

    # 6. Merge heads and project back to hidden_size
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_size)
    return F.linear(attn_out, layer.o_proj)


def paged_grouped_query_attention(
    x: torch.Tensor,
    layer: LayerWeights,
    cos: torch.Tensor,
    sin: torch.Tensor,
    paged_cache: PagedKVCache,
    layer_idx: int,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    phys_blocks: torch.Tensor,
    block_offsets: torch.Tensor,
    start_positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int
) -> torch.Tensor:
    """Paged KV-cached GQA supporting chunked prefill (S > 1) and heterogeneous batched decode (S == 1)."""
    bsz, seq_len, hidden_size = x.shape
    gqa_group_size = num_heads // num_kv_heads

    # 1. Project Q, K, V for the incoming `seq_len` tokens.
    q = linear_fp16(x, layer.q_proj, layer.q_bias)
    k = linear_fp16(x, layer.k_proj, layer.k_bias)
    v = linear_fp16(x, layer.v_proj, layer.v_bias)

    q = q.view(bsz, seq_len, num_heads, head_dim).transpose(1, 2)       # [B, H_q, S, d]
    k = k.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)    # [B, H_kv, S, d]
    v = v.view(bsz, seq_len, num_kv_heads, head_dim).transpose(1, 2)

    # 2. Rotate Q and K using per-sequence absolute positions [B, 1, S, d].
    q, k = apply_rope(q, k, cos, sin)

    # 3. Scatter post-RoPE K and V into non-contiguous 16-token blocks, then gather full padded KV.
    paged_cache.write_kv(layer_idx, phys_blocks, block_offsets, k, v)
    k_all, v_all = paged_cache.gather_kv(layer_idx, block_tables)  # [B, H_kv, kv_len, d]
    kv_len = k_all.shape[2]

    # Zero invalid tail/padded V slots before GQA expand & matmul (IEEE-754: 0.0 * Inf/NaN = NaN).
    kv_pos = torch.arange(kv_len, device=x.device, dtype=torch.int32)
    tail_mask = kv_pos.unsqueeze(0) >= context_lens.unsqueeze(1)  # [B, kv_len]
    v_all.masked_fill_(tail_mask.view(bsz, 1, kv_len, 1), 0.0)

    # 4. Expand KV heads to match Q heads (7:1 for Qwen2.5-0.5B).
    if gqa_group_size > 1:
        k_all = k_all.repeat_interleave(gqa_group_size, dim=1)
        v_all = v_all.repeat_interleave(gqa_group_size, dim=1)

    # 5. Scaled dot-product attention: [B, H_q, S, d] @ [B, H_q, d, kv_len] -> [B, H_q, S, kv_len]
    scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q, k_all.transpose(-2, -1)) * scale

    # 6. Mask invalid tail/padded block slots (S == 1) and causal future keys (S > 1) in-place.
    if seq_len == 1:
        invalid_mask = tail_mask.unsqueeze(1).unsqueeze(1)
    else:
        q_pos = start_positions.unsqueeze(1) + torch.arange(seq_len, device=x.device, dtype=torch.int32).unsqueeze(0)
        invalid_mask = ((kv_pos.view(1, 1, kv_len) > q_pos.unsqueeze(-1)) | tail_mask.unsqueeze(1)).unsqueeze(1)

    scores.masked_fill_(invalid_mask, float("-inf"))

    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    attn_out = torch.matmul(probs, v_all)  # [B, H_q, S, d]

    # 7. Merge heads and project back to hidden_size.
    attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, hidden_size)
    return linear_fp16(attn_out, layer.o_proj)
    




def swiglu_mlp(x: torch.Tensor, layer: LayerWeights) -> torch.Tensor:
    """SwiGLU feed_forward network: down(silu(gate(x)) * up(x))."""
    gate = linear_fp16(x, layer.gate_proj)
    up = linear_fp16(x, layer.up_proj)
    return linear_fp16(F.silu(gate) * up, layer.down_proj)
        
