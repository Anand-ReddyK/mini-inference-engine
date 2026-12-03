"""Token sampling strategies for autoregressive inference."""

from __future__ import annotations

import torch
import torch.nn.functional as F

def sample_next_token(
        logits: torch.Tensor,
        temperature: float = 0.0,
        top_k: int = 0
    ):
    """
    Select next token ID from 1D [vocab_size] logits tensor.

    Uses greedy argmax when temperature <= 0; otherwise applies FP32
    temperature scaling, optional top-k filtering, and multinomial sampling.
    """
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D [vocab_size] logits, got {tuple(logits.shape)}")
    
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    
    scaled = logits.float() / temperature
    if 0 < top_k < scaled.shape[-1]:
        top_valus, _ = torch.topk(scaled, k=top_k)
        cutoff = top_valus[-1]
        scaled = scaled.masked_fill(scaled < cutoff, float("-inf"))
    
    probs = F.softmax(scaled, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1)
    return int(next_id.item())