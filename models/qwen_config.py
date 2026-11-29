"""Qwen2.5 model architecture configuration loaded from config.json"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    max_position_embeddings: int
    tie_word_embeddings: bool

    @property
    def gqa_group_size(self) -> int:
        """Number of query heads sharing each KV head."""
        return self.num_attention_heads // self.num_key_value_heads
    
    @classmethod
    def from_dir(cls, model_dir:Path) -> QwenConfig:
        raw = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        # Qwen2.5 0.5B/1.5B omit `head_dim` in config.json (derived as hidden_size // num_heads),
        # whereas newer variants may specify it explicitly.

        head_dim = int(
            raw.get("head_dim") or (raw["hidden_size"] // raw["num_attention_heads"])
        )

        return cls(
            vocab_size=int(raw["vocab_size"]),
            hidden_size=int(raw["hidden_size"]),
            intermediate_size=int(raw["intermediate_size"]),
            num_hidden_layers=int(raw["num_hidden_layers"]),
            num_attention_heads=int(raw["num_attention_heads"]),
            num_key_value_heads=int(raw["num_key_value_heads"]),
            head_dim=head_dim,
            rms_norm_eps=float(raw["rms_norm_eps"]),
            rope_theta=float(raw.get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(raw["max_position_embeddings"]),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", True)),
        )