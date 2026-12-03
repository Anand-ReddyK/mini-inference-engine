"""Minimal inference-only Qwen2.5 model forward pass (no KV cache)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from .layers import RotaryEmbedding, grouped_query_attention, rms_norm, swiglu_mlp
from .qwen_weights import DEFAULT_MODEL_ID, LayerWeights, QwenWeights, load_qwen_weights

class QwenModel:
    """Stateless Qwen2.5 Transformer operating on loaded FP16 GPU weights."""

    def __init__(self, weights: QwenWeights) -> None:
        self.weights = weights
        self.config = weights.config
        self.device = weights.embed_tokens.device
        self.dtype = weights.embed_tokens.dtype
        self.rope = RotaryEmbedding(
            head_dim=self.config.head_dim,
            rope_theta=self.config.rope_theta,
            device=self.device,
            dtype=self.dtype,
        )
    
    def _forward_block(
            self,
            x: torch.Tensor,
            layer: LayerWeights,
            cos: torch.Tensor,
            sin: torch.Tensor,
        ) -> torch.Tensor:
        cfg = self.config
        normed = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
        x = x + grouped_query_attention(
            normed,
            layer=layer,
            cos=cos,
            sin=sin,
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
        )
        normed = rms_norm(x, layer.post_attn_norm, cfg.rms_norm_eps)
        x = x + swiglu_mlp(normed, layer=layer)
        return x
    
    @torch.inference_mode()
    def forward(
            self,
            input_ids: torch.Tensor,
            last_token_only: bool = False,
        ) -> torch.Tensor:
        """Run full-sequence forward pass: [B, T] -> [B, T_out, vocab_size]."""
        _, seq_len = input_ids.shape
        cos, sin = self.rope.get_cos_sin(seq_len)

        h = F.embedding(input_ids, self.weights.embed_tokens) # [B, T, hidden_size]
        for layer in self.weights.layers:
            h = self._forward_block(h, layer, cos, sin)
        
        h = rms_norm(h, self.weights.final_norm, self.config.rms_norm_eps)
        if last_token_only:
            h = h[:, -1:, :]
        
        return F.linear(h, self.weights.lm_head)
    

def _inspect_prompt(
        model: QwenModel,
        tokenizer: AutoTokenizer,
        prompt_text: str,
        label: str,
    ) -> None:
    token_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    input_ids = torch.tensor([token_ids], device=model.device, dtype=torch.long)

    logits = model.forward(input_ids, last_token_only=False)
    torch.cuda.synchronize()

    is_finite = bool(torch.isfinite(logits).all().item())
    next_logits = logits[0, -1].float()
    probs = F.softmax(next_logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=5)

    print(f"\n[{label}]")
    print(f"  input_ids shape : {tuple(input_ids.shape)}")
    print(f"  logits shape    : {tuple(logits.shape)} (dtype={logits.dtype}, finite={is_finite})")
    print("  top-5 next tokens:")
    for rank, (prob, tok_id) in enumerate(zip(top_probs.tolist(), top_ids.tolist()), start=1):
        piece = tokenizer.decode([tok_id])
        print(f"    {rank}. {piece!r:15s} (id={tok_id:6d}, p={prob:.4f})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Qwen2.5 forward pass logits.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--check-logits",
        action="store_true",
        help="Run single-pass logit & top-5 next-token verification."
    )
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    torch.cuda.reset_peak_memory_stats()
    _inspect_prompt(model, tokenizer, "The capital of France is", "Completion check")

    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "What is 2+2? Answer with just the number."}],
        tokenize=False,
        add_generation_prompt=True
    )

    print(chat_prompt)

    _inspect_prompt(model, tokenizer, chat_prompt, "Chat template check")

    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    
    print(f"\nPeak VRAM allocated during forward pass: {peak_mib:.1f} MiB")


if __name__ == "__main__":
    main()