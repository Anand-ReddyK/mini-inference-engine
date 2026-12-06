"""Minimal inference-only Qwen2.5 model forward pass (no KV cache)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from engine.kv_cache import ContiguousKVCache
from .layers import (
    RotaryEmbedding,
    cached_grouped_query_attention,
    grouped_query_attention,
    rms_norm,
    swiglu_mlp
)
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
    
    def _forward_block_cached(
            self,
            x: torch.Tensor,
            layer: LayerWeights,
            layer_idx: int,
            cos: torch.Tensor,
            sin: torch.Tensor,
            kv_cache: ContiguousKVCache,
            start_pos: int
        ) -> torch.Tensor:
        cfg = self.config
        normed = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
        x = x + cached_grouped_query_attention(
            normed,
            layer=layer,
            cos=cos,
            sin=sin,
            layer_idx=layer_idx,
            kv_cache=kv_cache,
            start_pos=start_pos,
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim
        )
        normed = rms_norm(x, layer.post_attn_norm, cfg.rms_norm_eps)
        x = x + swiglu_mlp(normed, layer=layer)
        return x
    
    @torch.inference_mode()
    def _forward_with_kv(
            self,
            input_ids: torch.Tensor,
            start_pos: int,
            kv_cache: ContiguousKVCache,
            compute_logits: bool = True,
        ) -> torch.Tensor | None:
        """Shared KV-cached forwaed loop used by both prefill() and decode_step()."""
        bsz, seq_len, = input_ids.shape
        if bsz != kv_cache.batch_size:
            raise ValueError(f"Batch size mismatch: input={bsz}, kv_cache={kv_cache.batch_size}")
        
        cos, sin = self.rope.get_cos_sin(seq_len, start_pos=start_pos)
        h = F.embedding(input_ids, self.weights.embed_tokens)

        for layer_idx, layer in enumerate(self.weights.layers):
            h = self._forward_block_cached(h, layer, layer_idx, cos, sin, kv_cache, start_pos)
        
        if compute_logits:
            h = rms_norm(h, self.weights.final_norm, self.config.rms_norm_eps)
            h = h[:, -1:, :]
        
            return F.linear(h, self.weights.lm_head)
        
        return None
    
    def prefill(self, input_ids: torch.Tensor, kv_cache: ContiguousKVCache, chunk_size: int = 512) -> torch.Tensor:
        """Process full prompt [B, T_p] in chunks to cap O(T^2) attention-score VRAM at start_pos=0 and return next_token logits [B, 1, V]."""
        kv_cache.reset()
        seq_len = input_ids.shape[1]
        logits = None
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            is_last_chunk = end == seq_len
            logits = self._forward_with_kv(
                input_ids[:, start:end],
                start_pos=start,
                kv_cache=kv_cache,
                compute_logits=is_last_chunk,
            )
        assert logits is not None
        return logits
    
    def decode_step(
            self,
            next_token_ids: torch.Tensor,
            start_pos: int,
            kv_cache:ContiguousKVCache
        ) -> torch.Tensor:
        """Process 1 new token per sequence [B, 1] at start_pos and return [B, 1, V] logits."""
        if next_token_ids.ndim != 2 or next_token_ids.shape[1] != 1:
            raise ValueError(f"decode_step expects [B, 1] token IDs, got {tuple(next_token_ids.shape)}")
        
        return self._forward_with_kv(next_token_ids, start_pos=start_pos, kv_cache=kv_cache, compute_logits=True)    
    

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

def _check_kv_equivalence(model: QwenModel, tokenizer: AutoTokenizer, steps: int = 16) -> None:
    """Verify KV-cached prefill() + decode_step() produces identical greedy tokens to stateless forward()."""
    chat_prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Explain in one short sentence why GPUs excel at matrix multiplication."}],
        tokenize=False,
        add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(chat_prompt, add_special_tokens=False)
    full_ids = torch.tensor([prompt_ids], device=model.device, dtype=torch.long)

    kv_cache = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=len(prompt_ids) + steps)
    cached_logits = model.prefill(full_ids, kv_cache)

    print(f"\n[KV Equivalence Check: prompt={len(prompt_ids)} tokens, decode_steps={steps}]")
    stateless_tokens: list[int] = []
    cached_tokens: list[int] = []

    for step in range(steps):
        stateless_logits = model.forward(full_ids, last_token_only=True)
        diff = (cached_logits[0, -1].float() - stateless_logits[0, -1].float()).abs()
        stateless_next = int(torch.argmax(stateless_logits[0, -1]).item())
        cached_next = int(torch.argmax(cached_logits[0, -1]).item())
        stateless_tokens.append(stateless_next)
        cached_tokens.append(cached_next)

        print(
            f"  step {step:2d} (pos={len(prompt_ids) + step - 1:2d}): "
            f"stateless={stateless_next:6d} cached={cached_next:6d} | "
            f"max_logit_diff={diff.max().item():.5f} mean_diff={diff.mean().item():.6f} | "
            f"kv_seq_len={kv_cache.seq_len}"
        )
        assert stateless_next == cached_next, (
            f"Token mismatch at step {step}: stateless={stateless_next} vs cached={cached_next}"
        )

        next_tok = torch.tensor([[cached_next]], device=model.device, dtype=torch.long)
        full_ids = torch.cat((full_ids, next_tok), dim=-1)
        if step + 1 < steps:
            cached_logits = model.decode_step(next_tok, start_pos=len(prompt_ids) + step, kv_cache=kv_cache)
        
    print(f"Decoded text   : {tokenizer.decode(cached_tokens, skip_special_tokens=True)!r}")
    print(f"KV occupancy   : {kv_cache.seq_len}/{kv_cache.max_seq_len} tokens ({kv_cache.used_bytes() / 1024:.1f} KiB)")
    print("Stateless vs KV-cached greedy equivalence: PASS")




def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Qwen2.5 forward pass logits.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument(
        "--check-logits",
        action="store_true",
        help="Run single-pass logit & top-5 next-token verification."
    )
    parser.add_argument(
        "--check-kv-equivalence",
        action="store_true",
        help="Compare KV-cached prefill/decode_step logits and tokens against stateless forward().",
    )
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    torch.cuda.reset_peak_memory_stats()
    
    if args.check_kv_equivalence:
        _check_kv_equivalence(model, tokenizer)
    else:
    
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