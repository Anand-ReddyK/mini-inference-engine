"""Minimal inference-only Qwen2.5 model forward pass (no KV cache)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from kernels.linear import linear_fp16, set_skinny_gemm_enabled
from kernels.skinny_gemm import warmup_extension

from engine.kv_cache import ContiguousKVCache
from engine.paged_kv_cache import PagedKVCache
from .layers import (
    RotaryEmbedding,
    cached_grouped_query_attention,
    grouped_query_attention,
    paged_grouped_query_attention,
    rms_norm,
    swiglu_mlp,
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
    
    def _forward_block_paged(
        self,
        x: torch.Tensor,
        layer: LayerWeights,
        layer_idx: int,
        cos: torch.Tensor,
        sin: torch.Tensor,
        paged_cache: PagedKVCache,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        phys_blocks: torch.Tensor,
        block_offsets: torch.Tensor,
        start_positions: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        normed = rms_norm(x, layer.input_norm, cfg.rms_norm_eps)
        x = x + paged_grouped_query_attention(
            normed,
            layer=layer,
            cos=cos,
            sin=sin,
            paged_cache=paged_cache,
            layer_idx=layer_idx,
            block_tables=block_tables,
            context_lens=context_lens,
            phys_blocks=phys_blocks,
            block_offsets=block_offsets,
            start_positions=start_positions,
            num_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
        )
        normed = rms_norm(x, layer.post_attn_norm, cfg.rms_norm_eps)
        x = x + swiglu_mlp(normed, layer=layer)
        return x
    
    @torch.inference_mode()
    def _forward_with_paged_kv(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        paged_cache: PagedKVCache,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
        start_positions: torch.Tensor,
        compute_logits: bool = True,
    ) -> torch.Tensor | None:
        """Shared paged-KV forward loop for chunked prefill and batched decode."""
        cos, sin = self.rope.get_cos_sin_positions(positions)
        phys_blocks, block_offsets = paged_cache.compute_slot_mapping(block_tables, positions)
        h = F.embedding(input_ids, self.weights.embed_tokens)

        for layer_idx, layer in enumerate(self.weights.layers):
            h = self._forward_block_paged(
                h,
                layer=layer,
                layer_idx=layer_idx,
                cos=cos,
                sin=sin,
                paged_cache=paged_cache,
                block_tables=block_tables,
                context_lens=context_lens,
                phys_blocks=phys_blocks,
                block_offsets=block_offsets,
                start_positions=start_positions,
            )

        if compute_logits:
            h = rms_norm(h, self.weights.final_norm, self.config.rms_norm_eps)
            h = h[:, -1:, :]
            return linear_fp16(h, self.weights.lm_head)

        return None
    
    def prefill_paged(
        self,
        input_ids: torch.Tensor,
        paged_cache: PagedKVCache,
        seq_id: int,
        chunk_size: int = 512,
    ) -> torch.Tensor:
        """Prefill `[1, T_p]` into pre-allocated paged blocks in chunks and return `[1, 1, V]` logits."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(f"prefill_paged expects [1, T_p] input_ids, got {tuple(input_ids.shape)}")

        seq = paged_cache.block_manager.get_sequence(seq_id)
        seq_len = input_ids.shape[1]
        if seq.context_len != seq_len:
            raise ValueError(f"seq_id={seq_id} allocated context_len={seq.context_len} != prompt len {seq_len}")

        block_tables, _ = paged_cache.block_manager.build_block_tables([seq_id], device=self.device)
        logits = None
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            active_blocks = (end + paged_cache.block_size - 1) // paged_cache.block_size
            positions = torch.arange(start, end, device=self.device, dtype=torch.long).unsqueeze(0)
            start_positions = torch.tensor([start], device=self.device, dtype=torch.int32)
            ctx_lens = torch.tensor([end], device=self.device, dtype=torch.int32)

            logits = self._forward_with_paged_kv(
                input_ids[:, start:end],
                positions=positions,
                paged_cache=paged_cache,
                block_tables=block_tables[:, :active_blocks],
                context_lens=ctx_lens,
                start_positions=start_positions,
                compute_logits=(end == seq_len),
            )
        assert logits is not None
        return logits
    
    def decode_step_paged(
        self,
        next_token_ids: torch.Tensor,
        positions: torch.Tensor,
        paged_cache: PagedKVCache,
        block_tables: torch.Tensor,
        context_lens: torch.Tensor,
    ) -> torch.Tensor:
        """Decode 1 token per sequence `[B, 1]` at per-sequence `positions` (`[B]`) and return `[B, 1, V]`."""
        if next_token_ids.ndim != 2 or next_token_ids.shape[1] != 1:
            raise ValueError(f"decode_step_paged expects [B, 1] token IDs, got {tuple(next_token_ids.shape)}")

        bsz = next_token_ids.shape[0]
        if positions.shape != (bsz,) or context_lens.shape != (bsz,) or block_tables.shape[0] != bsz:
            raise ValueError("Batch size mismatch across next_token_ids, positions, block_tables, and context_lens")

        return self._forward_with_paged_kv(
            next_token_ids,
            positions=positions,
            paged_cache=paged_cache,
            block_tables=block_tables,
            context_lens=context_lens,
            start_positions=positions.to(torch.int32),
            compute_logits=True,
        )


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


def _check_paged_equivalence(model: QwenModel, tokenizer: AutoTokenizer, steps: int = 16) -> None:
    """Verify PagedKVCache matches ContiguousKVCache for both single-stream and heterogeneous [2, 1] decode."""
    raw_prompts = [
        "The three primary colors are",
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "Explain in two sentences why GPUs excel at matrix multiplication and how tensor parallelism helps."}],
            tokenize=False,
            add_generation_prompt=True,
        ),
    ]
    encoded = [
        tokenizer.encode(p, add_special_tokens=False)
        for p in raw_prompts
    ]

    # Reference: independent single-stream ContiguousKVCache runs for each prompt.
    ref_tokens: list[list[int]] = [[], []]
    ref_logits: list[list[torch.Tensor]] = [[], []]
    for idx, prompt_ids in enumerate(encoded):
        kv_contig = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=len(prompt_ids) + steps)
        logits = model.prefill(torch.tensor([prompt_ids], device=model.device, dtype=torch.long), kv_contig)
        for step in range(steps):
            ref_logits[idx].append(logits[0, -1].float())
            next_id = int(torch.argmax(logits[0, -1]).item())
            ref_tokens[idx].append(next_id)
            if step + 1 < steps:
                logits = model.decode_step(
                    torch.tensor([[next_id]], device=model.device, dtype=torch.long),
                    start_pos=len(prompt_ids) + step,
                    kv_cache=kv_contig,
                )

    # Paged test: both sequences share one PagedKVCache (interleaved non-contiguous blocks).
    paged_cache = PagedKVCache.from_config(model.config, num_blocks=32, block_size=16)
    bm = paged_cache.block_manager

    # Part A: Single-sequence parity across 16-token boundaries (using prompt 1).
    bm.allocate_sequence(seq_id=0, num_tokens=len(encoded[1]))
    logits_s = model.prefill_paged(
        torch.tensor([encoded[1]], device=model.device, dtype=torch.long), paged_cache, seq_id=0
    )
    print(f"\n[Paged Single-Stream Parity: prompt={len(encoded[1])} tokens, steps={steps}]")
    for step in range(steps):
        diff = (logits_s[0, -1].float() - ref_logits[1][step]).abs()
        tok = int(torch.argmax(logits_s[0, -1]).item())
        assert tok == ref_tokens[1][step], f"Single-stream mismatch at step {step}: {tok} vs {ref_tokens[1][step]}"
        if step + 1 < steps:
            pos, _ = bm.append_slots(seq_id=0, num_new_tokens=1)
            bt, ctx = bm.build_block_tables([0], device=model.device)
            logits_s = model.decode_step_paged(
                torch.tensor([[tok]], device=model.device, dtype=torch.long),
                positions=torch.tensor([pos], device=model.device, dtype=torch.long),
                paged_cache=paged_cache,
                block_tables=bt,
                context_lens=ctx,
            )
    print(
        f"  16/16 tokens match | final block_table={bm.get_sequence(0).block_table} | "
        f"last max_logit_diff={diff.max().item():.5f}"
    )
    bm.free_sequence(0)

    # Part B: Heterogeneous [2, 1] batched decode across differing prompt lengths & block counts.
    bm.allocate_sequence(seq_id=10, num_tokens=len(encoded[0]))
    bm.allocate_sequence(seq_id=20, num_tokens=len(encoded[1]))
    logits_a = model.prefill_paged(
        torch.tensor([encoded[0]], device=model.device, dtype=torch.long), paged_cache, seq_id=10
    )
    logits_b = model.prefill_paged(
        torch.tensor([encoded[1]], device=model.device, dtype=torch.long), paged_cache, seq_id=20
    )
    cur_logits = torch.cat((logits_a, logits_b), dim=0)  # [2, 1, V]

    print(
        f"\n[Heterogeneous Batched Paged Decode: lens=({len(encoded[0])}, {len(encoded[1])}), steps={steps}]"
    )
    max_batch_diff = 0.0
    for step in range(steps):
        next_ids = []
        for idx, seq_id in enumerate((10, 20)):
            diff = (cur_logits[idx, -1].float() - ref_logits[idx][step]).abs()
            max_batch_diff = max(max_batch_diff, float(diff.max().item()))
            tok = int(torch.argmax(cur_logits[idx, -1]).item())
            assert tok == ref_tokens[idx][step], (
                f"Batched mismatch seq={seq_id} step={step}: {tok} vs {ref_tokens[idx][step]}"
            )
            next_ids.append(tok)

        if step + 1 < steps:
            pos_a, _ = bm.append_slots(seq_id=10, num_new_tokens=1)
            pos_b, _ = bm.append_slots(seq_id=20, num_new_tokens=1)
            bt, ctx = bm.build_block_tables([10, 20], device=model.device)
            cur_logits = model.decode_step_paged(
                torch.tensor([[next_ids[0]], [next_ids[1]]], device=model.device, dtype=torch.long),
                positions=torch.tensor([pos_a, pos_b], device=model.device, dtype=torch.long),
                paged_cache=paged_cache,
                block_tables=bt,
                context_lens=ctx,
            )

    stats = bm.fragmentation_stats()
    print(f"  Seq 10 ({bm.get_sequence(10).context_len} tok) blocks: {bm.get_sequence(10).block_table}")
    print(f"  Seq 20 ({bm.get_sequence(20).context_len} tok) blocks: {bm.get_sequence(20).block_table}")
    print(f"  Seq 10 text: {tokenizer.decode(ref_tokens[0], skip_special_tokens=True)!r}")
    print(f"  Seq 20 text: {tokenizer.decode(ref_tokens[1], skip_special_tokens=True)!r}")
    print(
        f"  Pool stats : {stats['allocated_blocks']}/{stats['total_blocks']} blocks | "
        f"wasted={stats['wasted_slots']} slots ({stats['internal_frag_pct']:.2f}%) | "
        f"max_logit_diff={max_batch_diff:.5f}"
    )
    print("Paged single-stream & heterogeneous batched equivalence: PASS")


def _check_skinny_parity(model: QwenModel, tokenizer) -> None:
    """Verify Skinny-M CUDA kernel logit & greedy parity vs cuBLAS F.linear across B=2, 4, 8, 16."""
    from engine.paged_kv_cache import PagedKVCache

    warmup_extension()
    base_prompts = [
        "Explain KV cache in one sentence.",
        "What is the capital of France?",
        "Write a short haiku about GPUs.",
        "What is 2 + 2? Answer:",
    ]
    steps = 16

    for bsz in (2, 4, 8, 16):
        prompts = [base_prompts[i % len(base_prompts)] for i in range(bsz)]
        encoded = [tokenizer.encode(p, add_special_tokens=False) for p in prompts]

        def _run_teacher_forced(
            use_skinny: bool,
            forced_tokens: list[list[int]] | None = None,
        ) -> tuple[list[list[int]], list[torch.Tensor]]:
            set_skinny_gemm_enabled(use_skinny)
            cache = PagedKVCache.from_config(model.config, num_blocks=128, device=model.device)
            bm = cache.block_manager
            seq_ids = list(range(bsz))
            next_tokens: list[int] = []
            step_logits: list[torch.Tensor] = []

            for i, (sid, toks) in enumerate(zip(seq_ids, encoded)):
                bm.allocate_sequence(sid, len(toks))
                inp = torch.tensor([toks], device=model.device, dtype=torch.long)
                logits = model.prefill_paged(inp, cache, seq_id=sid)
                step_logits_prefill = logits[:, -1, :]
                tok = int(torch.argmax(step_logits_prefill[0], dim=-1).item())
                next_tokens.append(forced_tokens[i][0] if forced_tokens else tok)

            generated = [[t] for t in next_tokens]
            for s in range(steps - 1):
                for sid in seq_ids:
                    bm.append_slots(sid, 1)
                tok_tensor = torch.tensor([[t] for t in next_tokens], device=model.device, dtype=torch.long)
                bt, ctx = bm.build_block_tables(seq_ids, device=model.device)
                logits = model.decode_step_paged(
                    tok_tensor,
                    positions=ctx - 1,
                    paged_cache=cache,
                    block_tables=bt,
                    context_lens=ctx,
                )
                step_logits.append(logits[:, -1, :])
                argmax_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()
                next_tokens = [
                    forced_tokens[i][s + 1] if forced_tokens else int(argmax_tokens[i])
                    for i in range(bsz)
                ]
                for i, t in enumerate(argmax_tokens):
                    generated[i].append(int(t))
            return generated, step_logits

        ref_tokens, ref_logits_list = _run_teacher_forced(False)
        skinny_tokens, skinny_logits_list = _run_teacher_forced(True, forced_tokens=ref_tokens)

        worst_logit_diff = max(
            (r - s).abs().max().item() for r, s in zip(ref_logits_list, skinny_logits_list)
        )
        assert worst_logit_diff < 0.25, f"B={bsz}: worst_logit_diff={worst_logit_diff:.5f} >= 0.25"

        # Any greedy argmax difference must come from a near-tie (< 0.05 logit margin).
        tie_flips = 0
        for s in range(steps - 1):
            for i in range(bsz):
                if ref_tokens[i][s + 1] != skinny_tokens[i][s + 1]:
                    top2 = torch.topk(ref_logits_list[s][i], 2).values
                    margin = (top2[0] - top2[1]).item()
                    assert margin < 0.05, f"B={bsz} seq={i} step={s+1}: non-tie mismatch (margin={margin:.4f})"
                    tie_flips += 1

        print(
            f"[PASS] B={bsz:<2} | {steps} steps teacher-forced | "
            f"worst_logit_diff={worst_logit_diff:.5f} | tie_flips={tie_flips}"
        )

    set_skinny_gemm_enabled(True)
    print("Skinny-M end-to-end model parity: PASS")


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
    parser.add_argument(
        "--check-paged-equivalence",
        action="store_true",
        help="Compare PagedKVCache single-stream and heterogeneous [2, 1] decode against ContiguousKVCache.",
    )
    parser.add_argument(
        "--check-skinny-parity",
        action="store_true",
        help="Run end-to-end model parity check between Skinny-M and cuBLAS F.linear.",
    )
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    torch.cuda.reset_peak_memory_stats()
    if args.check_skinny_parity:
        _check_skinny_parity(model, tokenizer)
    elif args.check_paged_equivalence:
        _check_paged_equivalence(model, tokenizer)
    elif args.check_kv_equivalence:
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