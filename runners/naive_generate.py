"""Naive autoregressive generation and O(N^2) scaling profiler (no KV cache)."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from engine.sampler import sample_next_token
from models.qwen2 import QwenModel
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights


def _stop_token_ids(tokenizer: AutoTokenizer) -> set[int]:
    """Collect Qwwen2.5 end-of-turn / end-of-text stop token IDs"""
    stop_ids: set[int] = set()
    if tokenizer.eos_token_id is not None:
        stop_ids.add(int(tokenizer.eos_token_id))
    
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tok_id = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tok_id, int) and tok_id >= 0:
            stop_ids.add(tok_id)
    
    return stop_ids

def stream_generate(
        model: QwenModel,
        tokenizer: AutoTokenizer,
        prompt: str,
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        top_k: int = 0
    ) -> None:
    """Generate and stream tokens using full-prefix recomputation on every step."""
    chat_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )
    print("Chat Text =", chat_text)
    prompt_ids = tokenizer.encode(chat_text, add_special_token=False)
    input_ids = torch.tensor([prompt_ids], device=model.device, dtype=torch.long)

    stop_ids = _stop_token_ids(tokenizer)
    generated_ids: list[int] = []
    printed_len = 0
    step_times_ms: list[float] = []

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    torch.cuda.reset_peak_memory_stats()
    wall_t0 = time.perf_counter()

    print(f"Prompt tokens: {len(prompt_ids)} | Max new tokens: {max_new_tokens}\n")
    for _ in range(max_new_tokens):
        start_ev.record()
        logits = model.forward(input_ids, last_token_only=True) # [1, 1, vocab_size]
        next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)
        end_ev.record()
        end_ev.synchronize()
        step_times_ms.append(start_ev.elapsed_time(end_ev))

        if next_id in stop_ids:
            break

        generated_ids.append(next_id)
        decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
        # Hold back incomplete trailing UTF-8 replacement character until the next byte arrives.
        # safe_end = decoded.find("\ufffd")
        # printable = decoded if safe_end == -1 else decoded[:safe_end]
        # if len(printable) > printed_len:
        #     print(printable[printed_len:], end="", flush=True)
        #     printed_len = len(printable)
        if len(decoded) > printed_len:
            print(decoded[printed_len:], end="", flush=True)
            printed_len = len(decoded)
        
        next_tok = torch.tensor([[next_id]], device=model.device, dtype=torch.long)
        input_ids = torch.cat((input_ids, next_tok), dim=1)
    
    wall_s = time.perf_counter() - wall_t0
    final_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if len(final_text) > printed_len:
        print(final_text[printed_len:], end="", flush=True)
    
    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
    n_gen = len(generated_ids)
    avg_tok_s = (n_gen / wall_s) if wall_s > 0 else 0.0

    print("\n\n--- Generation Summary (No KV Cache) ---")
    print(f"    Generated tokens: {n_gen} (final context = {len(prompt_ids) + n_gen})")
    print(f"    Total wall time : {wall_s:.2f} s ({avg_tok_s:.2f} tok/s avg)")
    if step_times_ms:
        print(
            f"  Step latency    : first={step_times_ms[0]:.2f} ms | "
            f"last={step_times_ms[-1]:.2f} ms"
        )
    
    print(f"    Peak VRAM alloc: {peak_mib:.1f} MiB")


def profile_scaling(
        model: QwenModel,
        seq_lengths: tuple[int, ...] = (32, 64, 128, 256, 512, 1024),
        iters: int = 5
    ) -> None:
    """Measure pre-step latency and peak activation VRAM as sequence grows."""
    # Warmup GPU clocks & cuBLAS handles outside timed measurements.
    warmup_ids = torch.ones((1, 32), device=model.device, dtype=torch.long)
    _ = model.forward(warmup_ids, last_token_only=True)
    torch.cuda.synchronize()

    base_mib = torch.cuda.memory_allocated() / (1024**2)
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    print(f"\nNaive Forward Scaling (static weights+ RoPE cache = {base_mib:.1f} MiB)")
    print(
        f"{'SeqLen':>8s} | {'Step (ms)':>10s} | {'Inst tok/s':>10s} | "
        f"{'Peak VRAM (MiB)':>16s} | {'Act Delta (MiB)':>16s}"
    )
    print("-" * 72)

    for seq_len in seq_lengths:
        dummy_ids = torch.ones((1, seq_len), device=model.device, dtype=torch.long)
        # One untimed pass at this length stabilizes allocator blocks before peak tracking
        _ = model.forward(dummy_ids, last_token_only=True)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start_ev.record()

        for _ in range(iters):
            _ = model.forward(dummy_ids, last_token_only=True)
        
        end_ev.record()
        end_ev.synchronize()

        ms_per_step = start_ev.elapsed_time(end_ev) / iters
        inst_tok_s = 1000.0 / ms_per_step
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        act_mib = peak_mib - base_mib

        print(
            f"{seq_len:8d} | {ms_per_step:10.2f} | {inst_tok_s:10.2f} | "
            f"{peak_mib:16.1f} | {act_mib:16.1f}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Naive Qwen2.5 streaming generation & O(N^2) scaling profiler."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prompt", default="Explain in 3 sentences why GPUs excel at matrix multiplication.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--profile-scaling", action="store_true", help="Benchmark pre-step latency and VRAM across growing context lengths.")

    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    if args.profile_scaling:
        profile_scaling(model)
    else:
        stream_generate(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
