"""KV-cached autoregressive streaming runner and TTFT/TPOT hardware profiler."""

from __future__ import annotations

import argparse
from pathlib import Path
import time

import torch
from transformers import AutoTokenizer

from engine.kv_cache import ContiguousKVCache
from engine.sampler import sample_next_token
from models.qwen2 import QwenModel
from models.qwen_weights import DEFAULT_MODEL_ID, load_qwen_weights
from runners.naive_generate import _stop_token_ids

MEASURED_GDDR6_GB_S = 163.50

def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def _warmup_kv_path(model: QwenModel, kv_cache: ContiguousKVCache) -> None:
    """Warm up clocks and cuBLAS GEMM/GEMV handles outside timed metrics."""
    warmup_ids = torch.ones((1, 8), device=model.device, dtype=torch.long)
    _ = model.prefill(warmup_ids, kv_cache)
    _ = model.decode_step(warmup_ids[:, :1], start_pos=8, kv_cache=kv_cache)
    torch.cuda.synchronize()
    kv_cache.reset()


def stream_generate_kv(
    model: QwenModel,
    tokenizer: AutoTokenizer,
    prompt: str,
    max_new_tokens: int = 128,
    max_seq_len: int = 2048,
    temperature: float = 0.0,
    top_k: int = 0
) -> None:
    """Stream generated tokens using prefill() + decode_step() with ContiguousKVCache."""
    chat_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )
    prompt_ids = tokenizer.encode(chat_text, add_special_tokens=False)
    required_len = len(prompt_ids) + max_new_tokens
    effective_max_seq = max(max_seq_len, required_len)

    kv_cache = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=effective_max_seq)
    _warmup_kv_path(model, kv_cache)
    torch.cuda.reset_peak_memory_stats()

    input_ids = torch.tensor([prompt_ids], device=model.device, dtype=torch.long)
    stop_ids = _stop_token_ids(tokenizer)

    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    wall_t0 = time.perf_counter()

    # 1. Prefill phase (compute bound): process entire prompt once and sample first token.
    start_ev.record()
    logits = model.prefill(input_ids, kv_cache)
    next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)
    end_ev.record()
    end_ev.synchronize()
    ttft_ms = start_ev.elapsed_time(end_ev)

    generated_ids: list[int] = []
    decode_times_ms: list[float] = []
    printed_len = 0

    print(
        f"Prompt tokens: {len(prompt_ids)} | Max new tokens: {max_new_tokens} | "
        f"KV capacity: {effective_max_seq} tokens ({kv_cache.memory_bytes() / (1024 ** 2):.2f} MiB)\n"
    )

    if next_id not in stop_ids and max_new_tokens > 0:
        generated_ids.append(next_id)
        decode = tokenizer.decode(generated_ids, skip_special_tokens=True)
        if decode:
            print(decode, end="", flush=True)
            printed_len = len(decode)
        
        # 2. Decode phase (memory bandwidth bound): advance 1 token per step
        cur_pos = len(prompt_ids)
        for _ in range(1, max_new_tokens):
            next_tok = torch.tensor([[next_id]], device=model.device, dtype=torch.long)
            start_ev.record()
            logits = model.decode_step(next_tok, start_pos=cur_pos, kv_cache=kv_cache)
            next_id = sample_next_token(logits[0, -1], temperature=temperature, top_k=top_k)
            end_ev.record()
            end_ev.synchronize()

            decode_times_ms.append(start_ev.elapsed_time(end_ev))
            cur_pos += 1

            if next_id in stop_ids:
                break

            generated_ids.append(next_id)
            decoded = tokenizer.decode(generated_ids, skip_special_tokens=True)
            if len(decoded) > printed_len:
                print(decoded[printed_len:], end="", flush=True)
                printed_len = len(decoded)
    
    wall_s = time.perf_counter() - wall_t0
    final_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    if len(final_text) > printed_len:
        print(final_text[printed_len:], end="", flush=True)
    
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
    n_gen = len(generated_ids)
    avg_tok_s = (n_gen / wall_s) if wall_s > 0 else 0.0

    weight_bytes = sum(t.numel() * t.element_size() for t in model.weights.all_unique_tensors())
    ideal_bw_ms = (weight_bytes / (MEASURED_GDDR6_GB_S * 1e9)) * 1000.0

    print("\n\n--- Generation Summary (Contiguous KV Cache) ---")
    print(f"  Generated tokens : {n_gen} (final context = {len(prompt_ids) + n_gen})")
    print(f"  Total wall time  : {wall_s:.2f} s ({avg_tok_s:.2f} tok/s end-to-end)")
    print(f"  TTFT (prefill)   : {ttft_ms:.2f} ms")
    
    if decode_times_ms:
        sorted_tpot = sorted(decode_times_ms)
        mean_tpot = sum(decode_times_ms) / len(decode_times_ms)
        p50_tpot = _percentile(sorted_tpot, 50.0)
        p95_tpot = _percentile(sorted_tpot, 95.0)
        decode_tok_s = 1000.0 / mean_tpot
        bw_eff_pct = (ideal_bw_ms / mean_tpot) * 100.0
        dispatch_gap_ms = max(0.0, mean_tpot - ideal_bw_ms)

        print(
            f"  TPOT (decode)    : mean={mean_tpot:.2f} ms ({decode_tok_s:.2f} tok/s) | "
            f"p50={p50_tpot:.2f} ms | p95={p95_tpot:.2f} ms | "
            f"first={decode_times_ms[0]:.2f} ms | last={decode_times_ms[-1]:.2f} ms"
        )
        print(
            f"  Roofline audit   : weights={weight_bytes / (1024 ** 2):.1f} MiB | "
            f"ideal @ {MEASURED_GDDR6_GB_S:.1f} GB/s={ideal_bw_ms:.2f} ms ({1000.0 / ideal_bw_ms:.1f} tok/s) | "
            f"BW util={bw_eff_pct:.1f}% | launch/framework gap≈{dispatch_gap_ms:.2f} ms/tok"
        )

        bytes_per_tok = kv_cache.bytes_per_token()
        gqa_group = model.config.gqa_group_size
        final_ctx = len(prompt_ids) + n_gen
        avg_kv_read_bytes = (len(prompt_ids) + (n_gen / 2.0)) * bytes_per_tok
        final_kv_read_bytes = final_ctx * bytes_per_tok
        print(
            f"  KV data/step     : {bytes_per_tok / 1024:.1f} KiB/tok | "
            f"avg read={avg_kv_read_bytes / (1024 ** 2):.2f} MiB/step | "
            f"final read={final_kv_read_bytes / (1024 ** 2):.2f} MiB |\n"
            f"({(final_kv_read_bytes / weight_bytes) * 100:.2f}% of weights; "
            f"PyTorch {gqa_group}x GQA expand={(final_kv_read_bytes * gqa_group) / (1024 ** 2):.2f} MiB)"
        )
    
    used_kib = kv_cache.used_bytes() / 1024.0
    reserved_mib = kv_cache.memory_bytes() / (1024 ** 2)
    util_pct = kv_cache.utilization() * 100.0
    print(
        f"  KV VRAM budget   : used={used_kib:.1f} KiB / {reserved_mib:.2f} MiB reserved "
        f"({util_pct:.2f}% used, {100.0 - util_pct:.2f}% internal fragmentation)"
    )
    print(f"  Peak VRAM alloc  : {peak_mib:.1f} MiB")


def profile_decode(
    model: QwenModel,
    seq_lengths: tuple[int, ...] = (32, 64, 128, 256, 512, 1024, 2048, 4096),
    iters: int = 10,
    compare_naive: bool = False,
) -> None:
    """Measure prefill peak VRAM and KV-cached decode latency/VRAM across context lengths."""
    start_ev = torch.cuda.Event(enable_timing=True)
    end_ev = torch.cuda.Event(enable_timing=True)

    # Phase 1 (optional): Measure stateless forward() BEFORE allocating ContiguousKVCache
    # so stateless Peak VRAM reflects weights + quadratic activations with zero KV buffer.
    naive_stats: dict[int, tuple[float, float, float, float] | None] = {}
    base_stateless_mib = 0.0
    if compare_naive:
        warmup_ids = torch.ones((1, 32), device=model.device, dtype=torch.long)
        _ = model.forward(warmup_ids, last_token_only=True)
        torch.cuda.synchronize()
        base_stateless_mib = torch.cuda.memory_allocated() / (1024 ** 2)

        naive_iters = max(2, iters // 2)
        for seq_len in seq_lengths:
            full_ids = torch.ones((1, seq_len), device=model.device, dtype=torch.long)
            try:
                _ = model.forward(full_ids, last_token_only=True)
                torch.cuda.synchronize()

                torch.cuda.reset_peak_memory_stats()
                start_ev.record()
                for _ in range(naive_iters):
                    _ = model.forward(full_ids, last_token_only=True)
                end_ev.record()
                end_ev.synchronize()

                naive_ms = start_ev.elapsed_time(end_ev) / naive_iters
                naive_tok_s = 1000.0 / naive_ms
                naive_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
                naive_act_mib = naive_peak_mib - base_stateless_mib
                naive_stats[seq_len] = (naive_ms, naive_tok_s, naive_peak_mib, naive_act_mib)
            except torch.OutOfMemoryError:
                naive_stats[seq_len] = None
            finally:
                del full_ids
                torch.cuda.empty_cache()

    # Phase 2: Allocate ContiguousKVCache and measure chunked prefill + decode_step().
    max_seq = max(seq_lengths) + 4
    kv_cache = ContiguousKVCache.from_config(model.config, batch_size=1, max_seq_len=max_seq)
    _warmup_kv_path(model, kv_cache)

    base_kv_mib = torch.cuda.memory_allocated() / (1024 ** 2)
    kv_buf_mib = kv_cache.memory_bytes() / (1024 ** 2)
    gqa_group = model.config.gqa_group_size

    next_tok = torch.ones((1, 1), device=model.device, dtype=torch.long)
    print(
        f"\nDecode Scaling Profile (iters={iters}, KV buffer={kv_buf_mib:.2f} MiB "
        f"[max_seq={max_seq}], GQA expand={gqa_group}x)"
    )
    if compare_naive:
        print(f"Baselines: stateless={base_stateless_mib:.1f} MiB | with KV buffer={base_kv_mib:.1f} MiB")
        print(
            f"{'SeqLen':>6s} | {'Stateless ms (tok/s)':>21s} | {'KV Decode ms (tok/s)':>21s} | "
            f"{'Speedup':>8s} | {'KV Read/step':>12s} | {'Stateless Peak (+Act)':>21s} | "
            f"{'Prefill Peak (+Act)':>21s} | {'Decode Peak (+Act)':>20s}"
        )
        print("-" * 150)
    else:
        print(
            f"{'SeqLen':>6s} | {'KV Decode ms (tok/s)':>21s} | {'KV Read/step':>12s} | "
            f"{'Prefill Peak (+Act)':>21s} | {'Decode Peak (+Act)':>20s}"
        )
        print("-" * 92)

    for seq_len in seq_lengths:
        prefix_ids = torch.ones((1, seq_len - 1), device=model.device, dtype=torch.long)

        # Measure chunked prefill peak VRAM separately before decode_step.
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        _ = model.prefill(prefix_ids, kv_cache)
        torch.cuda.synchronize()
        prefill_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        prefill_act_mib = prefill_peak_mib - base_kv_mib

        _ = model.decode_step(next_tok, start_pos=seq_len - 1, kv_cache=kv_cache)
        torch.cuda.synchronize()

        torch.cuda.reset_peak_memory_stats()
        start_ev.record()
        for _ in range(iters):
            _ = model.decode_step(next_tok, start_pos=seq_len - 1, kv_cache=kv_cache)
        end_ev.record()
        end_ev.synchronize()

        kv_ms = start_ev.elapsed_time(end_ev) / iters
        kv_tok_s = 1000.0 / kv_ms
        kv_peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)
        kv_act_mib = kv_peak_mib - base_kv_mib
        kv_read_mib = (seq_len * kv_cache.bytes_per_token()) / (1024 ** 2)

        kv_perf = f"{kv_ms:7.2f} ms ({kv_tok_s:6.2f})"
        prefill_mem = f"{prefill_peak_mib:6.1f} (+{prefill_act_mib:5.1f})"
        kv_mem = f"{kv_peak_mib:6.1f} (+{kv_act_mib:5.1f})"

        if compare_naive:
            stat = naive_stats[seq_len]
            if stat is None:
                naive_perf = "OOM (>VRAM)"
                speedup_str = "N/A"
                naive_mem = "OOM"
            else:
                naive_ms, naive_tok_s, naive_peak_mib, naive_act_mib = stat
                naive_perf = f"{naive_ms:7.2f} ms ({naive_tok_s:6.2f})"
                speedup_str = f"{naive_ms / kv_ms:7.2f}x"
                naive_mem = f"{naive_peak_mib:6.1f} (+{naive_act_mib:5.1f})"

            print(
                f"{seq_len:6d} | {naive_perf:>21s} | {kv_perf:>21s} | "
                f"{speedup_str:>8s} | {kv_read_mib:8.2f} MiB | {naive_mem:>21s} | "
                f"{prefill_mem:>21s} | {kv_mem:>20s}"
            )
        else:
            print(f"{seq_len:6d} | {kv_perf:>21s} | {kv_read_mib:8.2f} MiB | {prefill_mem:>21s} | {kv_mem:>20s}")


def main() -> None:
    parser = argparse.ArgumentParser(description="KV-cached Qwen2.5 streaming generation and profiler.")
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--prompt", default="Explain in 3 sentences why GPUs excel at matrix multiplication.")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--profile-decode", action="store_true", help="Benchmark decode latency across context lengths.")
    parser.add_argument("--compare-naive", action="store_true", help="Include stateless forward() comparison in profile.")
    args = parser.parse_args()

    weights, model_dir = load_qwen_weights(args.model_id)
    tokenizer = AutoTokenizer.from_pretrained(Path(model_dir), local_files_only=True)
    model = QwenModel(weights)

    if args.profile_decode or args.compare_naive:
        profile_decode(model, compare_naive=args.compare_naive)
    else:
        stream_generate_kv(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            max_seq_len=args.max_seq_len,
            temperature=args.temperature,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()