"""Tests for ContiguousKVCache VRAM accounting and slice updates."""

from __future__ import annotations

import torch

from engine.kv_cache import ContiguousKVCache
from models.qwen_config import QwenConfig
from models.qwen_weights import DEFAULT_MODEL_ID, resolve_model_dir


def _load_qwen_config() -> QwenConfig:
    model_dir = resolve_model_dir(DEFAULT_MODEL_ID)
    return QwenConfig.from_dir(model_dir)


def test_contiguous_kv_cache_allocation_and_accounting() -> None:
    config = _load_qwen_config()

    # Warm up CUDA context before measuring exact buffer delta.
    torch.empty(1, device="cuda")
    torch.cuda.synchronize()
    before_bytes = torch.cuda.memory_allocated()

    cache = ContiguousKVCache.from_config(config, batch_size=1, max_seq_len=2048)

    torch.cuda.synchronize()
    after_bytes = torch.cuda.memory_allocated()
    delta_bytes = after_bytes - before_bytes

    print(f"Buffer shape   : {tuple(cache.buffer.shape)} ({cache.buffer.dtype}, {cache.buffer.device})")
    print(f"Bytes/token    : {cache.bytes_per_token():,} B ({cache.bytes_per_token() / 1024:.1f} KiB/tok)")
    print(
        f"Allocated VRAM : {cache.memory_bytes():,} B ({cache.memory_bytes() / (1024 ** 2):.2f} MiB) | "
        f"CUDA delta={delta_bytes / (1024 ** 2):.2f} MiB"
    )

    assert cache.buffer.shape == (24, 2, 1, 2, 2048, 64)
    assert cache.bytes_per_token() == 12_288
    assert delta_bytes == cache.memory_bytes()


def test_contiguous_kv_cache_prefill_decode_and_reset() -> None:
    config = _load_qwen_config()
    cache = ContiguousKVCache.from_config(config, batch_size=1, max_seq_len=2048)

    # Simulate 5-token prefill (start_pos=0) followed by 3 single-token decode steps.
    prefill_k = torch.randn((1, config.num_key_value_heads, 5, config.head_dim), device="cuda", dtype=torch.float16)
    prefill_v = torch.randn_like(prefill_k)

    for layer_idx in range(config.num_hidden_layers):
        k_all, v_all = cache.update(layer_idx, prefill_k, prefill_v, start_pos=0)
    assert cache.seq_len == 5 and k_all.shape == (1, config.num_key_value_heads, 5, config.head_dim)

    for step in range(3):
        pos = 5 + step
        step_k = torch.full(
            (1, config.num_key_value_heads, 1, config.head_dim),
            float(pos),
            device="cuda",
            dtype=torch.float16,
        )
        step_v = torch.full_like(step_k, float(-pos))

        for layer_idx in range(config.num_hidden_layers):
            k_all, v_all = cache.update(layer_idx, step_k, step_v, start_pos=pos)

    assert cache.seq_len == 8
    assert k_all.shape == (1, config.num_key_value_heads, 8, config.head_dim)
    assert torch.allclose(k_all[:, :, :5, :], prefill_k)
    assert float(k_all[0, 0, 7, 0].item()) == 7.0
    assert float(v_all[0, 0, 7, 0].item()) == -7.0

    k_view, v_view = cache.get_kv(0)
    assert k_view.shape == (1, config.num_key_value_heads, 8, config.head_dim)
    assert v_view.shape == (1, config.num_key_value_heads, 8, config.head_dim)

    print(
        f"After 5+3 steps: seq_len={cache.seq_len}, used={cache.used_bytes() / 1024:.1f} KiB "
        f"({cache.utilization() * 100:.2f}% utilized)"
    )

    try:
        cache.update(0, prefill_k, prefill_v, start_pos=2045)
        raise AssertionError("Expected ValueError on KV cache overflow")
    except ValueError:
        pass

    cache.reset()
    assert cache.seq_len == 0
    print("ContiguousKVCache smoke check: PASS")


if __name__ == "__main__":
    test_contiguous_kv_cache_allocation_and_accounting()
    test_contiguous_kv_cache_prefill_decode_and_reset()
