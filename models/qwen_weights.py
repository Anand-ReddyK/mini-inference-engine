"""Direct safetensors weight loader for Qwen2.5 inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time

from huggingface_hub import snapshot_download
from safetensors import safe_open
import torch

from .qwen_config import QwenConfig

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

@dataclass(frozen=True)
class LayerWeights:
    input_norm: torch.Tensor
    q_proj: torch.Tensor
    q_bias: torch.Tensor | None
    k_proj: torch.Tensor
    k_bias: torch.Tensor | None
    v_proj: torch.Tensor
    v_bias: torch.Tensor | None
    o_proj: torch.Tensor
    post_attn_norm: torch.Tensor
    gate_proj: torch.Tensor
    up_proj: torch.Tensor
    down_proj: torch.Tensor


@dataclass(frozen=True)
class QwenWeights:
    config: QwenConfig
    embed_tokens: torch.Tensor
    layers: tuple[LayerWeights, ...]
    final_norm: torch.Tensor
    lm_head: torch.Tensor

    def all_unique_tensors(self) -> list[torch.Tensor]:
        """Return unique GPU tensors (deduplicating tied lm_head) for audits."""
        seen: set[int] = set()
        tensors: list[torch.Tensor] = []

        def _add(t: torch.Tensor | None) -> None:
            if t is not None and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                tensors.append(t)
        
        _add(self.embed_tokens)
        for layer in self.layers:
            for t in (
                layer.input_norm,
                layer.q_proj,
                layer.q_bias,
                layer.k_proj,
                layer.k_bias,
                layer.v_proj,
                layer.v_bias,
                layer.o_proj,
                layer.post_attn_norm,
                layer.gate_proj,
                layer.up_proj,
                layer.down_proj,
            ):
                _add(t)
        
        _add(self.final_norm)
        _add(self.lm_head)
        return tensors

def resolve_model_dir(model_id: str = DEFAULT_MODEL_ID) -> Path:
    """Return local HF cache directory, downloading once if not yet cacehd."""
    patterns = ["*.json", "*.safetensors", "tokenizer.*", "vocab.*", "merges.txt"]
    try:
        return Path(
            snapshot_download(
                repo_id=model_id,
                allow_patterns=patterns,
                local_files_only=True,
            )
        )
    except FileNotFoundError:
        print(f"Local cache miss for {model_id}; downloading snapshot...")
        return Path(
            snapshot_download(
                repo_id=model_id,
                allow_patterns=patterns,
                local_files_only=False
            )
        )


def load_qwen_weights(
        model_id: str = DEFAULT_MODEL_ID,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> tuple[QwenWeights, Path]:
    """Load Qwen2.5 config and safetensors weights directly into target device/dtype."""
    model_dir = resolve_model_dir(model_id)
    config = QwenConfig.from_dir(model_dir)

    shard_paths = sorted(model_dir.glob("*.safetensors"))
    if not shard_paths:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")

    
    # Stream one tensor at a time from mmap'd CPU safetensors to GPU FP16
    # so BF16 source tensors never occupy VRAM alongside FP16 weights.
    tensors: dict[str, torch.Tensor] = {}
    for shard_path in shard_paths:
        with safe_open(shard_path, framework="pt", device="cpu") as f:
            for key in f.keys():
                tensors[key] = f.get_tensor(key).to(
                    device=device, dtype=dtype
                ).contiguous()
    
    layers: list[LayerWeights] = []
    for i in range(config.num_hidden_layers):
        p = f"model.layers.{i}"
        layers.append(
            LayerWeights(
                input_norm=tensors[f"{p}.input_layernorm.weight"],
                q_proj=tensors[f"{p}.self_attn.q_proj.weight"],
                q_bias=tensors.get(f"{p}.self_attn.q_proj.bias"),
                k_proj=tensors[f"{p}.self_attn.k_proj.weight"],
                k_bias=tensors.get(f"{p}.self_attn.k_proj.bias"),
                v_proj=tensors[f"{p}.self_attn.v_proj.weight"],
                v_bias=tensors.get(f"{p}.self_attn.v_proj.bias"),
                o_proj=tensors[f"{p}.self_attn.o_proj.weight"],
                post_attn_norm=tensors[f"{p}.post_attention_layernorm.weight"],
                gate_proj=tensors[f"{p}.mlp.gate_proj.weight"],
                up_proj=tensors[f"{p}.mlp.up_proj.weight"],
                down_proj=tensors[f"{p}.mlp.down_proj.weight"],
            )
        )
    
    embed_tokens = tensors["model.embed_tokens.weight"]
    if "lm_head.weight" in tensors:
        lm_head = tensors["lm_head.weight"]
    elif config.tie_word_embeddings:
        lm_head = embed_tokens
    else:
        lm_head = embed_tokens.clone()
    
    weights = QwenWeights(
        config=config,
        embed_tokens=embed_tokens,
        layers=tuple(layers),
        final_norm=tensors["model.norm.weight"],
        lm_head=lm_head
    )

    return weights, model_dir



def _verify_and_report() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this.")
    
    torch.cuda.init()
    free_before, total_vram = torch.cuda.mem_get_info()

    t0 = time.perf_counter()
    weights, model_dir = load_qwen_weights()
    torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0

    free_after, _ = torch.cuda.mem_get_info()
    alloc_bytes = torch.cuda.memory_allocated()
    reserved_bytes = torch.cuda.memory_reserved()

    cfg = weights.config
    unique_tensors = weights.all_unique_tensors()
    total_params = sum(t.numel() for t in unique_tensors)
    tied = weights.lm_head.data_ptr() == weights.embed_tokens.data_ptr()
    all_finite = all(bool(torch.isfinite(t).all().item()) for t in unique_tensors)
    all_fp16_cuda = all(
        t.dtype == torch.float16 and t.device.type == "cuda" and t.is_contiguous()
        for t in unique_tensors
    )

    l0 = weights.layers[0]
    print(f"Model dir         : {model_dir}")
    print(
        f"Architecture      : {cfg.num_hidden_layers}L, hidden={cfg.hidden_size}, "
        f"mlp={cfg.intermediate_size}, {cfg.num_attention_heads}Q/{cfg.num_key_value_heads}KV "
        f"({cfg.gqa_group_size}:1 GQA), head_dim={cfg.head_dim}, vocab={cfg.vocab_size}"
    )
    print(
        f"RoPE / Norm       : rope_theta={cfg.rope_theta:,.0f}, "
        f"rms_norm_eps={cfg.rms_norm_eps}, max_pos={cfg.max_position_embeddings:,}"
    )
    print(f"Load time         : {elapsed_s:.2f} s")
    print(f"Unique params     : {total_params:,} ({total_params / 1e6:.2f}M)")
    print(f"Tied lm_head      : {tied} (config.tie_word_embeddings={cfg.tie_word_embeddings})")
    print(f"FP16/CUDA/contig  : {all_fp16_cuda} | All finite: {all_finite}")
    print("\nSample shapes (Layer 0 + Embeddings):")
    print(f"  embed_tokens    : {tuple(weights.embed_tokens.shape)}")
    print(f"  q_proj / q_bias : {tuple(l0.q_proj.shape)} / {tuple(l0.q_bias.shape) if l0.q_bias is not None else None}")
    print(f"  k_proj / k_bias : {tuple(l0.k_proj.shape)} / {tuple(l0.k_bias.shape) if l0.k_bias is not None else None}")
    print(f"  v_proj / v_bias : {tuple(l0.v_proj.shape)} / {tuple(l0.v_bias.shape) if l0.v_bias is not None else None}")
    print(f"  o_proj          : {tuple(l0.o_proj.shape)}")
    print(f"  gate / up / down: {tuple(l0.gate_proj.shape)} / {tuple(l0.up_proj.shape)} / {tuple(l0.down_proj.shape)}")
    print("\nVRAM Audit:")
    print(f"  torch allocated : {alloc_bytes / (1024**2):.1f} MiB")
    print(f"  torch reserved  : {reserved_bytes / (1024**2):.1f} MiB")
    print(
        f"  mem_get_info    : {free_before / (1024**2):.1f} -> {free_after / (1024**2):.1f} MiB free "
        f"(delta {(free_before - free_after) / (1024**2):.1f} MiB / total {total_vram / (1024**2):.1f} MiB)"
    )


if __name__ == "__main__":
    _verify_and_report()