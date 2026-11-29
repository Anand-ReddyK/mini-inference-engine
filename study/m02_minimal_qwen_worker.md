# Milestone 2 — Minimal Inference-Only Qwen2.5 Worker

**Roadmap reference:** [plan.md](../plan.md#milestone-2--minimal-inference-only-qwen25-worker)
**Target deliverable:** Modular Qwen2.5 loader, Transformer layers, and naive autoregressive streaming runner (`models/`, `engine/`, `runners/`) executing `Qwen/Qwen2.5-0.5B-Instruct` in native `FP16` (`sm_75`) and empirically profiling the $O(N^2)$ no-KV-cache latency and activation-memory curve.

---

## Carryover & Design Notes from Milestone 1

- **Precision (`sm_75` TU116):** Load weights and run linear layers in `torch.float16` (native 2× FP32 CUDA-core rate; no native `BF16` hardware), while keeping numerically sensitive reductions (`RMSNorm` variance, RoPE inverse frequencies, and softmax accumulation) in `torch.float32` before casting back to `FP16`.
- **VRAM Baseline:** `Qwen/Qwen2.5-0.5B-Instruct` is not yet in `~/.cache/huggingface/hub/` (Milestone 1 used verified presets). Caching it in Session 1 lets Milestone 2 load exact `config.json` + `safetensors` weights (`~950 MiB` estimated in Milestone 1) and lets our hardware probe read live HF cache dims automatically.
- **Modular Package Layout:** Rather than putting all of Milestone 2 in one file, split responsibilities cleanly across subfolders (`models/`, `engine/`, `runners/`) so weights, layers, sampling, and execution loops remain reusable as KV cache, paging, quantization, and CUDA kernels are added in Milestones 3–11 (feel free to adjust exact file/folder names to your preference).

---

## Session Plan

- [ ] **Session 1: Qwen2.5 Config & `safetensors` Weight Loader (`models/`)**
  - **Problem & concepts:** Downloading/caching `Qwen/Qwen2.5-0.5B-Instruct` locally (`huggingface_hub.snapshot_download`), parsing `config.json` and `safetensors` shards directly (`safetensors.torch.load_file`) without `AutoModelForCausalLM`, understanding Qwen2.5's exact tensor layout (`q_proj`/`k_proj`/`v_proj` biases vs. bias-free `o_proj` and MLP projections, `tie_word_embeddings` sharing `embed_tokens.weight` with `lm_head`), and verifying exact `FP16` weight VRAM footprint against Milestone 1's `~950 MiB` estimate.
  - **Target modules:**
    - `models/__init__.py`
    - `models/qwen_config.py` (`QwenConfig` dataclass + `config.json` parser)
    - `models/qwen_weights.py` (`LayerWeights`, `QwenWeights`, `load_qwen_weights()`, plus a standalone `__main__` verification check)
  - **Runnable check:** `.venv/bin/python -m models.qwen_weights` downloads/verifies the local HF snapshot, loads all 24 layers into `torch.float16` on `cuda`, prints tensor shapes/dtypes, confirms tied `lm_head` + zero `NaN`/`Inf` entries, and reports measured weight VRAM (`torch.cuda.memory_allocated()` / `mem_get_info()`).

- [ ] **Session 2: Stateless Qwen2.5 Forward Pass — RMSNorm, RoPE, GQA & SwiGLU (`models/`)**
  - **Problem & concepts:** Implementing the pure-PyTorch inference forward pass with exact tensor-shape tracking at every step (`[batch, seq_len, hidden_size]` → `[batch, num_heads, seq_len, head_dim]`):
    - `RMSNorm` with `FP32` variance accumulation (`eps = 1e-6`).
    - Rotary Position Embeddings (`RoPE` with Qwen2.5's `rope_theta = 1_000_000.0`, `cos`/`sin` table caching, and `rotate_half`).
    - Grouped-Query Attention (`GQA`, `14` Q heads sharing `2` KV heads = `7:1` group expansion, causal mask, `1 / sqrt(head_dim)` scaling).
    - `SwiGLU` MLP (`silu(x @ W_gate) * (x @ W_up) @ W_down`) and final tied `lm_head` projection under `@torch.inference_mode()`.
  - **Target modules:**
    - `models/layers.py` (`RMSNorm`, `RotaryEmbedding` / RoPE helpers, `grouped_query_attention`, `swiglu_mlp`)
    - `models/qwen2.py` (`QwenBlock`, `QwenModel.forward(input_ids)`, plus `--check-logits` CLI check)
  - **Runnable check:** `.venv/bin/python -m models.qwen2 --check-logits` runs one forward pass on a formatted prompt, verifies finite `FP16` logits `[1, seq_len, 151936]`, prints top-5 next-token predictions (sanity-checked on a deterministic completion and optionally cross-checked against HF reference logits), and confirms expected VRAM usage.

- [ ] **Session 3: Sampling, Streaming Runner & $O(N^2)$ Latency Profiling (`engine/`, `runners/`)**
  - **Problem & concepts:** Formatting prompts with the Qwen2.5 chat template (`transformers.AutoTokenizer`), greedy/temperature/top-k sampling, incremental token-by-token stdout streaming, and running the **naive no-KV-cache loop** (feeding the full growing prefix `[1, T] -> [1, T+1]` on every step). Measuring per-token step latency (`torch.cuda.Event`) and peak activation VRAM (`torch.cuda.max_memory_allocated()`) across growing context lengths (`32` → `512+` tokens) to demonstrate why per-token decode scales linearly $O(N)$ (making $N$-token generation $O(N^2)$ compute and quadratic attention-score memory)—establishing the exact Milestone 2 baseline to beat with Milestone 3's KV cache.
  - **Target modules:**
    - `engine/__init__.py`
    - `engine/sampler.py` (greedy + temperature/top-k token selection)
    - `runners/__init__.py`
    - `runners/naive_generate.py` (chat prompt builder, streaming decode loop, `--prompt` / `--max-new-tokens` / `--profile-scaling` CLI flags)
  - **Runnable check:** `.venv/bin/python -m runners.naive_generate --prompt "Explain in 3 sentences why GPUs excel at matrix multiplication." --max-new-tokens 128` streams coherent output, and `--profile-scaling` prints a context-length vs. ms/token & peak-VRAM table proving the $O(N^2)$ slowdown.
