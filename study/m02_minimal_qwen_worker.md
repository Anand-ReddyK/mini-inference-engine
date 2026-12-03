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

- [x] **Session 1: Qwen2.5 Config & `safetensors` Weight Loader (`models/`)**
  - **Problem & concepts:** Downloading/caching `Qwen/Qwen2.5-0.5B-Instruct` locally (`huggingface_hub.snapshot_download`), parsing `config.json` and `safetensors` shards directly (`safetensors.torch.load_file`) without `AutoModelForCausalLM`, understanding Qwen2.5's exact tensor layout (`q_proj`/`k_proj`/`v_proj` biases vs. bias-free `o_proj` and MLP projections, `tie_word_embeddings` sharing `embed_tokens.weight` with `lm_head`), and verifying exact `FP16` weight VRAM footprint against Milestone 1's `~950 MiB` estimate.
  - **Target modules:**
    - `models/__init__.py`
    - `models/qwen_config.py` (`QwenConfig` dataclass + `config.json` parser)
    - `models/qwen_weights.py` (`LayerWeights`, `QwenWeights`, `load_qwen_weights()`, plus a standalone `__main__` verification check)
  - **Runnable check:** `.venv/bin/python -m models.qwen_weights` downloads/verifies the local HF snapshot, loads all 24 layers into `torch.float16` on `cuda`, prints tensor shapes/dtypes, confirms tied `lm_head` + zero `NaN`/`Inf` entries, and reports measured weight VRAM (`torch.cuda.memory_allocated()` / `mem_get_info()`).

- [x] **Session 2: Stateless Qwen2.5 Forward Pass — RMSNorm, RoPE, GQA & SwiGLU (`models/`)**
  - **Problem & concepts:** Implementing the pure-PyTorch inference forward pass with exact tensor-shape tracking at every step (`[batch, seq_len, hidden_size]` → `[batch, num_heads, seq_len, head_dim]`):
    - `RMSNorm` with `FP32` variance accumulation (`eps = 1e-6`).
    - Rotary Position Embeddings (`RoPE` with Qwen2.5's `rope_theta = 1_000_000.0`, `cos`/`sin` table caching, and `rotate_half`).
    - Grouped-Query Attention (`GQA`, `14` Q heads sharing `2` KV heads = `7:1` group expansion, causal mask, `1 / sqrt(head_dim)` scaling).
    - `SwiGLU` MLP (`silu(x @ W_gate) * (x @ W_up) @ W_down`) and final tied `lm_head` projection under `@torch.inference_mode()`.
  - **Target modules:**
    - `models/layers.py` (`RMSNorm`, `RotaryEmbedding` / RoPE helpers, `grouped_query_attention`, `swiglu_mlp`)
    - `models/qwen2.py` (`QwenBlock`, `QwenModel.forward(input_ids)`, plus `--check-logits` CLI check)
  - **Runnable check:** `.venv/bin/python -m models.qwen2 --check-logits` runs one forward pass on a formatted prompt, verifies finite `FP16` logits `[1, seq_len, 151936]`, prints top-5 next-token predictions (sanity-checked on a deterministic completion and optionally cross-checked against HF reference logits), and confirms expected VRAM usage.

- [x] **Session 3: Sampling, Streaming Runner & $O(N^2)$ Latency Profiling (`engine/`, `runners/`)**
  - **Problem & concepts:** Formatting prompts with the Qwen2.5 chat template (`transformers.AutoTokenizer`), greedy/temperature/top-k sampling, incremental token-by-token stdout streaming, and running the **naive no-KV-cache loop** (feeding the full growing prefix `[1, T] -> [1, T+1]` on every step). Measuring per-token step latency (`torch.cuda.Event`) and peak activation VRAM (`torch.cuda.max_memory_allocated()`) across growing context lengths (`32` → `512+` tokens) to demonstrate why per-token decode scales linearly $O(N)$ (making $N$-token generation $O(N^2)$ compute and quadratic attention-score memory)—establishing the exact Milestone 2 baseline to beat with Milestone 3's KV cache.
  - **Target modules:**
    - `engine/__init__.py`
    - `engine/sampler.py` (greedy + temperature/top-k token selection)
    - `runners/__init__.py`
    - `runners/naive_generate.py` (chat prompt builder, streaming decode loop, `--prompt` / `--max-new-tokens` / `--profile-scaling` CLI flags)
  - **Runnable check:** `.venv/bin/python -m runners.naive_generate --prompt "Explain in 3 sentences why GPUs excel at matrix multiplication." --max-new-tokens 128` streams coherent output, and `--profile-scaling` prints a context-length vs. ms/token & peak-VRAM table proving the $O(N^2)$ slowdown.

---

## Session Notes & Verified Outputs

### Session 1 — Qwen2.5 Config & `safetensors` Weight Loader (`models/`)
- **What we built:**
  - [models/__init__.py](../models/__init__.py), [models/qwen_config.py](../models/qwen_config.py) (`QwenConfig` with `head_dim` fallback and `gqa_group_size`), and [models/qwen_weights.py](../models/qwen_weights.py) (`LayerWeights`, `QwenWeights`, `resolve_model_dir()`, `load_qwen_weights()`, and `_verify_and_report()`).
  - Local-cache-first `snapshot_download` + `safetensors.safe_open(..., device="cpu")` streaming tensors one at a time onto CUDA `torch.float16` without co-residency of `BF16` and `FP16` shards in VRAM.
- **Verified outputs (`python -m models.qwen_weights`):**
  - **Architecture:** `24` layers, `hidden=896`, `mlp=4864`, `14Q / 2KV` heads (`7:1` GQA), `head_dim=64`, `vocab=151,936`, `rope_theta=1,000,000`, `rms_norm_eps=1e-06`, `max_pos=32,768`.
  - **Parameters & integrity:** `494,032,768` (`494.03M`) unique parameters, `Load time = 0.24 s`, `Tied lm_head = True`, `FP16/CUDA/contig = True`, `All finite = True`.
  - **Sample layer-0 shapes:** `embed_tokens (151936, 896)`, `q_proj (896, 896)` + `q_bias (896,)`, `k_proj / v_proj (128, 896)` + biases `(128,)` (7× smaller than Q via GQA), `o_proj (896, 896)`, `gate / up (4864, 896)`, `down (896, 4864)`.
  - **VRAM audit:** `torch allocated = 950.2 MiB`, `torch reserved = 992.0 MiB`, `mem_get_info = 2866.1 -> 1874.1 MiB free` (`992.0 MiB` delta out of `3727.0 MiB` total).

### Session 2 — Stateless Qwen2.5 Forward Pass (`models/layers.py`, `models/qwen2.py`)
- **What we built:**
  - [models/layers.py](../models/layers.py) implementing `rms_norm` (`FP32` variance accumulation), `RotaryEmbedding` (lazy-growing `FP32` inverse-frequency `cos`/`sin` table with half-split `_rotate_half`), `grouped_query_attention` (`7:1` `repeat_interleave`, `FP32` softmax, `1 / sqrt(head_dim)` scaling, causal mask), and `swiglu_mlp`.
  - [models/qwen2.py](../models/qwen2.py) implementing `QwenModel` (`@torch.inference_mode()`, `last_token_only` `lm_head` slicing option) and `--check-logits` verification.
- **Verified outputs (`python -m models.qwen2 --check-logits`):**
  - **Completion check (`"The capital of France is"`, `input_ids=(1, 5)`):** `logits=(1, 5, 151936)` (`float16`, `finite=True`); top-1 `' Paris'` (`id=12095`, `p=0.3034`).
  - **Chat template check (`"What is 2+2? Answer with just the number."`, `input_ids=(1, 42)`):** `logits=(1, 42, 151936)` (`float16`, `finite=True`); top-1 `'4'` (`id=19`, `p=0.9988`).
  - **Peak VRAM allocated:** `993.3 MiB` (`+43.1 MiB` above the `950.2 MiB` static weights for RoPE cache, layer activations, and full `(1, 42, 151936)` `FP16` logits).

### Session 3 — Sampling, Streaming Runner & $O(N^2)$ Latency Profiling (`engine/`, `runners/`)
- **What we built:**
  - [engine/sampler.py](../engine/sampler.py) implementing greedy `argmax` (`temperature <= 0`) and `FP32` temperature + top-k multinomial sampling (`sample_next_token`).
  - [runners/naive_generate.py](../runners/naive_generate.py) implementing chat-templated prompt encoding, incremental stdout streaming (`stream_generate`), and `--profile-scaling` (`profile_scaling`).
- **Verified outputs (`python -m runners.naive_generate`):**
  - **Streaming generation (`42` prompt tokens → `128` generated, final context `170`):**
    - Coherent streamed answer in `30.82 s` (`4.15 tok/s` average).
    - `Step latency: first=245.32 ms | last=363.34 ms`; `Peak VRAM alloc = 965.5 MiB` (dropped from Session 2's `993.3 MiB` thanks to `last_token_only=True` slicing `lm_head` to `[1, 1, 151936]`).
  - **Scaling profile (`--profile-scaling`, static weights + RoPE cache = `951.0 MiB`):**
    - `SeqLen 32`: `106.17 ms` (`9.42 tok/s`), `959.9 MiB` (`+8.9 MiB`)
    - `SeqLen 64`: `104.01 ms` (`9.61 tok/s`), `961.0 MiB` (`+10.1 MiB`)
    - `SeqLen 128`: `205.31 ms` (`4.87 tok/s`), `965.2 MiB` (`+14.3 MiB`)
    - `SeqLen 256`: `403.21 ms` (`2.48 tok/s`), `970.7 MiB` (`+19.7 MiB`)
    - `SeqLen 512`: `840.58 ms` (`1.19 tok/s`), `983.3 MiB` (`+32.3 MiB`)
    - `SeqLen 1024`: `1790.45 ms` (`0.56 tok/s`), `1072.4 MiB` (`+121.5 MiB`, quadratic $O(T^2)$ attention-score spike)
- **Diagnostic findings (closing the `205 ms` vs `363 ms` gap & hardware bottleneck):**
  - `tokenizer.decode(128 tokens)` took only **`0.037 ms`** and happens outside the CUDA event timer; `stream_generate`'s `last=363.34 ms` occurred at `seq_len=169` (not `128`), matching isolated `seq=169` (`373.52 ms`) and `seq=192` (`381.13 ms`) due to **64-row GEMM tile quantization** (just as `32` and `64` both took `~105 ms`). Meanwhile, `first=245.32 ms` included cold-start GPU clock ramp (`P8 -> P0`) and `cuBLAS` handle init.
  - **Key `TU116` (`sm_75`) cuBLAS finding for Milestone 3:** In hardware, the GTX 1650 SUPER (`TU116`) has dedicated `FP16` (`half2`) CUDA cores rated at `2×` `FP32` peak FLOP/s (`~8.8` vs `~4.4 TFLOP/s`), **but lacks Tensor Cores (`HMMA`)**. Because `cuBLAS` / `cuBLASLt` optimizes `sm_75` `FP16` GEMMs around Tensor Cores, seeing `0` Tensor Cores forces a slow untuned `FP16` software fallback (`0.34–0.45 TFLOP/s` on `1024×1024`, `6.347 ms` vs `FP32`'s `3.31 TFLOP/s` / `0.649 ms`; on `(128, 896) @ (896, 4864)`, `FP16` took `2.917 ms` vs `0.754 ms` when casting to `FP32` on the fly).
    - **Impact on M3 Prefill (`TTFT`):** Compute-bound multi-token prefill pays this `cuBLAS` `FP16` software penalty (`~5–10×` slower than tuned `FP32`/custom `half2` software).
    - **Impact on M3 Decode (`TPOT`, `M = 1`):** Decode shifts to the **memory-bandwidth-bound** regime (`163.50 GB/s`), so the FLOP/s fallback has minimal/no holdback—at `M = 1`, `FP16` took **`0.056 ms`** vs `FP32` **`0.104 ms`** (`~2×` faster) because it moves half as many weight bytes from GDDR6.

---

## Project Walkthrough Q&As

1. **Q: Why did you write a custom `safetensors` weight loader instead of using `AutoModelForCausalLM`?**
   - **A:** Bypassing `AutoModelForCausalLM` keeps direct control over tensor placement, dtype, and memory layout—critical for streaming weights directly into `FP16` on a 4 GB `sm_75` GPU without `BF16`/`FP32` intermediate copies, and for swapping in paged KV caches (M4), INT4 packed weights (M8), and custom CUDA kernels (M9) cleanly later.
2. **Q: Why does `torch.cuda.memory_reserved()` (`992.0 MiB`) match the `mem_get_info()` drop (`992.0 MiB`) while `memory_allocated()` is `950.2 MiB`?**
   - **A:** `memory_allocated()` measures bytes actively held by live PyTorch tensors, whereas PyTorch's CUDA caching allocator requests larger chunks (`cudaMalloc` blocks) from the GPU driver and caches free fragments inside `memory_reserved()`. That `992.0 MiB` reservation is what the driver (`mem_get_info`) sees as consumed VRAM, leaving `1874.1 MiB` free for activations and KV cache.
3. **Q: How did you validate your from-scratch Qwen2.5 forward pass math on real weights without relying on `AutoModelForCausalLM`?**
   - **A:** Running `QwenModel.forward` under `@torch.inference_mode()` on both raw completion (`"The capital of France is"` → `' Paris'`, `p=0.3034`) and chat-templated (`"What is 2+2?..."` → `'4'`, `p=0.9988`) inputs checks every layer end-to-end—wrong RoPE split (`half` vs interleaved), missing `q/k/v` biases, or `FP16` RMSNorm/softmax overflow would break those distributions. Peak VRAM (`993.3 MiB`, only `+43.1 MiB` over weights at `T=42`) also confirmed zero unintended `FP32` weight duplication.
4. **Q: What did your Milestone 2 baseline reveal about naive decoding, and what numbers will Milestone 3's KV cache improve?**
   - **A:** Without a KV cache, throughput fell linearly from `9.61 tok/s` (`64` tokens) to `1.19 tok/s` (`512` tokens) and `0.56 tok/s` (`1024` tokens, `1790.45 ms/step`), averaging `4.15 tok/s` (`30.82 s` for `128` tokens) while transient activation VRAM jumped from `8.9 MiB` (`32` tokens) to `121.5 MiB` (`1024` tokens). Eliminating prefix recomputation in Milestone 3 shrinks decode matmuls from `M=T` down to `M=1`—escaping both $O(N^2)$ compute/memory and `TU116`'s slow multi-row `FP16` cuBLAS GEMM path into the `163.50 GB/s` memory-bandwidth-bound `M=1` regime.

---

## Domain Interview Q&As

**Q: Why is `tie_word_embeddings` so impactful for small-to-medium LLMs (`0.5B`–`3B`) with large vocabularies?**
- **A:** Modern multilingual tokenizers use large vocabularies (`151,936` in Qwen2.5). At `hidden_size=896` in `FP16`, a single embedding table costs $151,936 \times 896 \times 2\text{ B} \approx 259.7\text{ MiB}$ (~27% of the model's `950 MiB` footprint). Sharing `embed_tokens` and `lm_head` via the same GPU pointer (`data_ptr()`) eliminates ~260 MiB of duplicate weights and frees hundreds of megabytes for KV cache blocks.

**Q: How do you avoid doubling peak VRAM when loading a `BF16` checkpoint onto an `FP16`-only GPU?**
- **A:** Memory-map the `safetensors` file on CPU (`safe_open(..., device="cpu")`) and stream one tensor at a time to GPU with `.to(device="cuda", dtype=torch.float16)`, rather than loading an entire `BF16` shard onto the GPU and casting afterward. Only the final `FP16` tensors ever live in VRAM.

**Q: What is RoPE (Rotary Position Embedding), why does Qwen2.5 compute `cos`/`sin` in `FP32` with `rope_theta = 1,000,000.0`, and why is RoPE applied only to `Q` and `K`?**
- **A:** RoPE injects token order by pairing dimensions inside each `head_dim` vector (in HF Qwen2/Llama: `(i, i + head_dim // 2)` via `_rotate_half`) and rotating each 2D pair by $m \theta_i$, where $m$ is token position and $\theta_i = \text{rope\_theta}^{-2i / d}$. Because $(R_m q)^T (R_n k) = q^T R_{n-m} k$, attention scores depend directly on **relative distance $(m - n)$**. Only `Q` and `K` are rotated (`V` stays unrotated because position scores *who* attends to *whom*, not the value content). With `rope_theta = 1,000,000.0` (stretched for `32,768` context), `FP16` (`10`-bit mantissa) loses accuracy when computing fractional powers and large `position × inv_freq` angles, so `inv_freq` and `cos`/`sin` are computed in `FP32` and cast once to `FP16`. Storing **post-RoPE `K`** in the KV cache (M3+) avoids re-rotating past tokens during decode.

**Q: Why does naive GQA (`repeat_interleave`) plus full-sequence attention have high VRAM cost in PyTorch, and how do KV caching and custom CUDA kernels eliminate it?**
- **A:** In `Qwen2.5-0.5B` (`14` Q heads, `2` KV heads = `7:1` GQA), `k` and `v` start at `[B, 2, T, 64]`. Calling `repeat_interleave(7, dim=1)` materializes `7×` duplicate copies in VRAM (`[B, 14, T, 64]`; e.g., at `T = 1024` in `FP16`, `k + v` grows from `0.5 MiB` to `3.5 MiB` per layer). Multiplying `[B, 14, T, 64] @ [B, 14, 64, T]` then creates a quadratic $O(T^2)$ `[B, 14, T, T]` score matrix (`28 MiB` in `FP16` + `56 MiB` for `FP32` softmax per layer at `T = 1024`). For a toy `T = 4`, `4Q/2KV` example, `repeat_interleave(2)` doubles KV heads (`2 -> 4`) and `q @ k.T` produces a `4 × 4` grid per head (`4×` larger when `T` doubles to `8`). **KV caching (M3)** shrinks decode `Q` to `1` token (`[B, 14, 1, T]` = `28 KiB` instead of `28 MiB`, $1024\times$ smaller), and **custom PagedAttention CUDA kernels (M10)** read the `2` KV heads directly in registers/SRAM without `repeat_interleave` copies.

**Q: Why does `RMSNorm` cast activations to `FP32` before computing variance, and why do inference engines prefer `@torch.inference_mode()` over `@torch.no_grad()`?**
- **A:** In `FP16` (`max 65,504`, `10`-bit mantissa), squaring activations and averaging across `hidden_size` (`896`) risks overflow or precision loss, so casting `x.float()` for `pow(2).mean()` and `rsqrt()` preserves stability before multiplying in `FP16`. `@torch.inference_mode()` goes further than `@torch.no_grad()` by skipping PyTorch tensor version-counter and view-tracking bookkeeping, cutting CPU dispatch overhead during tight autoregressive decode loops.

**Q: What are GEMM, GEMV, GEMM tiling, and tile quantization—and why did `SeqLen 169` jump close to `256` (`363–373 ms`) instead of `128` (`205 ms`)?**
- **A:** **GEMM** (**GE**neral **M**atrix-to-**M**atrix Multiplication, `[M, K] × [K, N]`) is the core linear-layer operation during prefill or non-cached forward passes, whereas **GEMV** (**GE**neral **M**atrix-to-**V**ector Multiplication, `M = 1`) is single-token KV-cached decode. Because GDDR6 VRAM (`163.5 GB/s`) is much slower than on-chip **Shared Memory (SRAM)**, cuBLAS uses **GEMM tiling**: each GPU thread block loads a fixed `64`-row × `128`-col output tile's inputs into SRAM once, computes all multiply-adds on-chip, and writes the tile back once. Because the `64`-row tile height is baked into the kernel, **tile quantization** produces staircase latency: `1..64` tokens run 1 tile row (`32` and `64` both took `~105 ms`), `65..128` run 2 tile rows (`~205 ms`), and even 1 token above `128` (`169` tokens in `stream_generate`) forces **3 full tile rows (`192` rows of work, masking unused rows at writeback)**—landing at `363–373 ms` (`~381 ms` at `192`), closer to `256` (`403 ms`) than `128`.

**Q: How is GEMM tiling different from CUDA Graphs (`torch.cuda.CUDAGraph`, Milestone 8)?**
- **A:** **GEMM tiling** happens *inside a single matrix-multiply kernel* (how thread blocks reuse SRAM within one `F.linear` call, automatically active in both `stream_generate` and `profile_scaling`). **CUDA Graphs** operate *across the entire 300+ op forward pass*: for fixed-shape decode batches (with padding/bucketing), the GPU records the kernel launch sequence and static buffer addresses once so the CPU can replay the whole step in a single launch instead of dispatching hundreds of Python/CUDA ops one by one.

**Q: Why is `last_token_only=True` on `lm_head` valuable even before adding a KV cache, and why didn't `tokenizer.decode(generated_ids)` explain the `363 ms` decode step?**
- **A:** `lm_head` projects from `hidden_size` (`896`) to `vocab_size` (`151,936`); slicing `h[:, -1:, :]` before `lm_head` shrinks the logits tensor $T\times$ (cutting `42`-token peak VRAM from `993.3 MiB` down to `965.5 MiB` at `170` tokens). On the CPU side, `tokenizer.decode` on 128 tokens takes only `~0.037 ms` (and ran outside the CUDA event timer); the `363.34 ms` step time came entirely from GPU recomputation across `169` tokens plus `64`-row `FP16` cuBLAS GEMM tiling on Tensor-Core-less `TU116`.

**Q: Why was `FP32` up to ~10× faster than `FP16` on large GEMMs (`1024×1024`: `3.31` vs `0.34 TFLOP/s`) on a `TU116` (`GTX 1650 SUPER`) GPU, and how does that affect Milestone 3's KV-cached prefill vs. decode?**
- **A:** It is a **software (`cuBLAS`) + missing Tensor Core quirk**, not a lack of `FP16` compute hardware: `TU116` silicon has `FP16` (`half2`) CUDA cores capable of `2×` `FP32` FLOP/s (`~8.8` vs `~4.4 TFLOP/s`), **but omits Tensor Cores (`HMMA`)**. Modern `cuBLAS` targets `HMMA` Tensor Cores for `sm_75` `FP16` GEMMs; when it detects `0` Tensor Cores at runtime, it falls back to a poorly tuned generic `FP16` kernel (`0.34–0.45 TFLOP/s`), while `FP32` (`sgemm`) stays well-tuned (`3.31 TFLOP/s`—so much faster that `F.linear(x.float(), w.float()).half()` beat native `FP16` at `M=128` by nearly `4×`: `0.754 ms` vs `2.917 ms`).
  - **Prefill (`TTFT`, compute-bound):** Takes a ~5–10× disadvantage from this `cuBLAS` software fallback unless prefill uses tuned `FP32` casting or a custom `half2` CUDA kernel.
  - **Decode (`TPOT`, `M = 1`, memory-bandwidth-bound):** Virtually unaffected by the FLOP/s fallback, because reading `~8.7 MB` of weights in `0.056 ms` requires very little compute (~1–2 FLOPs/byte) and is gated by `163.50 GB/s` GDDR6 bandwidth—where `FP16` still beats `FP32` by `~2×` (`0.056 ms` vs `0.104 ms`) by transferring half the bytes.
