# Milestone 3 — Contiguous KV Cache: Prefill vs. Decode

**Roadmap reference:** [plan.md](../plan.md#milestone-3--contiguous-kv-cache-prefill-vs-decode)  
**Target deliverable:** Pre-allocated contiguous KV cache (`engine/kv_cache.py`), offset-aware RoPE & cached GQA (`models/layers.py`), split `prefill()` / `decode_step()` execution (`models/qwen2.py`), and a KV-cached streaming runner + TTFT/TPOT profiler (`runners/kv_generate.py`) preserving Milestone 2's naive baseline for direct comparison.

---

## Carryover & Design Notes from Milestones 1 & 2

- **Exact KV Cache Budget (`Qwen2.5-0.5B-Instruct`, `FP16`):**
  - `24` layers, `2` KV heads (`7:1` GQA with `14` Q heads), `head_dim = 64`, `dtype = torch.float16` (`2` bytes).
  - Exact KV cost per token: `2 * 24 * 2 * 64 * 2 = 12,288 bytes/token` (`12.0 KiB/token`).
  - At `batch=1, max_seq_len=2048`, a single pre-allocated contiguous buffer takes `24.0 MiB`; at `batch=8, max_seq_len=2048`, it jumps to `192.0 MiB` regardless of actual reply length (directly motivating Milestone 4's 16-token paged blocks).
- **Post-RoPE `K` Caching:** Store **post-RoPE `K`** and unrotated `V` in the KV cache so past keys never need re-rotation during decode; only the newly appended slice receives RoPE at `[start_pos : start_pos + seq_len]`.
- **`TU116` (`sm_75`) `cuBLAS` Asymmetry (`Prefill` vs. `Decode`):**
  - Milestone 2 revealed that `GTX 1650 SUPER` (`TU116`) has `FP16` CUDA cores (`2× FP32` theoretical rate) but **no Tensor Cores (`HMMA`)**, causing `cuBLAS` to hit an untuned multi-row `FP16` fallback (`0.34–0.45 TFLOP/s`) when `M > 1`, while `M = 1` GEMVs remain memory-bandwidth-bound (`163.50 GB/s` GDDR6, `FP16` `~2×` faster than `FP32`).
  - In Milestone 3, separating **compute-bound `prefill()` (`M = T_prompt`)** from **bandwidth-bound `decode_step()` (`M = 1`)** lets us isolate and measure **TTFT** vs. **TPOT** against M1's `~164.1 tok/s` ideal weight-read ceiling—and quantify the remaining CPU/PyTorch kernel-launch overhead (~300+ ops/step) that Milestone 8's CUDA Graphs will later remove.
- **Non-Destructive Baselines:** Keep [models/qwen2.py](../models/qwen2.py) (`QwenModel.forward`), [models/layers.py](../models/layers.py) (`grouped_query_attention`), and [runners/naive_generate.py](../runners/naive_generate.py) intact and runnable so Milestone 2 and Milestone 3 can always be verified side-by-side.

---

## Session Plan

- [x] **Session 1: Contiguous KV Cache Buffer & Offset-Aware Attention (`engine/kv_cache.py`, `models/layers.py`)**
  - **Problem & concepts:**
    - Pre-allocating a contiguous 6D GPU buffer `[num_layers, 2, batch, num_kv_heads, max_seq_len, head_dim]` in `FP16`, sizing its exact VRAM footprint (`memory_bytes()` / `used_bytes()`), and understanding internal fragmentation when `seq_len << max_seq_len`.
    - Extending `RotaryEmbedding.get_cos_sin(seq_len, start_pos=0)` to slice positions `[start_pos : start_pos + seq_len]` without breaking M2's `start_pos=0` callers.
    - Implementing `cached_grouped_query_attention`: projecting `Q/K/V` for the incoming `seq_len` tokens, applying offset RoPE to `Q` and `K`, writing post-RoPE `K` and `V` in-place into `kv_cache` at `[..., start_pos : start_pos + seq_len, :]`, reading full active history `[..., : total_len, :]` (`total_len = start_pos + seq_len`), and branching cleanly on mask behavior (`seq_len > 1` causal prefill vs. `seq_len == 1` unmasked decode over `0..start_pos`).
  - **Target modules:**
    - `engine/kv_cache.py` (`ContiguousKVCache` with `update()`, `get_kv()`, `reset()`, `memory_bytes()`, `used_bytes()`)
    - `engine/tests/test_kv_cache.py` (VRAM allocation delta, `12,288 B/tok` accounting, prefill/decode slice updates, and overflow/reset checks)
    - `models/layers.py` (offset-aware `RotaryEmbedding.get_cos_sin` + `cached_grouped_query_attention`)
  - **Runnable check:** `.venv/bin/python -m engine.tests.test_kv_cache` allocates a `batch=1, max_seq_len=2048` buffer on `cuda`, verifies exact shape `(24, 2, 1, 2, 2048, 64)`, `12,288 B/tok` (`24.0 MiB` allocated), matches `torch.cuda.memory_allocated()` delta, and validates sequential `5`-token prefill + `3`-token decode slot writes + cached attention equivalence.

- [ ] **Session 2: Split `prefill()` / `decode_step()` & M2 Logit/Token Equivalence (`models/qwen2.py`)**
  - **Problem & concepts:**
    - Refactoring `QwenModel` to add a shared KV-aware layer loop (`_forward_with_kv`) exposed through two explicit entry points: `prefill(input_ids, kv_cache)` (processes `[B, T_p]` in parallel, returns `[B, 1, vocab_size]` logits for the last prompt token) and `decode_step(token_ids, start_pos, kv_cache)` (processes `[B, 1]`, returns `[B, 1, vocab_size]` logits).
    - Keeping M2's stateless `forward()` untouched so both execution paths can be compared step-by-step in the same script.
    - Understanding why `FP16` GEMM (`M = T_p`) vs. `FP16` GEMV (`M = 1`) accumulation order can differ by `~1e-3` in raw logits while producing identical greedy token sequences.
  - **Target modules:**
    - `models/qwen2.py` (add `_forward_block_cached`, `_forward_with_kv`, `prefill()`, `decode_step()`, and `--check-kv-equivalence` CLI verification)
  - **Runnable check:** `.venv/bin/python -m models.qwen2 --check-kv-equivalence` runs M2 stateless `forward()` and M3 `prefill()` + `decode_step()` side-by-side for `16` greedy steps, asserts 100% identical token IDs, and prints per-step max `|logit_M3 - logit_M2|` and KV cache occupancy (`seq_len` & `MiB`).

- [ ] **Session 3: KV-Cached Streaming Runner, TTFT/TPOT Profiling & Roofline Audit (`runners/kv_generate.py`)**
  - **Problem & concepts:**
    - Building the Milestone 3 streaming runner (`runners/kv_generate.py`) with `ContiguousKVCache`, `prefill()`, `decode_step()`, and `sample_next_token`, reporting **TTFT** (ms), **TPOT** (mean / p50 / p95 ms and `tok/s`), peak VRAM, and KV pool utilization (`used_bytes / memory_bytes` highlighting contiguous internal fragmentation).
    - Running a side-by-side scaling benchmark (`32 -> 1024` context tokens) comparing M2's $O(N^2)$ full-prefix recomputation against M3's flat $O(1)$-weight-read per-token decode.
    - Auditing M3's measured `TPOT` against M1's `163.50 GB/s` GDDR6 ceiling (`~164.1 tok/s` ideal for `0.95 GB` weights) to separate GPU memory-bandwidth time from CPU Python/PyTorch dispatch overhead—setting up the exact bottleneck numbers for **Milestone 4 (Paged KV)** and **Milestone 8 (CUDA Graphs)**.
  - **Target modules:**
    - `runners/kv_generate.py` (`stream_generate_kv()`, `profile_kv_decode()`, `--prompt`, `--max-new-tokens`, `--max-seq-len`, `--temperature`, `--top-k`, `--profile-decode`, `--compare-naive`)
  - **Runnable check:** `.venv/bin/python -m runners.kv_generate --prompt "Explain in 3 sentences why GPUs excel at matrix multiplication." --max-new-tokens 128` streams identical greedy text to M2 with flat per-token decode latency (`TPOT`), and `--compare-naive` / `--profile-decode` prints the M2-vs-M3 latency/VRAM table plus GDDR6 bandwidth utilization and KV fragmentation metrics.

---

## Session Notes & Verified Outputs

### Session 1 — Contiguous KV Cache Buffer & Offset-Aware Attention (`engine/kv_cache.py`, `models/layers.py`)
- **What we built:**
  - [engine/kv_cache.py](../engine/kv_cache.py) implementing `ContiguousKVCache` with a pre-allocated 6D `FP16` GPU buffer `[num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim]`, in-place `update()`, zero-copy prefix view `get_kv()`, `bytes_per_token()`, `memory_bytes()`, `used_bytes()`, `utilization()`, and $O(1)$ `reset()`.
  - [engine/tests/test_kv_cache.py](../engine/tests/test_kv_cache.py) verifying exact VRAM allocation delta, `12,288 B/tok` accounting, `5`-token prefill + `3`-token decode updates, overflow checks, and `reset()`.
  - [models/layers.py](../models/layers.py) adding offset-aware `RotaryEmbedding.get_cos_sin(seq_len, start_pos=0)` and `cached_grouped_query_attention` (preserving M2's stateless `grouped_query_attention` intact).
- **Verified outputs (`python -m engine.tests.test_kv_cache` + layer-0 real-weight check):**
  - **KV buffer (`batch=1, max_seq_len=2048`):** shape `(24, 2, 1, 2, 2048, 64)` (`torch.float16`, `cuda:0`), `12,288 B/tok` (`12.0 KiB/tok`), `25,165,824 B` (`24.00 MiB`), `CUDA delta = 24.00 MiB`.
  - **5+3 prefill/decode smoke check:** `seq_len = 8`, `used = 96.0 KiB` (`0.39%` utilized of `24.00 MiB` reserved).
  - **Real Layer-0 equivalence (`Qwen2.5-0.5B-Instruct`, 5-token prefill + 3 single-token decodes vs. 8-token stateless `grouped_query_attention`):** `max_diff = 0.000139`, `mean_diff = 0.000008` (`torch.allclose` PASS within `1e-3`).

---

## Project Walkthrough Q&As

1. **Q: Why did you lay out `ContiguousKVCache` as `[num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim]`?**
   - **A:** Keeping `num_layers` and `2` (`K=0, V=1`) as the outer dimensions isolates each layer's `[B, H_kv, max_seq_len, d]` slice, matching the exact shape emitted by `k_proj`/`v_proj` after `.view(...).transpose(1, 2)` with zero transposes on write. Putting `head_dim` (`64`) innermost keeps each head vector stride-`1` contiguous in GDDR6, while slicing `[:end_pos]` returns zero-copy prefix views.
2. **Q: How did you verify your KV cache accounting and cached attention math in Session 1?**
   - **A:** [engine/tests/test_kv_cache.py](../engine/tests/test_kv_cache.py) measured the exact `torch.cuda.memory_allocated()` delta (`24.00 MiB` = `25,165,824 B` for `batch=1, max_seq_len=2048` at `12,288 B/tok`) and verified sequential `5`-token prefill + `3`-token decode writes (`seq_len=8`, `96.0 KiB` used = `0.39%` utilization). We also cross-checked real `Qwen2.5-0.5B-Instruct` Layer-0 `cached_grouped_query_attention` (`5+3` steps) against Milestone 2's stateless `grouped_query_attention` (`max_diff = 0.000139`, `mean_diff = 0.000008`).
3. **Q: Why did you reserve `24.00 MiB` upfront with `torch.empty` and only clear `self.seq_len = 0` on `reset()`?**
   - **A:** Pre-allocating avoids per-token `torch.cat` reallocations and allocator fragmentation during decode. Using `torch.empty` avoids an unnecessary `24 MiB` zero-fill write, and `reset()` is $O(1)$ because `update()` always overwrites `[start_pos : end_pos]` before attention reads `[:end_pos]`. At `seq_len = 8`, `99.61%` of that `24 MiB` slab sits idle—which directly motivates Milestone 4's 16-token paged KV blocks.

---

## Domain Interview Q&As

**Q: Should an LLM KV cache store pre-RoPE or post-RoPE keys, and why?**
- **A:** Store **post-RoPE `K`** (and unrotated `V`). Each token's absolute sequence position $m$ never changes once written, so applying RoPE at `[start_pos : start_pos + S]` before `kv_cache.update()` rotates each key exactly once. Storing pre-RoPE `K` would force every decode step to re-rotate all `0 .. start_pos - 1` cached keys on every layer.

**Q: How does causal masking differ between prefill (`S > 1`), chunked prefill (`start_pos > 0, S > 1`), and single-token decode (`S == 1`)?**
- **A:** Query row `i` sits at absolute position `start_pos + i` and must mask future keys `j > start_pos + i`.
  - **Initial / chunked prefill (`S > 1`):** Uses an upper-triangular mask `torch.triu(..., diagonal=start_pos + 1)` over `[S, total_len]`.
  - **Single-token decode (`S == 1`):** The lone query sits at `total_len - 1`, so every key in `[0, total_len - 1]` is in its causal past or self—skipping the mask altogether avoids allocating a `[1, total_len]` boolean tensor every step.

**Q: Why is `ContiguousKVCache` still memory-inefficient for multi-request serving even after eliminating $O(N^2)$ recomputation?**
- **A:** Contiguous caching reserves `max_seq_len` slots upfront per sequence in the batch (`24.0 MiB` per request for `max_seq_len=2048` on `Qwen2.5-0.5B`; `192.0 MiB` at `batch=8`). Short prompts/replies waste most of their reserved tail (**internal fragmentation**), and varying request lengths leave awkward gaps when slots are freed (**external fragmentation**)—both solved by **PagedAttention** (Milestone 4).
