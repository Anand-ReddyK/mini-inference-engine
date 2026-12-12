# Inference Optimizations & Memory Engineering Notes

A dedicated engineering reference for **cross-cutting inference optimizations**, **VRAM peak decompositions**, **GDDR6 (`163.5 GB/s`) bandwidth & crossover math**, and **configuration selection** across `mini-inference-engine`.

> **Interactive HTML Visualizers (open anytime in any browser):**
> - [Peak Prefill Tensor Stack & Scaling (32 → 4096)](./visuals/prefill_peak_tensor_stack.html)
> - [GDDR6 Bandwidth (`163.5 GB/s`), Chunk Size & Crossover Explorer](./visuals/bandwidth_and_chunk_explorer.html)

---

## 1. In-Place Causal Masking (`masked_fill_` vs. `masked_fill`)

- **Where:** [models/layers.py](../models/layers.py) (`grouped_query_attention` and `cached_grouped_query_attention`)
- **What changed:** `scores = scores.masked_fill(causal_mask, float("-inf"))` → `scores.masked_fill_(causal_mask, float("-inf"))`
- **Why it matters (VRAM & Bandwidth):**
  - Out-of-place `masked_fill` keeps the input `scores` tensor (`[B, H_q, S, T]`) alive while allocating a **second** `[B, H_q, S, T]` copy (`2×` score-grid peak) and writing the entire matrix back to GDDR6. At `T = 4999` (`H_q = 14`, `FP16`), that meant **`668 MiB + 668 MiB = 1,336 MiB`** before `F.softmax(..., dtype=torch.float32)` even ran.
  - In-place `masked_fill_` mutates `scores` directly inside its existing GPU buffer (**`0` extra bytes** allocated, and writes only the masked `-inf` cells).
- **Note on `causal_mask`:** `torch.triu(torch.ones((S, T), dtype=torch.bool), diagonal=start_pos + 1)` creates a `[S, T]` `1 B/cell` (`bool`) stencil with **no `H_q` head dimension** (`2.00 MiB` at `512 × 4096`), broadcast across all `14` query heads.

---

## 2. Chunked Prefill & Skipping Redundant `lm_head` Projections

- **Where:** [models/qwen2.py](../models/qwen2.py) (`QwenModel.prefill` + `_forward_with_kv(..., compute_logits=is_last_chunk)`)
- **How chunks combine without combining `logits`:**
  - Early chunks (`input_ids[:, start:end]`) run through all `24` Transformer layers solely for their **side effect on `kv_cache`**, writing post-RoPE `K` and `V` into slots `[start : end)`.
  - Subsequent chunks attend over all earlier cached slots `[0 : end)` via `diagonal = start_pos + 1`.
  - Only the **final chunk** (`end == seq_len`) computes `rms_norm(final_norm)` and `lm_head` (`h[:, -1:, :]` → `[B, 1, 151936]`, `0.29 MiB`). Early chunks pass `compute_logits=False`, avoiding both wasted `259.7 MiB` `lm_head` weight reads and `[1, chunk_size, 151936]` logits spikes (`148.4 MiB` at `chunk_size = 512`).
- **Why stateless `forward()` cannot chunk in `qwen2.py`:**
  - `prefill()` can loop over `input_ids[:, start:end]` at the model level only because `kv_cache` persists `K` and `V` across chunks for all `24` layers.
  - Stateless `forward()` has no KV cache, so chunking `input_ids` in `qwen2.py` would blind later chunks to earlier tokens. Bounding stateless `[B, H_q, T, T]` score memory requires chunking **query rows inside `grouped_query_attention`** ([models/layers.py](../models/layers.py)) once `q`, `k`, and `v` are computed.

---

## 3. Peak Prefill Tensor Stack & Measured `32 → 4096` Scaling

Verified on `NVIDIA GeForce GTX 1650 SUPER` (`4096 MiB` physical / `3.64 GiB` CUDA-visible, `163.50 GB/s` GDDR6, `chunk_size = 512`, `KV buffer = 48.05 MiB [max_seq = 4100]`):

| SeqLen | KV Decode `ms` (`tok/s`) | KV Read / step | Prefill Peak (`+Act`) | Decode Peak (`+Act`) | 5-Tensor Attention Theory |
|---:|---:|---:|---:|---:|---:|
| `32` | `18.97 ms` (`52.72`) | `0.38 MiB` | `1007.9` (`+9.2 MiB`) | `1007.1` (`+8.4 MiB`) | `0.23 MiB` |
| `64` | `19.31 ms` (`51.79`) | `0.75 MiB` | `1009.3` (`+10.6 MiB`) | `1007.1` (`+8.4 MiB`) | `0.66 MiB` |
| `128` | `19.15 ms` (`52.23`) | `1.50 MiB` | `1012.3` (`+13.6 MiB`) | `1007.3` (`+8.6 MiB`) | `2.18 MiB` |
| `256` | `19.20 ms` (`52.10`) | `3.00 MiB` | `1016.0` (`+17.3 MiB`) | `1007.7` (`+9.0 MiB`) | `7.93 MiB` |
| `512` | `18.97 ms` (`52.70`) | `6.00 MiB` | `1031.8` (`+33.1 MiB`) | `1008.6` (`+9.9 MiB`) | `30.00 MiB` |
| `1024` | `18.68 ms` (`53.53`) | `12.00 MiB` | `1062.0` (`+63.3 MiB`) | `1010.6` (`+11.9 MiB`) | `60.00 MiB` |
| `2048` | `18.06 ms` (`55.38`) | `24.00 MiB` | `1121.8` (`+123.1 MiB`) | `1014.0` (`+15.3 MiB`) | `120.00 MiB` |
| `4096` | `19.49 ms` (`51.31`) | `48.00 MiB` | `1242.3` (`+243.6 MiB`) | `1021.6` (`+22.9 MiB`) | `240.00 MiB` |

### Why Prefill Peak Grows Linearly (`+30 → +60 → +120 MiB`) Past `512`
Once `SeqLen > 512`, `S` is capped at `512`, so `QKV`, `MLP`, `o_proj`, and `lm_head` stay constant (`~3.6 MiB` fixed workspace). Every byte of growth from `512 → 4096` comes from **five `T`-wide tensors coexisting inside the final chunk** during `probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)` ([models/layers.py](../models/layers.py#L161-L178)):

| Coexisting Tensor (`S = 512`) | Shape & Dtype | `T = 511` | `T = 1023` | `T = 2047` | `T = 4095` |
|---|---|---:|---:|---:|---:|
| `k_all + v_all` (`7×` GQA `repeat_interleave`) | `2 × [1, 14, T, 64]` (`FP16`) | `1.75 MiB` | `3.50 MiB` | `7.00 MiB` | **`14.00 MiB`** |
| `causal_mask` (`torch.triu`) | `[512, T]` (`bool`, `1 B/cell`) | `0.25 MiB` | `0.50 MiB` | `1.00 MiB` | **`2.00 MiB`** |
| `scores` (`q @ k_all.T`, in-place masked) | `[1, 14, 512, T]` (`FP16`, `2 B`) | `7.00 MiB` | `14.00 MiB` | `28.00 MiB` | **`56.00 MiB`** |
| `F.softmax(scores, float32)` temp | `[1, 14, 512, T]` (`FP32`, `4 B`) | `14.00 MiB` | `28.00 MiB` | `56.00 MiB` | **`112.00 MiB`** |
| `.to(q.dtype)` output (`probs`) | `[1, 14, 512, T]` (`FP16`, `2 B`) | `7.00 MiB` | `14.00 MiB` | `28.00 MiB` | **`56.00 MiB`** |
| **5-Tensor Sum** | **Exact `8 B/cell` score peak + GQA/mask** | **`30.00 MiB`** | **`60.00 MiB`** | **`120.00 MiB`** | **`240.00 MiB`** |
| **Measured Step Delta (`Δ` Prefill `+Act`)** | | `—` | **`+30.2 MiB`** | **`+59.8 MiB`** | **`+120.5 MiB`** |

- **Why `Decode Peak (+Act)` stays tiny (`+8.4 → +22.9 MiB`):** Decode sets `S = 1`, shrinking `scores + softmax + mask` by `512×` (`< 0.5 MiB`), leaving only the `14.00 MiB` `7×` GQA `repeat_interleave` copy (`2 × 14 × 4096 × 64 × 2 B`) plus `~8.9 MiB` fixed workspace.

---

## 4. GDDR6 Weight Bandwidth (`163.5 GB/s`), Passes & `chunk_size` Trade-Off

Every prefill chunk streams the `24` Transformer layers (`682.6 MiB`) from **GDDR6 VRAM ↔ TU116 SMs**, and only the final chunk streams `lm_head` (`259.7 MiB`):

$$\text{Weights Streamed} = N_{\text{chunks}} \times 682.6\text{ MiB} + 259.7\text{ MiB}, \qquad N_{\text{chunks}} = \left\lceil \frac{T}{S} \right\rceil$$

$$\text{Peak Score + Softmax + Probs Bytes} \approx 8 \times B \times H_q \times S \times T_{\max} \quad (\text{plus } 7\times \text{GQA + mask})$$

### `SeqLen × chunk_size` Matrix (`Weights GiB / Peak Score+Probs+GQA VRAM`)

| `SeqLen` (`T`) | `S = 64` | `S = 128` | `S = 256` | `S = 512` (Default) | `S = 1024` | `Mono` (`S = T`) |
|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `5.6 GiB / 5.5 MiB` (`8×`) | `2.9 GiB / 9.0 MiB` (`4×`) | `1.6 GiB / 16 MiB` (`2×`) | **`0.9 GiB / 30 MiB`** (`1×`) | `0.9 GiB / 30 MiB` (`1×`) | `0.9 GiB / 30 MiB` (`1×`) |
| **`1024`** | `10.9 GiB / 11 MiB` (`16×`) | `5.6 GiB / 18 MiB` (`8×`) | `2.9 GiB / 32 MiB` (`4×`) | **`1.6 GiB / 60 MiB`** (`2×`) | `0.9 GiB / 116 MiB` (`1×`) | `0.9 GiB / 116 MiB` (`1×`) |
| **`2048`** | `21.6 GiB / 22 MiB` (`32×`) | `10.9 GiB / 36 MiB` (`16×`) | `5.6 GiB / 64 MiB` (`8×`) | **`2.9 GiB / 120 MiB`** (`4×`) | `1.6 GiB / 232 MiB` (`2×`) | `0.9 GiB / 456 MiB` (`1×`) |
| **`4096`** | `42.9 GiB / 44 MiB` (`64×`) | `21.6 GiB / 72 MiB` (`32×`) | `10.9 GiB / 128 MiB` (`16×`) | **`5.6 GiB / 240 MiB`** (`8×`) | `2.9 GiB / 464 MiB` (`4×`) | `0.9 GiB / 1,808 MiB` (**OOM**) |
| **`8192`** | `85.6 GiB / 88 MiB` (`128×`) | `42.9 GiB / 144 MiB` (`64×`) | `21.6 GiB / 256 MiB` (`32×`) | **`10.9 GiB / 480 MiB`** (`16×`) | `5.6 GiB / 928 MiB` (`8×`) | `0.9 GiB / 7.1 GiB` (**OOM**) |
| **`16384`** | `170.9 GiB / 176 MiB` (`256×`) | **`85.6 GiB / 288 MiB`** (`128×`) | **`42.9 GiB / 512 MiB`** (`64×`) | `21.6 GiB / 960 MiB` (`32×`) | `10.9 GiB / 1.8 GiB` (**OOM**) | `0.9 GiB / 28 GiB` (**OOM**) |
| **`32768`** | `341.6 GiB / 352 MiB` (`512×`) | **`170.9 GiB / 576 MiB`** (`256×`) | `85.6 GiB / 1.0 GiB` (`128×`) | `42.9 GiB / 1.9 GiB` (**OOM**) | `21.6 GiB / 3.6 GiB` (**OOM**) | `0.9 GiB / 112 GiB` (**OOM**) |

### Critical Hits in Prefill (Around `163.5 GB/s`)
1. **Left Wall (too small `S < 64`):**
   - `cuBLAS` tiles GEMMs in `64`-row blocks, so `S < 64` wastes compute lanes.
   - Each chunk pays `4.38 ms` of `682.6 MiB` weight BW (`@ 163.5 GB/s`) + `~14.3 ms` Python dispatch.
   - At `T = 4096`: `S = 512` (`8` passes) adds only **`36.7 ms`** of weight BW (`< 2%` of multi-second compute); `S = 64` (`64` passes) adds **`282 ms` BW + `915 ms` launch**; `S = 1` (`4096` passes) explodes to **`2.73 TiB` (`17.9 s` BW + `58.6 s` launch ≈ `76.5 s`)**.
   - Roofline ridge point at theoretical `TU116` `FP16` (`8.8 TFLOP/s ÷ 163.5 GB/s`) is **`S ≈ 54` tokens**.
2. **Right Wall (too large `S` or `T = 16k–32k`):**
   - Peak attention VRAM hits `1.8 GiB+` when `S = T = 4096` or `S = 512, T = 32768`, OOMing a `3.64 GiB` GPU.

---

## 5. Decode Bandwidth Crossover (`163.5 GB/s`, `SeqLen 32 → 32,768` × `Batch`)

- **From step #1 (`T = 1`):** `decode_step` (`M = 1` at `B = 1`) is **already 100% bandwidth-bound** on **`942.3 MiB` of model weights (`6.04 ms` @ `163.5 GB/s`)** + `~14.3 ms` Python launch overhead.
- **When does *KV cache traffic* overtake the `942.3 MiB` weights?**
  - **Current PyTorch (`7×` GQA `repeat_interleave` ≈ `168 KiB/tok` total GDDR6 traffic):**
    - Crosses weights at **`T ≈ 5,740` tokens even at `B = 1`!**
    - At `B = 1, T = 32,768`, `7×` GQA moves **`5.25 GiB` per token (`34.5 ms` pure KV BW)**, dropping decode throughput toward `~18 tok/s`.
  - **Zero-copy GQA / Custom CUDA PagedAttention (`12 KiB/tok` pure KV read, Milestone 10):**
    - Crosses weights only at **`B × T = 80,410` cached tokens** (`B = 1, T = 32,768` is still only `384 MiB` = `2.46 ms`, `40.8%` of weights; crosses at `B = 8, T ≈ 10,051` or `B = 16, T ≈ 5,025`).

| `SeqLen` (`T`) | Pure KV Read (`12 KiB/tok`, `B=1`) | Pure KV BW @ `163.5 GB/s` | PyTorch `7×` GQA Traffic (`B=1`) | `7×` GQA BW @ `163.5 GB/s` | Crossover @ `B=8` (Pure KV) |
|---:|---:|---:|---:|---:|---:|
| `1024` | `12.0 MiB` | `0.08 ms` | `168 MiB` | `1.08 ms` | `96 MiB` (`0.62 ms`) |
| `4096` | `48.0 MiB` | `0.31 ms` | `672 MiB` | `4.31 ms` | `384 MiB` (`2.46 ms`) |
| `5740` | `67.3 MiB` | `0.43 ms` | **`942 MiB`** | **`6.04 ms` (Crosses Weights!)** | `538 MiB` (`3.45 ms`) |
| `10051` | `117.8 MiB` | `0.76 ms` | `1.61 GiB` | `10.58 ms` | **`942 MiB` (`6.04 ms`, Crosses!)** |
| `16384` | `192.0 MiB` | `1.23 ms` | `2.63 GiB` | `17.24 ms` | `1.50 GiB` (`9.84 ms`) |
| `32768` | `384.0 MiB` | `2.46 ms` | `5.25 GiB` | `34.48 ms` | `3.00 GiB` (`19.69 ms`) |

---

## 6. Configuration Decision Guide (Performance vs. VRAM Cap vs. Bandwidth)

Use this checklist when tuning `chunk_size`, `max_seq_len`, and engine features on your hardware (`3.64 GiB` allocatable VRAM, `163.5 GB/s` GDDR6):

1. **Always keep active optimizations enabled:**
   - **In-place `masked_fill_`** (free `1×` score-grid savings, zero downside).
   - **`compute_logits=is_last_chunk`** (skips `259.7 MiB` `lm_head` reads and `148.4 MiB` logits allocations on early chunks).
2. **Choose `chunk_size` ($S$) from your target `T_max` and available VRAM headroom ($M_{\text{attn}}$):**
   $$S_{\max} \le \frac{M_{\text{attn}}}{8 \cdot B \cdot H_q \cdot T_{\max}}$$
   - **Short/medium contexts (`T ≤ 4096–8192`) with `~1.5 GiB` free VRAM:** **`chunk_size = 512`** (best balance: `8` passes at `4096`, `240 MiB` attn peak, `< 2%` extra weight BW).
   - **Tight VRAM (`< 1.0 GiB` free, e.g. multi-sequence batching) or `16k–32k` prompts:** drop to **`chunk_size = 256` (`T ≤ 16k`)** or **`128` (`T ≤ 32k`)**.
   - **Never go below `chunk_size = 64` during prefill:** `64`-row `cuBLAS` GEMM tiling + repeated `682.6 MiB` weight streaming + `14.3 ms` Python launch loops hurt latency without meaningful VRAM gain.
3. **Know which bottleneck each milestone attacks next:**
   - **KV buffer internal fragmentation (`91.75%` unused at `2048`):** Fixed in **Milestone 4** (16-token Paged KV Cache).
   - **Decode `~14.3 ms/tok` Python launch gap (`29.7%` BW util):** Fixed in **Milestone 8** (CUDA Graphs).
   - **Decode `7×` GQA `repeat_interleave` (`14 MiB` at `4k`, `5.25 GiB` traffic at `32k`) + `TTFT` `cuBLAS` `FP16` slowdown:** Fixed in **Milestone 10** (Custom CUDA PagedAttention kernel) / SRAM-tiled FlashAttention.

---

## 7. Skewed Batch Lengths (`500` vs. `200K`): Straggler Barrier, Split-K & Length Grouping

*(Out-of-roadmap production concepts—kept here since our 12-milestone plan builds standard per-`(seq, KV_head)` attention without Split-K or multi-pool length bucketing.)*

Even when an attention kernel skips padded blocks completely via `context_lens[i]` (`0 B` dummy reads), batching a very short sequence (`500` tokens = `32` blocks) with an extreme long-context sequence (`200K` tokens = `12,500` blocks) still hits two execution bottlenecks:

1. **Batch Barrier (Straggler TPOT):** Every sequence in a decode step shares one finish line before sampling the next token. Seq A finishes its `32` blocks almost immediately, then sits blocked waiting for Seq B's `12,500`-block scan.
2. **SM Underutilization:** When attention assigns **1 worker (thread block) per `(seq, KV_head)`**, Seq A's workers go idle early while most GPU SMs sit unused as Seq B's lone workers loop sequentially across `12,500` blocks.

### Production Mitigations
- **FlashDecoding (Split-K):** Splits a long sequence's `12,500` KV blocks across `K` parallel GPU workers (e.g., `8`–`32` splits running concurrently across SMs), then merges the partial attention outputs using online `log-sum-exp` reduction.
- **Length-Aware Batching / Grouping:** Batching similar-length requests together (or isolating extreme `200K` requests into separate steps/pools) prevents long-context stragglers from inflating short-request `TPOT`, trading off batch size when short traffic is sparse.
