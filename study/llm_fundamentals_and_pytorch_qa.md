# LLM Fundamentals, Qwen2.5 Architecture & PyTorch Reference (Q&A)

A living, concept-first Q&A notebook covering **how modern LLMs (like Qwen2.5) actually work**, **prefill vs. decode mechanics**, and **PyTorch tensor/API behaviors** encountered while building `mini-inference-engine`. Kept separate from the milestone logs so you can revisit core intuition anytime.

---

## 1. Tokenization, Embeddings & Next-Word Scoring (`lm_head`)

### Q: What do `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` and `tokenizer.encode(..., add_special_tokens=False)` do?
- **A:**
  1. `apply_chat_template(..., tokenize=False, add_generation_prompt=True)` wraps your raw user prompt string inside Qwen2.5's ChatML conversation tags (`<|im_start|>system...<|im_end|>\n<|im_start|>user...<|im_end|>\n<|im_start|>assistant\n`).
  2. `add_generation_prompt=True` appends the trailing `<|im_start|>assistant\n` turn-handoff cue so the model immediately generates the assistant's reply instead of continuing the user's text.
  3. Passing `tokenize=False` returns a plain string first so the next call—`tokenizer.encode(chat_prompt, add_special_tokens=False)`—converts it into integer token IDs without accidentally inserting duplicate BOS/special tokens.

### Q: What is inside `input_ids`, why wrap `[prompt_ids]` in extra brackets, and why `dtype=torch.long`?
- **A:** `input_ids` holds whole-number dictionary IDs (`0 .. 151,935` for Qwen2.5) assigned by the tokenizer—no vectors or math yet:
  - **Prefill:** all prompt token IDs, e.g. `[1, 42]`.
  - **Decode:** only the **1** newest generated token ID, e.g. `[1, 1]`.
  - **Extra brackets `[prompt_ids]`:** wraps a 1D Python list `[42]` into a 2D tensor `[1, 42]` to include the `batch_size = 1` dimension (`[B, seq_len]`).
  - **Why `dtype=torch.long` (`int64`):** `151,936` exceeds `int16` (`32,767`), **and** PyTorch's index-lookup ops (`F.embedding`) expect `int64` (`torch.long`) or `int32` index tensors—`torch.long` is PyTorch's standard index dtype.

### Q: What does `h = F.embedding(input_ids, self.weights.embed_tokens)` do, and what is `h`?
- **A:** `F.embedding` is **not** a matrix multiply—it is a pure **row lookup** into `embed_tokens` (`[151936, 896]` in `FP16` for `Qwen2.5-0.5B`).
  - For each integer ID in `input_ids`, it copies that word's `896`-number row vector:
    - Prefill `[1, 42]` → `h` has shape `[1, 42, 896]`
    - Decode `[1, 1]` → `h` has shape `[1, 1, 896]`
  - `h` is the **hidden state** (each token's running scratchpad vector). It starts with just the token's dictionary meaning before the 24 Transformer layers add context.

### Q: How does `lm_head` relate to `embed_tokens`, and what does `F.linear(h, self.weights.lm_head)` return?
- **A:** `lm_head` is the exact **reverse** of `embed_tokens`—and when `tie_word_embeddings=True` (as in `Qwen2.5-0.5B`), `lm_head` literally **points to the same `[151936, 896]` GPU weight table** as `embed_tokens` (saving ~260 MiB of VRAM).
  - Instead of looking up one row by ID, `F.linear(h, self.weights.lm_head)` computes `h @ lm_head.T`: it takes the final `[B, 1, 896]` hidden vector and takes a dot product against **all `151,936` vocabulary rows**, returning `[B, 1, 151936]` raw **logits** (unnormalized scores, one per candidate next token).
  - Greedy decoding (`torch.argmax`) deterministically picks the token ID with the highest logit; `sample_next_token` can optionally apply temperature / top-k sampling first.

### Q: Why slice `h[:, -1:, :]` before `lm_head` (`last_token_only=True`)?
- **A:** During next-token generation, we only ever sample a new token from the **last** position in the sequence. During a `42`-token prefill, running `lm_head` on all `42` positions creates `[1, 42, 151936]` (`~12.2 MiB` FP16) only to throw away the first `41` rows. Slicing `h[:, -1:, :]` first computes only `[1, 1, 151936]` (`~0.29 MiB`—`42×` smaller).

---

## 2. Positional Encoding & RoPE (Modern LLMs vs. Older Transformers)

### Q: If `cos` and `sin` are computed for each token's position, how do `pos = 0` and `pos = 1000` differ—and how does RoPE encode relative distance?
- **A:** Inside `apply_rope` ([models/layers.py](../models/layers.py#L65-L75)), each `head_dim = 64` vector is split into **`32` pairs** `(i, i + 32)`. Each pair rotates like a **2D clock hand spinning at a different speed** (`inv_freq = 1 / rope_theta^(2i / 64)`, with `rope_theta = 1,000,000.0` in Qwen2.5):
  - **Fastest pair (`i = 0`):** turns `1.0 rad` (`~57.3°`) per token.
  - **Medium pair (`i = 15`):** turns `~0.00154 rad` (`~0.088°`) per token → `~88.2°` after `1000` tokens.
  - **Slow pair (`i = 24`):** turns only `~1.8°` after `1000` tokens (preserving resolution out to `32k` context).
  - So even for the exact same word, `pos = 0` leaves all 32 hands at `0°`, while `pos = 1000` spins the fast and medium hands to a completely distinct multi-clock angle.
  - **Why relative distance works:** Because both `Q` (at `m`) and `K` (at `n`) are rotated, their dot product `Q_m · K_n` depends only on the **angle gap `(m - n) × inv_freq`** between their clock hands (`p0` vs `p1` has the exact same `1`-step hand gap as `p999` vs `p1000`).

### Q: Which vectors get rotated by RoPE—`Q` and `K`, or `K` and `V`? Why?
- **A:** **Only `Q` and `K` are rotated; `V` (Value) stays completely unrotated!**
  - `Q` and `K` are the *matching / addressing* vectors (`Q · K^T` decides which past tokens to attend to, which depends on token positions and distances).
  - `V` carries the *content/payload* that gets blended (`probs @ V`) once attention weights are chosen. Rotating `V` would scramble the semantic meaning itself with position angles.

### Q: Why doesn't Qwen2.5 add positional embeddings onto `h` before Layer 0 like GPT-2? Is RoPE unique to Qwen2.5?
- **A:** No—almost all modern open LLMs (**Qwen2.5, Llama, Mistral, Gemma, DeepSeek**) use **RoPE** instead of GPT-2/BERT's older **absolute input addition** (`h = embed[id] + pos_emb[pos]` before Layer 0):
  - **Older GPT-2 style:** Bakes position once into `h` at the bottom; deeper layers gradually blur exact relative distances and struggle past training context lengths.
  - **Modern RoPE style:** Keeps `h` (`embed_tokens[id]`) and `V` **100% position-free**, injecting crisp relative-distance rotations into `Q` and `K` at **every single layer**.

### Q: Why does `ContiguousKVCache` store post-RoPE `K` instead of pre-RoPE `K`?
- **A:** Every past token's absolute position `m` is fixed forever once written. Rotating `K` at `[start_pos : start_pos + S]` *before* storing it in `kv_cache` means each key is rotated **once**; storing pre-RoPE `K` would force every decode step to re-rotate all `0 .. start_pos - 1` cached keys across all `24` layers.

---

## 3. Transformer Layer Internals, Residual Highway & Three `RMSNorm`s

### Q: What happens inside each Transformer block (`_forward_block_cached`), and why does `swiglu_mlp` need no KV cache?
- **A:** Each of the `24` layers runs two residual sub-blocks around the running state `x`:
  1. `x = x + cached_grouped_query_attention(rms_norm(x, input_norm), ...)` — mixes information *across* tokens (needs cached past `K, V` from shelf `layer_idx` in `ContiguousKVCache`).
  2. `x = x + swiglu_mlp(rms_norm(x, post_attn_norm), ...)` — expands and contracts (`896 → 4864 → 896`) on **each token independently**. Because tokens never interact inside the MLP, it never reads past tokens and needs no KV cache (only processing `[B, 1, 896]` during decode).
  - The `+` (**residual connection**) lets each layer refine `x` incrementally rather than wiping out prior features.

### Q: Why are there three normalization weights (`input_norm`, `post_attn_norm`, `final_norm`), and do they use different formulas?
- **A:** All three execute the **exact same `rms_norm` formula** ([models/layers.py](../models/layers.py#L12-L16)) with the same `rms_norm_eps` (`1e-6`), **not** three different formulas. What differs is **where they sit** and their **49 separate learned `[896]` scale vectors** loaded from the model weights:
  - Think of `rms_norm` as a 2-step soundboard: (1) divide by the vector's RMS size (`rsqrt(mean(x^2) + eps)`) so overall volume resets to `1.0` without touching `x` on the residual highway, then (2) multiply each of the `896` channels by a learned `weight` vector:
    1. **`layer.input_norm` (`24` vectors × `[896]`):** before Attention; re-levels `x` and tunes the channels `Q/K/V` projections read.
    2. **`layer.post_attn_norm` (`24` vectors × `[896]`):** after `x + attn_out`, before `swiglu_mlp`; re-levels `x` again and tunes the channels the MLP reads.
    3. **`weights.final_norm` (`1` vector × `[896]`):** once after Layer `23`, before `lm_head`; cleans up `48` residual additions across depth before vocabulary scoring.

### Q: What is `rms_norm_eps` (`1e-6`), and why does `rms_norm` cast `x.float()`?
- **A:** `eps = 1e-6` prevents dividing by zero (`rsqrt(0)`) if a vector ever approaches all zeros. Casting `x.float()` (`FP32`) before squaring and averaging prevents `FP16` (`max 65,504`, `10`-bit mantissa) overflow or precision loss across `896` elements before casting back to `FP16`.

---

## 4. Prefill vs. Decode & Equivalence Verification

### Q: How do `prefill()` and `decode_step()` differ in [models/qwen2.py](../models/qwen2.py)?
- **A:** Both share `_forward_with_kv` (so the 24-layer loop isn't duplicated), but represent two distinct operational regimes:
  - **`prefill(input_ids, kv_cache)`:** calls `kv_cache.reset()`, runs at `start_pos = 0` on all `T_p` prompt tokens in parallel (`M = B · T_p`, **compute-bound** GEMMs), applies a causal mask (`diagonal=1`), and returns `[B, 1, vocab_size]` logits for the last prompt token.
  - **`decode_step(next_token_ids, start_pos, kv_cache)`:** validates shape `[B, 1]`, runs on `1` new token per sequence (`M = B`; **memory-bandwidth-bound** GEMV at `B = 1`), skips the causal mask (single query attends to all `0 .. start_pos` keys), appends 1 slot to `kv_cache`, and returns `[B, 1, vocab_size]` logits.

### Q: Why did `prefill()` (`step 0`) match stateless `forward()` to `0.00000`, while `decode_step()` (`steps 1..15`) had `0.025–0.115` max logit diff yet produced identical tokens?
- **A:**
  - At `step 0` (`42` prompt tokens), both `prefill()` and stateless `forward()` execute the exact same `M = 42` GEMMs with identical inputs → **bitwise-identical `0.00000` logit difference**.
  - During `steps 1..15`, stateless `forward()` runs `M = 43..57` GEMMs whereas `decode_step()` runs `M = 1` GEMVs. `cuBLAS` uses different reduction/tiling orders for GEMM vs. GEMV, producing tiny `FP16` rounding differences (`mean_diff ≈ 0.004–0.028`, `max_diff ≈ 0.025–0.115`) across `24` layers + `lm_head`, while greedy `argmax` tokens match `16/16`.

---

## 5. PyTorch Tensor & Operator Quick Reference

### Q: What is the difference between `h[:, -1:, :]` (slice) and `h[:, -1, :]` (integer index), and why did `h[:, -1, :]` silently produce `argmax = 0`?
- **A:**
  - **`h[:, -1:, :]` (slice):** keeps the axis with length `1` (`[B, T, D]` → `[B, 1, D]`). After `lm_head`, logits stay 3D `[B, 1, vocab_size]`, so `logits[0, -1]` is a 1D `[vocab_size]` vector.
  - **`h[:, -1, :]` (integer index):** **drops** the sequence axis (`[B, T, D]` → `[B, D]`). After `lm_head`, logits become 2D `[B, vocab_size]`. Downstream `logits[0, -1]` then indexes a **0D scalar** (just the last vocab logit!) instead of a `[vocab_size]` vector—`torch.argmax(scalar)` silently returns `0`, and subtracting `scalar - stateless_logits[0, -1]` broadcasts silently instead of raising a shape error!

### Q: Quick cheat sheet — what do these core PyTorch functions take and return in our engine?
| Call | Input Shapes | Output Shape | Key Behavior |
| :--- | :--- | :--- | :--- |
| `F.embedding(ids, weight)` | `ids`: `[B, S]` (`int64`), `weight`: `[V, D]` | `[B, S, D]` | Pure row lookup (no matmul); requires integer index dtype (`torch.long`). |
| `F.linear(x, weight, bias)` | `x`: `[..., K]`, `weight`: `[N, K]` | `[..., N]` | Computes `x @ weight.T + bias`; broadcasts across all leading dims (`[B, S, K]`). |
| `torch.matmul(a, b)` | `a`: `[B, H, S, d]`, `b`: `[B, H, d, T]` | `[B, H, S, T]` | Batched matrix multiply over the last 2 dims while keeping `[B, H]` independent. |
| `torch.triu(ones, diagonal=k)` | `(S, T)` `bool` matrix | `(S, T)` `bool` | `True` above diagonal `k` (`j > i + k - 1`); with `k = start_pos + 1`, masks only future keys. |
| `F.softmax(scores, dim=-1, dtype=torch.float32)` | `[B, H, S, T]` (`FP16`) | `[B, H, S, T]` (`FP32`) | Accumulates `exp` & sum along key axis `-1` in `FP32` for stability; cast `.to(q.dtype)` afterward. |
| `torch.argmax(vec)` | `[V]` 1D logits | `()` 0D `int64` scalar | Returns index of max element; extract Python `int` via `.item()` (note: causes implicit CPU-GPU sync). |
