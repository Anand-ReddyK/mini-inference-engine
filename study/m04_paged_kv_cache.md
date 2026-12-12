# Milestone 4 — Paged KV Cache: 16-Token Blocks & Block Manager

**Roadmap reference:** [plan.md](../plan.md#milestone-4--paged-kv-cache-16-token-blocks--block-manager)  
**Target deliverable:** Global 16-token paged GPU KV pool (`engine/paged_kv_cache.py`), virtual-to-physical block allocator & block table manager (`engine/block_manager.py`), paged-gather GQA & variable-position RoPE (`models/layers.py`, `models/qwen2.py`), and a multi-sequence paged runner + fragmentation/VRAM benchmark (`runners/paged_generate.py`) preserving Milestone 2 and Milestone 3 baselines.

---

## Carryover & Design Notes from Milestones 1–3

- **Why Milestone 3 Directly Motivates Paging:**
  - In Milestone 3 (`ContiguousKVCache`), a single `max_seq_len=2048` request reserved `24.00 MiB` (`12,288 B/tok` = `12.0 KiB/tok`), leaving **`91.75%` (`22.02 MiB`) unused** on a `169`-slot generation—and scaling to `batch=8` reserves `192.0 MiB` upfront regardless of actual reply lengths.
  - Partitioning KV memory into fixed **`block_size = 16` tokens** (`16 × 12,288 B = 196,608 B = 192.0 KiB/block`) eliminates external fragmentation and caps worst-case internal fragmentation at **`15` tokens (`180.0 KiB`, `< 1` block)** per active sequence.
- **Global Pool Layout (Designed for Milestones 5, 7, 8 & 10):**
  - Shape: **`[num_blocks, 2, num_layers, num_kv_heads, block_size, head_dim]`** in `torch.float16` on `cuda` (`num_layers=24`, `num_kv_heads=2`, `block_size=16`, `head_dim=64`).
  - Placing `num_blocks` at dimension `0` makes every physical block `pool[block_id]` a single contiguous **`192.0 KiB` slice**, which **Milestone 5** will swap directly between GPU VRAM and pinned CPU RAM (`swap_out` / `swap_in`) with one async DMA copy per block.
  - Keeping `BlockAllocator` (free-block stack + allocation tracking) separate from `BlockManager` (per-sequence logical-to-physical block tables) leaves clean seams for **Milestone 5** (host block IDs + preemption), **Milestone 7** (reference counting + content-addressed prefix caching), and **Milestone 8 / 10** (`block_tables` + `context_lens` GPU tensors).
- **Heterogeneous Batched Decode (`block_tables` + `context_lens` + per-seq RoPE):**
  - Unlike `ContiguousKVCache` (where a batch shares one `seq_len`), multiple sequences sharing `PagedKVCache` sit at **different context lengths** and span different numbers of blocks.
  - Supporting per-sequence `positions` (`[B]`) in `RotaryEmbedding` and masking padded/unfilled tail slots (`j >= context_lens[i]`) inside `paged_grouped_query_attention` ensures uninitialized `torch.empty` tail slots never leak into softmax.
- **Non-Destructive Baselines:** Keep [engine/kv_cache.py](../engine/kv_cache.py), `cached_grouped_query_attention`, `QwenModel.forward` / `prefill` / `decode_step`, [runners/naive_generate.py](../runners/naive_generate.py), and [runners/kv_generate.py](../runners/kv_generate.py) intact so naive, contiguous KV, and paged KV remain directly comparable.

---

## Session Plan

- [x] **Session 1: Global Paged KV Pool, Block Allocator & Block Tables (`engine/block_manager.py`, `engine/paged_kv_cache.py`)**
  - **Problem & concepts:**
    - OS-style virtual-to-physical paging for LLM KV caches: mapping logical sequence blocks (`0, 1, 2, ...`) to non-contiguous physical GPU block IDs (`free_blocks` stack), eliminating external fragmentation and bounding internal fragmentation to `< 1` block (`<= 15` tokens = `180.0 KiB`) per sequence.
    - Designing the 6D global pool `[num_blocks, 2, num_layers, num_kv_heads, 16, head_dim]`: why `num_blocks` is outer dim `0` (contiguous `192.0 KiB` DMA slices for Milestone 5) and `head_dim` is innermost (stride-`1` coalesced loads for Milestone 10).
    - Dynamic pool sizing from live `torch.cuda.mem_get_info()` minus an activation/workspace reserve (matching Milestone 1's headroom budget) plus an explicit `num_blocks` override for controlled stress tests (used later in Milestone 5).
    - Incremental slot allocation (`append_slots`) that only allocates a new physical block when crossing a `16`-token boundary, immediate block reclamation (`free_sequence`), and building padded GPU tensors `block_tables` (`[B, max_blocks]`) and `context_lens` (`[B]`).
  - **Target modules:**
    - `engine/block_manager.py` (`BlockAllocator`, `SequenceBlocks`, `BlockManager` with `allocate_sequence()`, `append_slots()`, `free_sequence()`, `build_block_tables()`, `fragmentation_stats()`)
    - `engine/paged_kv_cache.py` (`PagedKVCache` with `from_vram_headroom()`, `from_config()`, `compute_slot_mapping()`, `write_kv()`, `gather_kv()`, `bytes_per_block()`, `memory_bytes()`, `used_bytes()`)
    - `engine/tests/test_paged_kv_cache.py` (VRAM headroom sizing & `192.0 KiB/block` delta, interleaved multi-sequence growth across 16-token boundaries, non-contiguous physical writes/gathers, overflow on pool exhaustion, and leak-free block reclamation)
  - **Runnable check:** `.venv/bin/python -m engine.tests.test_paged_kv_cache` allocates a `PagedKVCache` on `cuda`, verifies exact `192.0 KiB/block` VRAM delta, interleaves multiple sequences growing across 16-token block boundaries, asserts zero block leaks on `free_sequence()`, and prints internal fragmentation (`< 1` block per sequence).

- [x] **Session 2: Paged-Gather GQA, Variable-Position RoPE & Model Parity (`models/layers.py`, `models/qwen2.py`)**
  - **Problem & concepts:**
    - Writing incoming post-RoPE `K` and `V` directly into non-contiguous `(phys_block_id, block_offset)` slots (`pos // 16`, `pos % 16`) for both multi-token prefill and single-token batched decode.
    - Gathering non-contiguous blocks into a temporary `[B, H_kv, max_blocks * 16, head_dim]` tensor via `pool[block_tables, :, layer_idx]` in PyTorch—and understanding why this extra gather copy + `7×` GQA expansion motivates Milestone 10's fused PagedAttention CUDA kernel.
    - Correctness-critical masking for partial/padded blocks: masking out `j >= context_lens[i]` (and `j > start_pos + q_i` during chunked prefill) so uninitialized `torch.empty` tail slots in a `16`-token block never corrupt softmax.
    - Extending `RotaryEmbedding` with per-sequence position lookup (`get_cos_sin_positions(positions)`) so a batched `decode_step_paged()` handles sequences at different lengths simultaneously while keeping M2/M3 `get_cos_sin()` callers unchanged.
  - **Target modules:**
    - `models/layers.py` (`RotaryEmbedding.get_cos_sin_positions`, `paged_grouped_query_attention`)
    - `models/qwen2.py` (`_forward_block_paged`, `_forward_with_paged_kv`, `prefill_paged()`, `decode_step_paged()`, and `--check-paged-equivalence` CLI check)
  - **Runnable check:** `.venv/bin/python -m models.qwen2 --check-paged-equivalence` verifies (1) single-sequence `prefill_paged()` + `decode_step_paged()` matches `ContiguousKVCache` across `16`-token boundaries (`16/16` greedy tokens), and (2) a heterogeneous `[2, 1]` batch of two sequences at different prompt lengths (`e.g., 23` and `45` tokens) matches independent single-sequence `ContiguousKVCache` logits and greedy tokens.

- [x] **Session 3: Multi-Sequence Paged Runner, Block Sharing & Contiguous vs. Paged Benchmark (`runners/paged_generate.py`)**
  - **Problem & concepts:**
    - Executing multiple mixed-length prompts against a single shared `PagedKVCache` pool: prefilling each sequence into dynamically allocated 16-token blocks, stepping active sequences together in batched `decode_step_paged()`, reclaiming finished (`EOS`) sequences' blocks immediately, and shrinking the active batch as sequences complete (previewing why Milestone 6 adds iteration-level continuous admission/mixed prefill+decode).
    - Auditing real VRAM & fragmentation savings against `ContiguousKVCache` (`batch=N, max_seq_len=2048`): comparing reserved KV pool size, live vs. wasted KV slots (`< 1 block/seq` internal fragmentation vs. M3's `91.75%` waste), and inspecting paged-gather `TPOT` overhead (`~gather + 7× GQA`) vs. contiguous decode.
  - **Target modules:**
    - `runners/paged_generate.py` (`generate_paged_batch()`, `benchmark_contiguous_vs_paged()`, `profile_paged_decode()`, `profile_batch_scaling()`, `--prompts`, `--max-new-tokens`, `--num-blocks`, `--compare-contiguous`, `--profile-decode`, `--profile-batch`)
  - **Runnable check:** `.venv/bin/python -m runners.paged_generate --compare-contiguous` runs a mixed-length multi-sequence workload sharing one physical KV pool, prints each sequence's allocated physical block IDs, live pool utilization, `< 1 block` per-sequence fragmentation, coherent streamed/collected replies, and a side-by-side VRAM/fragmentation/latency table vs. `ContiguousKVCache`.

---

## Session Notes & Verified Outputs

### Session 1 — Global Paged KV Pool, Block Allocator & Block Tables (`engine/block_manager.py`, `engine/paged_kv_cache.py`)
- **What we built:**
  - [engine/block_manager.py](../engine/block_manager.py) implementing `OutOfKVBlocksError`, `BlockAllocator` (LIFO free-block stack with atomic `allocate()` and double-free guard `_allocated`), `SequenceBlocks`, and `BlockManager` (incremental `append_slots()` allocating only across 16-token boundaries, immediate `free_sequence()`, `build_block_tables()` returning `[B, max_blocks]` + `[B]` `torch.int32` tensors, and `fragmentation_stats()`).
  - [engine/paged_kv_cache.py](../engine/paged_kv_cache.py) implementing `PagedKVCache` with global 6D `FP16` GPU pool `[num_blocks, 2, num_layers, num_kv_heads, 16, head_dim]`, live VRAM headroom sizing (`from_vram_headroom()` flushing PyTorch's caching allocator before `mem_get_info()`), `compute_slot_mapping()` handling both `[B]` decode and `[B, S]` prefill positions, vectorized scatter `write_kv()`, and `gather_kv()`.
  - [engine/tests/test_paged_kv_cache.py](../engine/tests/test_paged_kv_cache.py) verifying VRAM allocation delta, live headroom capacity, interleaved multi-sequence block allocation across 16-token boundaries, atomic `OutOfKVBlocksError` behavior, leak-free reclamation, and non-contiguous scatter/gather round-trip equality.
- **Verified outputs (`python -m engine.tests.test_paged_kv_cache`):**
  - **Capped pool (`128` blocks, `2,048` slots):** shape `(128, 2, 24, 2, 16, 64)` (`torch.float16`, `cuda:0`), `12,288 B/tok` (`12.0 KiB`), `196,608 B/block` (`192.0 KiB`), `Allocated VRAM = 24.00 MiB`, `CUDA delta = 24.00 MiB`.
  - **Uncapped live headroom pool (without model weights loaded, `reserve_mib=256.0`, `utilization=0.90`):** **`11,552` blocks** (`184,832` token slots, **`2,166.0 MiB`**).
  - **Interleaved multi-sequence allocation & reclamation:** `2` active sequences using `5/6` blocks (`53/80` slots, `27` tail slots `< 2` blocks), `OutOfKVBlocksError` left free blocks intact, and `free_sequence()` returned all `6/6` blocks with zero leaks.
  - **Non-contiguous scatter/gather roundtrip (`seq 1` `[0, 3]` at `18` tokens, `seq 2` `[1, 2]` at `20` tokens):** exact `torch.equal` PASS on both layer `0` and layer `23`.

### Session 2 — Paged-Gather GQA, Variable-Position RoPE & Model Parity (`models/layers.py`, `models/qwen2.py`)
- **What we built:**
  - [models/layers.py](../models/layers.py) adding `RotaryEmbedding.get_cos_sin_positions(positions)` (`[B]` or `[B, S]` -> `[B, 1, S, head_dim]`) and `paged_grouped_query_attention` (vectorized slot scatter, `gather_kv` block assembly, mandatory `v_all.masked_fill_(tail_mask, 0.0)` before `7×` GQA expansion, and in-place causal + tail/padding masking on `scores`), leaving M2/M3 `grouped_query_attention` and `cached_grouped_query_attention` untouched.
  - [models/qwen2.py](../models/qwen2.py) adding `_forward_block_paged`, `_forward_with_paged_kv` (computing RoPE cos/sin and `(phys_blocks, block_offsets)` slot mappings once per forward step), `prefill_paged()` (chunked at `chunk_size=512` using `block_tables[:, :active_blocks]`), `decode_step_paged()` (batched heterogeneous `context_lens`), and `--check-paged-equivalence`.
- **Verified outputs (`python -m models.qwen2 --check-paged-equivalence`):**
  - **Single-stream parity (`prompt=47 tokens`, `steps=16`):** `16/16` greedy tokens match `ContiguousKVCache`, `final block_table=[0, 1, 2, 3]`, `last max_logit_diff=0.04688`.
  - **Heterogeneous `[2, 1]` batched decode (`lens=(5, 47)`, `steps=16`):** `Seq 10` (`20` tokens, blocks `[3, 5]`) and `Seq 20` (`62` tokens, blocks `[2, 1, 0, 4]`) both matched independent `ContiguousKVCache` runs `16/16` tokens (`max_logit_diff=0.07812`, `6/32` blocks used, `14` wasted tail slots = `14.58%` internal fragmentation, `Peak VRAM = 987.2 MiB`).

### Session 3 — Multi-Sequence Paged Runner, Contiguous vs. Paged & `TU116` Batch Scaling (`runners/paged_generate.py`)
- **What we built:**
  - [runners/paged_generate.py](../runners/paged_generate.py) implementing `generate_paged_batch()` (per-sequence `prefill_paged()`, batched `decode_step_paged()`, immediate `EOS` block reclamation, and peak fragmentation/VRAM tracking), `benchmark_contiguous_vs_paged()`, `profile_paged_decode()` (sequence-length sweep `33` -> `8193`), and `profile_batch_scaling()` (batch-size sweep for per-sequence and aggregate throughput).
- **Verified outputs:**
  - **Contiguous vs. Paged (`python -m runners.paged_generate --compare-contiguous`, `2` prompts, `max_new_tokens=128`):**
    - `Contiguous (B=2, max_seq=2048)`: `48.00 MiB` reserved (`4,096` slots, `91.67%` internal frag); `B=1` decode = `54.51 tok/s` (`18.35 ms/tok`).
    - `Paged (16-tok blocks)`: `4.12 MiB` peak (`22` blocks / `352` slots, `8.24%` peak internal frag, **`11.6×` less KV**, `saved=43.88 MiB`), `Leaked blocks: 0`. Decode aggregate = `14.56 tok/s` (`mean step = 138.47 ms`).
  - **Decode Length Scaling (`python -m runners.paged_generate --profile-decode --compare-contiguous`, `iters=10`):**
    - `Gather Δ` stayed flat at **`+5.83` to `+6.47 ms`** from `SeqLen=33` (`18.50` vs `24.84 ms`) through `4097` (`18.55` vs `24.56 ms`), proving the `B=1` slowdown is fixed eager PyTorch kernel-launch overhead across `24` layers rather than memory copy size. At `8193`, both slowed (`28.34` vs `32.96 ms`) due to `~96 MiB` KV bandwidth traffic.
    - Memory waste dropped from `99.60%` (`Contiguous` at `33` tok) to `0.56 MiB` (`31.25%`, `<= 15` tail slots) at `33` tok and `0.18%` at `8193` tok.
  - **Batch Scaling & `TU116` `64`-Row GEMM Tile Staircase (`python -m runners.paged_generate --profile-batch`, `seq_len=128`, `iters=10`):**
    - `B=1` (`FP16 GEMV`): `25.16 ms` (`39.74 tok/s`).
    - `B=2..64` (`1 × 64-row FP16 SIMT tile`): `137.78 ms` (`14.52 agg`) at `B=2` up to `157.50 ms` (**`406.34 agg tok/s`**, `10.22×` vs `B=1`) at `B=64`.
    - `B=80..128` (`2 × 64-row tiles`): jumps to `301.30 ms` (`265.51 agg`) at `B=80`, recovering to `314.36 ms` (**`407.18 agg tok/s`**, `10.24×`) at `B=128`.
    - `B=150..200` (`3..4 × 64-row tiles`): `553.88 ms` (`270.81 agg`) at `B=150`, `595.88 ms` (`335.64 agg`) at `B=200`.

---

## Project Walkthrough Q&As

1. **Q: Why did you lay out `PagedKVCache.pool` as `[num_blocks, 2, num_layers, num_kv_heads, block_size, head_dim]` with `num_blocks` at dimension `0`?**
   - **A:** Placing `num_blocks` outermost makes every physical block `pool[block_id]` a single contiguous **`192.0 KiB` slice** `[2, 24, 2, 16, 64]`, so Milestone 5 can `swap_out` / `swap_in` a block between GPU VRAM and pinned CPU RAM in one async PCIe DMA transfer instead of 48 tiny per-layer copies. Keeping `head_dim` (`64`) innermost preserves stride-`1` coalesced memory loads (`128 B`) per head vector.
2. **Q: Why does `build_block_tables()` pad shorter rows with `0` to `max_blocks`, and what are the trade-offs?** ([engine/block_manager.py](../engine/block_manager.py#L139-L159))
   - **A:** Sequences in a decode batch have different `context_len`s and block counts (e.g., `[4, 7]` vs. `[1, 2, 5, 9]`), and GPU tensors must be rectangular. `build_block_tables()` pads shorter rows with dummy block ID `0` (`[B, max_blocks]`, `torch.int32`) alongside `context_lens` (`[B]`, `torch.int32`).
   - **Zero extra KV blocks allocated:** Padding with `0` only adds `4 B` per padded table entry; it does **not** reserve extra `192.0 KiB` KV blocks in VRAM, keeps `pool[block_tables]` in bounds (`0 < num_blocks`), and relies on Session 2's attention mask (`j >= context_lens[i]`) to zero out dummy slots before softmax.
   - **Skewed-batch caveat in PyTorch (`500` vs. `200K` tokens):** While `int32` table padding is tiny (`12,468 × 4 B = 48.7 KiB`), PyTorch's dense `gather_kv()` materializes `[B, max_blocks * 16, ...]` for every row—so a short sequence batched with an ultra-long one redundantly gathers and `7×`-expands dummy copies of block `0` (`~703 MiB/layer` across KV + scores/softmax), which Milestone 10's custom PagedAttention CUDA kernel eliminates by stopping at `context_lens[i]`.
3. **Q: Why does `from_vram_headroom()` call `torch.cuda.empty_cache()` before `torch.cuda.mem_get_info()`?**
   - **A:** PyTorch's caching allocator retains freed GPU tensors in its private pool rather than releasing them back to the CUDA driver immediately, causing `mem_get_info()` to underreport available VRAM after earlier allocations. Flushing the cache exposes true allocatable VRAM, while `reserve_mib=256.0` and `utilization=0.90` leave headroom for prefill score matrices and desktop spikes.
4. **Q: Why did `paged_grouped_query_attention` hit `NaN` logits on the very first run (`torch.empty` pool) even though `scores` masked tail slots to `-inf`?**
   - **A:** Earlier `ContiguousKVCache` runs freed `scores` buffers containing `-inf` back into PyTorch's caching allocator, and `PagedKVCache`'s `torch.empty(...)` inherited `6,005` non-finite entries in unpopulated tail slots (`42..47`). Even though `scores.masked_fill_(invalid_mask, -inf)` forces `softmax` probabilities on those slots to `0.0`, IEEE-754 arithmetic computes **`0.0 × (-inf) = NaN`** inside `torch.matmul(probs, v_all)`. Zeroing invalid slots in the temporary `v_all` copy (`v_all.masked_fill_(tail_mask, 0.0)`) before the `7×` GQA expansion eliminates the `NaN` with zero changes to `paged_cache.pool`.
5. **Q: Why did `Seq 10` and `Seq 20` match `16/16` greedy tokens in `--check-paged-equivalence` even with `max_logit_diff = 0.07812`?**
   - **A:** `decode_step_paged()` ran a batched `M=2` GEMM across both sequences simultaneously while the reference `ContiguousKVCache` ran separate `M=1` GEMVs. Different `cuBLAS` `FP16` reduction/tiling orders introduce `~0.04–0.08` max logit rounding differences without flipping any non-tied `argmax` choice (which also explained why running a finished `"What is 2+2?"` prompt past `<|im_end|>` earlier hit a `0.039` post-EOS tie!).
6. **Q: Why does `B=1` decode run at `~40–54 tok/s` (`~18–25 ms/step`), drop to `14.5 tok/s` (`~138 ms/step`) at `B=2`, and then jump in `64`-row steps (`64 -> 80 -> 128 -> 150`) on GTX 1650 SUPER (`TU116`)?**
   - **A:** At `M = B = 1`, `cuBLAS` runs a bandwidth-bound `FP16 GEMV` (`~160 GB/s`). For `M >= 2`, `cuBLAS` switches to `64`-row GEMM tiling (`ceil(M / 64)` tiles). Because `TU116` has **0 Tensor Cores**, `cuBLAS` falls back to an untuned `FP16 SIMT` software loop costing `~140–150 ms` per `64`-row tile: `B=2..64` runs `1` tile (`B=2` wastes `62/64` rows, while `B=64` hits `406.34 tok/s`), `B=80..128` crosses `64` and runs `2` tiles (`~301–314 ms`), and `B=150..200` runs `3–4` tiles (`~554–596 ms`). (Interactive visual: [study/visuals/tu116_gemm_tiling_walkthrough.html](visuals/tu116_gemm_tiling_walkthrough.html).)

---

## Domain Interview Q&As

**Q: How does KV paging eliminate external fragmentation and bound internal fragmentation compared to `ContiguousKVCache`?**
- **A:** `ContiguousKVCache` reserves `max_seq_len` upfront per request (`24.00 MiB` at `max_seq_len=2048`, wasting `91.75%` on a `169`-token run), and variable-length contiguous slabs still suffer **external fragmentation** (free holes too small for new long sequences). Partitioning the pool into uniform `16`-token (`192.0 KiB`) physical blocks lets any free block satisfy any sequence at any position (**`0` external fragmentation**) and restricts waste solely to the final partially filled block—strictly **`<= 15` tokens (`180.0 KiB`, `< 1` block)** per active sequence.

**Q: Why must `BlockAllocator.allocate()` and `BlockManager.append_slots()` be atomic?**
- **A:** If `append_slots()` mutated `seq.context_len` or partially popped blocks before failing on `OutOfKVBlocksError`, a memory-pressure event would leak blocks or corrupt the sequence's token offset. Checking `len(self._free_blocks) < count` before popping (and allocating before updating `context_len`) ensures failed allocations leave both the pool and sequence state clean for Milestone 5 preemption/swapping.

**Q: Why use `torch.int32` instead of `torch.int64` for `block_tables` and `context_lens`?**
- **A:** Physical block counts on a `4–80 GB` GPU fit easily inside signed 32-bit integers (`2^31 - 1`), and `int32` halves metadata size and global memory bandwidth compared to `int64` while working natively with both PyTorch tensor indexing and custom CUDA kernels (Milestone 10).

**Q: Why is masking `scores` to `-inf` insufficient when attention reads padded `torch.empty` KV blocks in PyTorch, and how do custom CUDA kernels avoid this?**
- **A:** In `probs @ V`, setting `scores[..., j] = -inf` yields `probs[..., j] = 0.0`, but IEEE-754 defines `0.0 * NaN = NaN` and `0.0 * (±Inf) = NaN`. Whenever `gather_kv` reads uninitialized `torch.empty` slots in `V` containing `-inf` or `NaN` from freed buffers, `probs @ V` becomes `NaN`. In PyTorch, you must zero invalid `V` slots (`v_all.masked_fill_(tail_mask, 0.0)`) or zero-initialize the pool; a custom CUDA PagedAttention kernel (Milestone 10) loops strictly over `0 <= j < context_lens[i]` and never loads tail slots at all.

**Q: How does batched decode handle sequences at different context lengths with RoPE and paged KV blocks?**
- **A:** Each sequence passes its own current position (`positions = context_lens - 1`, shape `[B]`) into `RotaryEmbedding.get_cos_sin_positions(positions)` (`[B, 1, 1, head_dim]`), rotates `Q/K` at its true sequence offset, scatters `K/V` into `(block_tables[i, pos // 16], pos % 16)`, and masks attention scores/values at `kv_pos >= context_lens[i]` so shorter sequences never attend to padded blocks.

**Q: Why does batching `B=2..4` sometimes hurt latency/throughput on non-Tensor-Core GPUs, and why does `B=1` paged decode have a flat `~6 ms` overhead in eager PyTorch?**
- **A:** (1) Eager PyTorch paged attention launches ~250+ small indexing/scatter/gather/mask kernels per step across 24 layers, creating a fixed `~6 ms` CPU/CUDA launch overhead independent of sequence length (`33..4097`), which a fused CUDA PagedAttention kernel eliminates. (2) Without Tensor Cores (`TU116`), `M >= 2` falls off the fast `GEMV` path into `64`-row `FP16 SIMT` GEMM tiles, so small batches (`B=2..4`) pay the full `64`-row tile cost while leaving `~94–97%` of tile rows padded; batching only pays off once `B` fills enough of the `64`-row tile (e.g., `B >= 8`, peaking at multiples of `64`).
