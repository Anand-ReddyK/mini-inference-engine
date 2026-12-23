# Milestone 5 — VRAM Exhaustion, Preemption & CPU/RAM Offloading

**Roadmap reference:** [plan.md](../plan.md#milestone-5--vram-exhaustion-preemption--cpuram-offloading)  
**Target deliverable:** Pinned CPU host-RAM KV pool & async CUDA copy-stream `SwapManager` (`engine/swap_manager.py`), preemption & swap lifecycle manager (`engine/preemption.py`, clean `BlockManager` block-transfer hooks in `engine/block_manager.py`), and an oversubscribed multi-sequence swapping runner & telemetry benchmark (`runners/swap_generate.py`) preserving all Milestone 2–4.5 baselines.

---

## Carryover & Design Notes from Milestones 1, 4 & 4.5

- **Exact Block & PCIe Hardware Baseline (`GTX 1650 SUPER`, PCIe Gen 3 ×16):**
  - Each `PagedKVCache` physical block is a contiguous **`192.0 KiB`** (`196,608 B`) slice `[2, 24, 2, 16, 64]` in `FP16`, because `num_blocks` was placed at dimension `0` in Milestone 4 specifically for single-slice DMA transfers (`pool[block_id]`).
  - From Milestone 1 (`m01_gpu_probe.py`), PCIe Gen 3 ×16 theoretical unidirectional peak is **`15.75 GB/s`**, and real **pinned** DMA measured **`12.82–12.88 GB/s` H2D (`swap_in`)** and **`13.05–13.12 GB/s` D2H (`swap_out`)**, taking `~0.016–0.018 ms` per isolated `192 KiB` block (`~0.015 ms` amortized).
  - By contrast, **pageable** `D2H` (`swap_out`) collapsed to **`2.33–4.50 GB/s`** at `192 KiB` (up to `4.6×` slower) and silently forces synchronous CPU staging copies, proving `pin_memory=True` + dedicated CUDA copy stream(s) are mandatory.
- **Why Milestone 4.5 Makes Swap Overhead Visible & Measurable:**
  - With Skinny-M enabled, `B = 2..16` decode takes **`~22.4–24.7 ms/step`** instead of `~138 ms`. Swapping out a `64`-block (`12.0 MiB`) sequence takes `~1 ms` over pinned PCIe—small enough to be practical, yet large enough to measure cleanly against decode step latency and compare against recomputation cost.
- **Clean Seam for Milestone 6 (Continuous Batching Scheduler):**
  - Milestone 5 focuses on **memory exhaustion handling, DMA correctness, preemption policy, and swap telemetry** under a static prompt batch (matching `runners/paged_generate.py`'s batch loop).
  - Keeping `SwapManager` (GPU↔Host block DMA) and `PreemptionManager` / `BlockManager` swap hooks cleanly decoupled means **Milestone 6** can plug them directly into its iteration-level `WAITING / RUNNING / SWAPPED / FINISHED` scheduler with zero rewrite.
- **Non-Destructive Baselines:** Keep [engine/tests/test_paged_kv_cache.py](../engine/tests/test_paged_kv_cache.py), [runners/paged_generate.py](../runners/paged_generate.py), and [runners/compare_gemm.py](../runners/compare_gemm.py) intact and runnable.

---

## Session Plan

- [x] **Session 1: Pinned CPU Host Pool & Async CUDA `SwapManager` (`engine/swap_manager.py`)**
  - **Problem & concepts:**
    - Why a `PagedKVCache` with zero external fragmentation still hits `OutOfKVBlocksError` when concurrent sequences exceed `num_gpu_blocks`, and why offloading to CPU RAM prevents OOM crashes.
    - Allocating a bounded **pinned host-RAM block pool** (`[num_host_blocks, 2, num_layers, num_kv_heads, block_size, head_dim]`, `torch.float16`, `pin_memory=True`) managed by a second `BlockAllocator` (`host_allocator`)—and understanding why pinned RAM must be bounded (page-locked `mlock`-style memory cannot be paged to disk by Linux).
    - Executing async block transfers (`non_blocking=True`) on dedicated `torch.cuda.Stream()`s (`swap_out_stream` / `swap_in_stream`), plus **CUDA event synchronization** (`record_event` / `wait_stream` / `synchronize`) so the GPU never overwrites an outgoing block before `D2H` finishes (`swap_out`) or reads an incoming block before `H2D` finishes (`swap_in`).
    - Comparing single-block `pool[gid]` vs. batched/contiguous multi-block staging vs. per-block `copy_` overhead on PCIe, and measuring true `swap_out` (`D2H`) and `swap_in` (`H2D`) bandwidth (`GB/s`) against Milestone 1's `13.0 GB/s` pinned ceiling.
  - **Target modules:**
    - `engine/swap_manager.py` (`OutOfHostBlocksError`, `SwapStats`, `SwapManager` with `host_pool`, `host_allocator`, `swap_out(gpu_pool, gpu_block_ids) -> list[int]`, `swap_in(gpu_pool, host_block_ids, gpu_block_ids) -> None`, `free_host_blocks()`, `stats()`)
    - `engine/tests/test_swap_manager.py` (bit-exact GPU→Host→GPU round-trip restoring blocks to *different* physical GPU block IDs, GPU slot overwrite test verifying stream/event safety, `OutOfHostBlocksError` atomicity check, and `1` / `16` / `64`-block `D2H` & `H2D` bandwidth microbenchmark)
  - **Runnable check:** `.venv/bin/python -m engine.tests.test_swap_manager` passes bit-exact `torch.equal` round-trip tests across non-contiguous blocks (restored to scrambled GPU block IDs) and prints measured `swap_out` (`D2H`) and `swap_in` (`H2D`) `GB/s` vs. PCIe Gen 3 ×16 `15.75 GB/s` peak.

- [x] **Session 2: Preemption Policy, Swap Lifecycle & `QwenModel` Parity (`engine/block_manager.py`, `engine/preemption.py`)**
  - **Problem & concepts:**
    - Handling `OutOfKVBlocksError` cleanly during `prefill` or batched `decode_step`: **preemption** (victim selection, block eviction, and restoration).
    - **Victim selection & livelock prevention:** Why evicting the **newest / lowest-priority running sequence** (LIFO) lets the oldest running sequence finish and release blocks quickly, whereas evicting the oldest sequence risks ping-pong thrashing; plus guarding against impossible requests (`blocks_needed > num_gpu_blocks`, `InsufficientKVPoolError`).
    - **Swap vs. Recompute trade-off:** Quantifying when offloading KV blocks over `~13 GB/s` PCIe (`~0.015 ms/block` = `~0.94 µs/tok`) beats dropping blocks and re-prefilling `context_len` tokens on `TU116` (`cuBLAS` prefill cost).
    - Tracking `RUNNING` vs. `SWAPPED` sequence states (`SwappedSequence` holding `host_block_ids` + `context_len` + pending token state) and extending `BlockManager` with clean, non-breaking block-ownership transfer helpers (`detach_sequence_blocks()` / `restore_sequence_blocks()`) so GPU blocks are freed *only after* `SwapManager` guarantees `D2H` completion—and restored to *fresh* GPU physical block IDs when headroom returns.
  - **Target modules:**
    - `engine/block_manager.py` (clean non-breaking helpers to release/re-attach physical GPU blocks for an existing `seq_id` while keeping all Milestone 4 APIs and tests intact)
    - `engine/preemption.py` (`InsufficientKVPoolError`, `SwappedSequenceState`, `PreemptionManager` implementing LIFO victim selection, `preempt_until_free(required_blocks, running_seq_ids, protected_seq_id)`, `can_swap_in()`, `swap_in_next()`, `free_swapped()`, and `0`-leak tracking across GPU + Host allocators)
    - `engine/tests/test_preemption.py` (runs `engine.tests.test_paged_kv_cache` equivalence check AND tests `Qwen2.5-0.5B` end-to-end forced preemption on a tiny `24`-block or `32`-block GPU pool: preempts a sequence mid-decode to CPU RAM while another sequence completes, swaps it back in to different GPU block IDs, and asserts `100%` greedy token + tight logit parity against an unconstrained un-preempted run, with `0` GPU/Host block leaks)
  - **Runnable check:** `.venv/bin/python -m engine.tests.test_preemption` (and `.venv/bin/python -m engine.tests.test_paged_kv_cache` for regression) passes forced mid-decode `Qwen2.5-0.5B` preemption parity against an unconstrained run with `0` leaked GPU or host blocks.

- [x] **Session 3: Oversubscribed Paged Runner & Swap Telemetry Benchmark (`runners/swap_generate.py`)**
  - **Problem & concepts:**
    - Serving an oversubscribed concurrent batch on a deliberately tight GPU KV pool (e.g., `--num-blocks 48` = `768` token slots, smaller than the combined prompt + generation KV footprint of `4+` concurrent requests) without OOM.
    - Designing the swap-aware decode & restore loop:
      1. Before `append_slots` (or when `OutOfKVBlocksError` strikes), preempt victim sequence(s) from the tail of the active batch via `PreemptionManager` so the remaining batch completes cleanly.
      2. After `EOS` / `max_new_tokens` frees GPU blocks, restore `SWAPPED` sequences in FIFO order once enough GPU blocks (plus a small decode-runway headroom margin to prevent immediate ping-pong re-preemption) are available.
    - Auditing real serving telemetry: total requests completed (`100%` vs. OOM without swapping), preemption count, total blocks swapped out/in, real measured `D2H` & `H2D` `GB/s`, swap time as `%` of total wall time, and side-by-side comparison vs. an unconstrained `PagedKVCache` pool.
  - **Target modules:**
    - `runners/swap_generate.py` (`SwapEvent`, `SwapBatchReport`, `generate_with_swapping()`, `benchmark_swap_vs_unconstrained()`, CLI `--num-blocks`, `--host-blocks`, `--headroom-blocks`, `--max-new-tokens`, `--compare-unconstrained`, `--prompts`) reusing helpers from `runners/paged_generate.py`.
  - **Runnable check:** `.venv/bin/python -m runners.swap_generate --num-blocks 48 --max-new-tokens 128 --compare-unconstrained` serves all concurrent prompts cleanly under tight VRAM (`48` blocks = `9.0 MiB` GPU KV pool), prints the chronological preemption/restore event log, reports `0` leaked GPU & host blocks, real `swap_out`/`swap_in` `GB/s`, and side-by-side latency vs. an unconstrained pool.

---

## Session Notes & Verified Outputs

### Session 1 — Pinned CPU Host Pool & Async CUDA `SwapManager` (`engine/swap_manager.py`)
- **What we built:**
  - [engine/swap_manager.py](../engine/swap_manager.py): `OutOfHostBlocksError`, `SwapStats`, and `SwapManager` owning a bounded `pin_memory=True` CPU block pool `[num_host_blocks, 2, 24, 2, 16, 64]`, a host `BlockAllocator`, and a dedicated FIFO `copy_stream` executing per-block `non_blocking=True` `cudaMemcpyAsync` transfers (`host_pool[hid].copy_(gpu_cache.pool[gid])` and reverse) with `wait_stream` RAW/WAR guards and `torch.cuda.Event` timing.
  - [engine/tests/test_swap_manager.py](../engine/tests/test_swap_manager.py): Verified bit-exact non-contiguous GPU→Host→GPU round-trip restored to scrambled GPU block IDs, `sync=False` async overwrite stream safety, atomic `OutOfHostBlocksError`, and a `1` to `1024`-block (`0.19 MiB` to `192.00 MiB`) PCIe swap sweep.
- **Verified outputs (`python -m engine.tests.test_swap_manager`):**
  - **Correctness & stream safety:** `4`-block remapped round-trip `[PASS]` (`D2H=8.89 GB/s`, `H2D=7.48 GB/s`); `sync=False` immediate GPU zero-overwrite test + atomic `OutOfHostBlocksError` `[PASS]` (`0` leaked host blocks).
  - **PCIe Swap Bandwidth Sweep (`GTX 1650 SUPER`, PCIe Gen 3 ×16 `15.75 GB/s` peak):**
    - `1` block (`0.19 MiB`): `D2H 0.032 ms (6.21 GB/s)` | `H2D 0.034 ms (5.79 GB/s)` | `32.8 µs/block (0.0328 ms)`
    - `8` blocks (`1.50 MiB`): `D2H 0.147 ms (10.71 GB/s)` | `H2D 0.160 ms (9.81 GB/s)` | `19.2 µs/block (0.0192 ms)`
    - `16` blocks (`3.00 MiB`): `D2H 0.271 ms (11.62 GB/s)` | `H2D 0.298 ms (10.55 GB/s)` | `17.8 µs/block (0.0178 ms)`
    - `64` blocks (`12.00 MiB`): `D2H 1.028 ms (12.24 GB/s)` | `H2D 1.143 ms (11.01 GB/s)` | `17.0 µs/block (0.0170 ms)`
    - `128–1024` blocks (`24–192 MiB`): plateaus at **`12.09–12.38 GB/s` D2H** and **`11.06–11.15 GB/s` H2D** (`~16.8–17.0 µs/block` avg = `~34 µs` round-trip per `16`-token block).

### Session 2 — Preemption Policy, Swap Lifecycle & `QwenModel` Parity (`engine/block_manager.py`, `engine/preemption.py`)
- **What we built:**
  - [engine/block_manager.py](../engine/block_manager.py): Added non-breaking `blocks_needed_for_append()` and `restore_sequence()` (allocating fresh GPU physical blocks and enforcing `num_blocks == _blocks_needed(context_len)`).
  - [engine/preemption.py](../engine/preemption.py): `InsufficientKVPoolError`, `SwappedSequenceState`, `PreemptionStats`, and `PreemptionManager` implementing LIFO victim preemption (`ensure_free_blocks`, `preempt_sequence`), FIFO restoration (`can_restore_next`, `restore_next`), and leak-free cleanup (`free_all_swapped`).
  - [engine/tests/test_preemption.py](../engine/tests/test_preemption.py): Verified LIFO/FIFO ordering + `InsufficientKVPoolError`, bitwise-exact single-sequence mid-decode swap parity (`pool.fill_(-77.0)` poison test), and real 2-sequence forced contention parity on a `7`-block (`1.31 MiB`) GPU KV pool.
- **Verified outputs:**
  - **M4 regression (`python -m engine.tests.test_paged_kv_cache`):** `PASS` (`7,654` live blocks / `1435.1 MiB`, scatter/gather roundtrip `PASS`).
  - **Preemption & `Qwen2.5-0.5B` parity (`python -m engine.tests.test_preemption`):**
    - Policy & bounds: `[PASS] LIFO eviction, FIFO restore, InsufficientKVPoolError & 0-leak cleanup`.
    - Single-sequence mid-decode swap (with VRAM pool poison & shifted GPU block IDs): **`24/24` tokens | `max_logit_diff = 0.00000` | `0` leaks**.
    - Forced 2-sequence contention (`7`-block GPU KV pool): **`24/24` tokens match** on both sequences | `preemptions = 1`, `restores = 1`, `swapped = 4 out / 4 in` | `D2H = 8.38 GB/s`, `H2D = 8.07 GB/s` | **`0` GPU or Host leaks**.

### Session 3 — Oversubscribed Paged Runner & Swap Telemetry Benchmark (`runners/swap_generate.py`)
- **What we built:**
  - [runners/swap_generate.py](../runners/swap_generate.py): `SwapEvent`, `SwapBatchReport`, `generate_with_swapping()` (oversubscribed prefill preemption, LIFO victim eviction on boundary `OutOfKVBlocksError`, immediate `EOS` block reclamation, hysteresis-guarded `headroom_blocks` FIFO swap-in with `effective_headroom=0` anti-deadlock fallback when `active` empties, and `try/finally` leak-free cleanup), `print_swap_report()`, and `benchmark_swap_vs_unconstrained()`.
- **Verified outputs (`python -m runners.swap_generate --compare-unconstrained`, `8` prompts, `GPU pool = 48` blocks = `9.00 MiB`, `Host pool = 512` blocks = `96.0 MiB`):**
  - **Oversubscription & Timeline:** Peak demand reached **`62` blocks (`11.62 MiB`, `1.29×` oversubscribed vs. `48`-block cap)** — serving `8/8` requests (`778` tokens) cleanly without OOM:
    - `step=81`: `SWAP_OUT seq=7` (`8` blocks, `119` tok) | `free_gpu_after=8`
    - `step=102`: `SWAP_OUT seq=6` (`10` blocks, `147` tok) | `free_gpu_after=10`
    - `step=126`: `SWAP_IN seq=7` (`8` blocks, `119` tok) | `free_gpu_after=7`
    - `step=128`: `SWAP_IN seq=6` (`10` blocks, `147` tok) | `free_gpu_after=30` (after `seq 2..5` finished)
  - **Swap DMA Telemetry:** `swap_out = 2` (`18` blocks, `0.35 ms`, **`10.24 GB/s`**) | `swap_in = 2` (`18` blocks, `0.51 ms`, **`6.99 GB/s`**) | **Total Swap DMA = `0.85 ms` (`0.02%` of `4,442.97 ms` decode wall)** | **`Leaked GPU = 0, Host = 0`**.
  - **Unconstrained (`512` blks, peak `66` blks) vs. Swapping (`48` blks, peak `62` blks):**
    - `Unconstrained`: `778` toks in `3,110.02 ms` (**`250.16 agg tok/s`**), `Peak VRAM = 1,060.2 MiB`.
    - `Swapping`: `778` toks in `4,442.97 ms` (**`175.11 agg tok/s`**), `Peak VRAM = 972.6 MiB` (`-87.6 MiB`), `Greedy matches = 7/8`.
    - **Key Systems Insight:** PCIe DMA itself cost only **`0.85 ms` (`0.02%`)**; the `~1.33 s` (`250.16 -> 175.11 tok/s`) throughput drop came from **`45` extra serial decode steps (`172` vs. `~127`)** at small batch size (`B=1..2`) after `seq 6` & `seq 7` were parked while `seq 2..5` finished—directly motivating Milestone 6's continuous batching scheduler (admitting/restoring sequences into active batches ASAP to preserve high `B` batch efficiency).
  - **Fair Capped-VRAM OOM Sweep (`--compare-oom-sweep --num-blocks 80` [`15.00 MiB`, `1,280` slots], `B = 2..12`):**
    - `B=2..6` (`22..66` blks): Both Paged and Swapping pass (`83.61 -> 235.95` vs. `82.10 -> 228.45 agg tok/s`, `0` preempts).
    - `B=8` (`87` blks): Paged **`OOM (crashed)`** | Swapping **`OK (8/8)`** (`1` preempt, `0.41 ms` DMA, **`293.02 tok/s`**).
    - `B=10` (`104` blks): Paged **`OOM (crashed)`** | Swapping **`OK (10/10)`** (`3` preempts, `1.05 ms` DMA, **`298.80 tok/s`**).
    - `B=12` (`119` blks, `1.49×` oversubscribed): Paged **`OOM (crashed)`** | Swapping **`OK (12/12)`** (`7` preempts, `2.23 ms` DMA, **`313.80 tok/s`**).
  - **Pure Swap Overhead vs. Context Length at Fixed `B=4` (`--profile-swap-context --swap-batch-size 4`, zero batch-shrink penalty):**
    - `T=128` (`32` blks, `6.0 MiB`): In-VRAM `23.68 ms (168.9 tok/s)` | `H2D 0.58 ms` (`24.49 ms`, `163.3 tok/s`, **`1.03×`**) | `D2H+H2D 1.14 ms` (`26.64 ms`, `150.2 tok/s`, **`1.12×`**).
    - `T=256` (`64` blks, `12.0 MiB`): In-VRAM `23.56 ms (169.8 tok/s)` | `H2D 1.13 ms` (`25.29 ms`, `158.2 tok/s`, **`1.07×`**) | `D2H+H2D 2.19 ms` (`26.03 ms`, `153.7 tok/s`, **`1.10×`**).
    - `T=512` (`128` blks, `24.0 MiB`): In-VRAM `23.69 ms (168.9 tok/s)` | `H2D 2.27 ms` (`25.73 ms`, `155.5 tok/s`, **`1.09×`**) | `D2H+H2D 4.35 ms` (`28.07 ms`, `142.5 tok/s`, **`1.19×`**).
    - `T=1024` (`256` blks, `48.0 MiB`): In-VRAM `23.49 ms (170.3 tok/s)` | `H2D 4.55 ms` (`28.24 ms`, `141.6 tok/s`, **`1.20×`**) | `D2H+H2D 8.69 ms` (`32.68 ms`, `122.4 tok/s`, **`1.39×`**).
    - `T=2048` (`512` blks, `96.0 MiB`): In-VRAM `24.91 ms (160.6 tok/s)` | `H2D 9.05 ms` (`34.20 ms`, `117.0 tok/s`, **`1.37×`**) | `D2H+H2D 17.52 ms` (`42.87 ms`, `93.3 tok/s`, **`1.72×`**).

---

## Project Walkthrough Q&As

1. **Q: Why does `SwapManager` loop `self.host_pool[hid].copy_(gpu_cache.pool[gid], non_blocking=True)` per block instead of `self.host_pool[host_ids].copy_(gpu_cache.pool[gpu_ids])`?**
   - **A:** List/fancy indexing on the LHS (`host_pool[host_ids]`) returns a *newly allocated copy* in PyTorch rather than a view, so `.copy_()` silently writes into a temporary tensor and leaves `host_pool` unchanged—while `gpu_cache.pool[gpu_ids]` allocates a temporary GPU gather buffer. Integer indexing (`pool[id]`) returns a zero-copy contiguous `192.0 KiB` slice so PyTorch dispatches `cudaMemcpyAsync` directly between the GPU block and pinned host RAM.
2. **Q: Why did `1`-block swap bandwidth measure `6.21 / 5.79 GB/s` (`32.8 µs/block`) while `64–1024` blocks plateaued at `12.24–12.38 GB/s` D2H and `11.01–11.15 GB/s` H2D (`~16.9 µs/block`)?**
   - **A:** Each `pool[id].copy_(..., non_blocking=True)` call incurs a fixed `~15 µs` `cudaMemcpyAsync` submission/PCIe transaction setup overhead. For `1` block (`192 KiB`), that fixed overhead doubles total latency (`~33 µs`). Across `16–64+` blocks queued back-to-back on `copy_stream`, per-block overhead amortizes away and PCIe saturates at `~12.3 GB/s` D2H (`78%` of `15.75 GB/s` peak) and `~11.1 GB/s` H2D (`70%`).
3. **Q: When does swapping KV blocks beat recomputation on GTX 1650 SUPER, and how can `copy_stream` overlap with decode?**
   - **A:** Swapping wins whenever **re-prefilling** those tokens takes **longer** than the `D2H + H2D` PCIe round-trip. From our measurements, a `16`-token block round-trips in `~0.034 ms` amortized (`~0.066 ms` isolated)—whereas Milestone 3 measured `~129.88 ms` to prefill `42` tokens (`~49.5 ms` per 16-token block), making swapping **hundreds of times faster** than re-prefilling `prompt + generated` tokens on `TU116`. Furthermore, because NVIDIA GPUs have hardware DMA Copy Engines independent of the SMs, an `H2D` `swap_in` (or `D2H` `swap_out`) on `copy_stream` can execute **concurrently** with a `~22.4 ms` `decode_step_paged` on `compute_stream` as long as `compute_stream` only waits on the swap's completion `cudaEvent` right before the step that actually reads the restored sequence (or reuses the evicted GPU blocks).

---

## Domain Interview Q&As

**Q: What two CUDA stream hazards occur when offloading KV blocks asynchronously on a dedicated `copy_stream`, and how do you prevent them?**
- **A:** (1) **Compute-to-Copy RAW hazard (`swap_out`):** `copy_stream` could read stale GPU blocks before `write_kv` on `compute_stream` finishes—fixed by `copy_stream.wait_stream(compute_stream)` before `D2H`. (2) **Copy-to-Compute WAR/RAW hazard (`swap_out` & `swap_in`):** `compute_stream` could overwrite a freed GPU block before `D2H` completes, or run attention before `H2D` completes—fixed by `compute_stream.wait_stream(copy_stream)` (or deferring `compute_stream.wait_event(copy_done_ev)` until the step that touches those specific blocks, allowing overlap with other active sequences). Using one FIFO `copy_stream` for both `swap_out` and `swap_in` also prevents a recycled `host_block_id` from being overwritten before a prior `swap_in` finishes reading it.

**Q: Why use LIFO eviction (newest sequence first) + FIFO restoration + `headroom_blocks` hysteresis during memory exhaustion?**
- **A:** Evicting the oldest sequence throws away the most progress and risks **livelock/thrashing** where no request ever completes and frees its blocks. Evicting newest-first (LIFO) lets the oldest request finish rapidly and release a large chunk of GPU blocks; restoring oldest-swapped-first (FIFO) respects request priority without starvation. Adding `headroom_blocks` hysteresis prevents immediately re-preempting a just-restored sequence on the very next 16-token boundary, while dropping `effective_headroom = 0` when `active` is empty prevents deadlock when a single swapped sequence needs almost the entire GPU pool.

**Q: In our `48`-block oversubscribed run, why did aggregate throughput drop from `250.16` to `175.11 tok/s` (`+1.33 s`) when PCIe swap DMA itself took only `0.85 ms` (`0.02%`)?**
- **A:** Because **preemption reduces effective batch size**, not because PCIe copying is slow here. Parking `seq 7` (`step=81`) and `seq 6` (`step=102`) forced them to resume at `step=126–128` and run **`45` extra serial decode steps** (`172` steps total vs. `~127` in the unconstrained batch) at low `B=1..2` concurrency (`~24 ms/step` each = `~1.1 s` of extra weight-read steps). Under `Skinny-M` (`~22–25 ms/step` across `B=1..16`), keeping batch size high is far more valuable than `0.85 ms` of PCIe DMA.

**Q: Why did `Greedy matches = 7/8` occur between Unconstrained and Swapping when Session 2 proved `max_logit_diff = 0.00000` for KV swapping?**
- **A:** Swapping itself is bitwise exact (`0.00000` logit diff in `test_preemption.py`), because `FP16` KV bytes are preserved identically. However, preempting `seq 7` at `step=81` changes the active batch size `M` (`B=6 -> B=5`, etc.) for remaining sequences; different `M` values change `Skinny-M` vs. `cuBLAS GEMV` (`M=1`) `FP16` accumulation order slightly, which can flip a 1-ULP logit tie on one sequence.
