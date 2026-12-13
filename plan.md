# Mini LLM Inference Engine — Build Roadmap (`plan.md`)

A progressive, from-scratch AI inference engine built to master low-level LLM serving internals on real hardware. Each milestone produces a runnable artifact, preserves prior baselines in separate layered files wherever practical, and connects real measurements back to your GPU, VRAM, and PCIe hardware limits.

---

## Verified Hardware & Environment Baseline
- **GPU:** NVIDIA GeForce GTX 1650 SUPER (`4096 MiB` VRAM, Turing `sm_75`, native `FP16`, no native `BF16` tensor cores)
- **Host RAM:** `15 GiB` system RAM
- **Toolchain:** CUDA `12.9` (`/usr/local/cuda-12.9`), `g++`
- **Target Model Progression:**
  1. **Milestones 2–8:** `Qwen/Qwen2.5-0.5B-Instruct` in `FP16` (~1.0 GB weights, leaving ~2.4 GB for KV cache experiments, paging, swapping, and CUDA Graph capture)
  2. **Milestones 9–12:** Upgrade via DIY 4-bit quantization to `Qwen/Qwen2.5-1.5B-Instruct` (~1.0 GB in INT4) and/or `Qwen/Qwen2.5-3B-Instruct` (~2.0 GB in INT4)

---

## Design Principles
1. **Inference-only focus:** Zero training, fine-tuning, or dataset code. Every line serves inference mechanics.
2. **Modular, layered & non-destructive:** Organize code into clean, descriptive files and subfolders by responsibility rather than cramming a milestone into a single file or using milestone-numbered filenames or code identifiers (`m2_`, `m3_`, `M3`). Evolve components incrementally while preserving earlier execution modes/baselines so you can always run and compare them side by side.
3. **Measure everything against hardware limits:** Ground KV bytes/token, block pool sizing, tokens/sec, and swap bandwidth in real VRAM and PCIe hardware limits.
4. **Session planning & study notes:** Keep milestone-specific session plans, verified outputs, and milestone Q&As in `study/mNN_<topic>.md`, and route general LLM/PyTorch/systems fundamentals into separate evergreen Q&A docs in `study/` (splitting into topic-specific files if any doc grows too large).

---

## Milestones

### Milestone 1 — Environment Setup & GPU/PCIe Baseline
- **Goal:** Establish a working PyTorch + CUDA environment and measure your GPU's real VRAM headroom and Host↔Device transfer speeds.
- **What we build:**
  - Verify/create a Python virtual environment with CUDA-enabled PyTorch, `safetensors`, and `transformers` (tokenizer only).
  - Build a hardware baseline probe to verify CUDA execution on `sm_75`, calculate KV bytes per token & max block capacity from Qwen2.5 dimensions, and benchmark pinned vs. unpinned Host↔Device copy bandwidth (GB/s).
- **Runnable outcome:** Verified CUDA environment + real measured VRAM headroom and PCIe H2D/D2H bandwidth on your machine.

### Milestone 2 — Minimal Inference-Only Qwen2.5 Worker
- **Goal:** Send text in, compute tokens with a minimal inference-only Qwen2.5 runner (no training code), and stream text out.
- **What we build:**
  - Modular HF `safetensors` weight loader, core Qwen2.5 Transformer blocks (RMSNorm, RoPE, Grouped-Query Attention, SwiGLU), and an autoregressive streaming runner with no KV cache.
- **What you learn:** Transformer inference tensor shapes, GQA (`num_attention_heads` vs `num_kv_heads`), why recomputing the full prefix at every token is $O(N^2)$ compute, and baseline VRAM consumption.
- **Runnable outcome:** Prompt → generated answer from `Qwen2.5-0.5B-Instruct`, plus token-by-token latency showing decode slowing down as context grows.

### Milestone 3 — Contiguous KV Cache: Prefill vs. Decode
- **Goal:** Eliminate redundant prefix recomputation by storing past $K$ and $V$ tensors.
- **What we build:**
  - Separate `prefill()` (parallel matrix-multiplies over the prompt) and `decode_step()` (1 token per sequence).
  - Pre-allocated contiguous KV buffer `[num_layers, 2, batch, num_kv_heads, max_seq_len, head_dim]`.
- **What you learn:** Arithmetic intensity (why **prefill is compute-bound** and **decode is memory-bandwidth-bound**), TTFT vs. TPOT, and exact KV memory cost per token (`2 * num_layers * num_kv_heads * head_dim * dtype_bytes`).
- **Runnable outcome:** Identical output to Milestone 2 with flat per-token decode latency and exact VRAM KV accounting.

### Milestone 4 — Paged KV Cache: 16-Token Blocks & Block Manager
- **Goal:** Stop reserving `max_seq_len` per sequence; allocate KV memory dynamically in fixed 16-token blocks.
- **What we build:**
  - Global GPU KV pool `[num_blocks, 2, num_layers, num_kv_heads, 16, head_dim]` sized to fit remaining VRAM headroom.
  - Block allocator (free-block stack) and block table (logical block index → physical GPU block ID).
  - PyTorch paged-gather attention reading non-contiguous blocks via the block table.
- **What you learn:** Virtual-to-physical paging (like OS virtual memory for LLM KV caches), internal vs. external fragmentation, and why `GQA` + `block_size=16` determines pool capacity.
- **Runnable outcome:** Multiple sequences sharing a single physical block pool with fragmentation reduced to `< 1 block` per sequence.

### Milestone 4.5 — Skinny-M FP16 CUDA Kernel for Small-Batch Decode
- **Goal:** Eliminate the `cuBLAS` `64`-row `FP16 SIMT` fallback cliff on `TU116` (`0` Tensor Cores) so small-batch decode (`B = 2..16`) stays bandwidth-bound instead of jumping from `~25 ms` to `~140 ms/step`.
- **What we build:**
  - Custom `nvcc` CUDA C++ skinny-M `FP16` matmul kernel (`2 <= M <= 16`) using vectorized `half2` weight loads, `M` register accumulators per thread, and warp-shuffle reductions, compiled for `sm_75` via `torch.utils.cpp_extension`.
  - Clean dispatch hook in `Linear` projections (`q/k/v/o_proj`, `gate/up/down_proj`, `lm_head`) routing `2 <= M <= 16` to the skinny-M kernel while keeping `cuBLAS` for `M = 1` (`GEMV`) and `M >= 17` / prefill.
  - **Verified CUDA build setup (already installed — do not reinstall):** `/usr/local/cuda/bin/nvcc` (`12.9.86`) + isolated `GCC 14.4.0` host compiler at `/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++` (needed because Fedora 45's system `GCC 16` headers fail in `nvcc 12.9`). Pass `TORCH_CUDA_ARCH_LIST="7.5"`, `CXX=/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++`, `PATH=/usr/local/cuda/bin:$PATH`, and `extra_cuda_cflags=['-O3', '-arch=sm_75', '-ccbin', '/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++']` to `torch.utils.cpp_extension`.
- **What you learn:** Why `cuBLAS` small-`M` heuristics hurt non-Tensor-Core decode, how inference engines (`llama.cpp` `mmvq`, `Marlin`, `ExLlama`) write skinny-M kernels that read each weight once across `M` batch rows, and how to validate custom CUDA kernel numerical parity.
- **Runnable outcome:** Parity check passing against `F.linear` and `--profile-batch` showing smooth `B = 2..16` step latency instead of the `~140 ms` `cuBLAS` cliff.

### Milestone 5 — VRAM Exhaustion, Preemption & CPU/RAM Offloading
- **Goal:** Handle more concurrent sequences than VRAM can hold by evicting KV blocks to pinned host RAM and restoring them on demand.
- **What we build:**
  - Pinned host-RAM block pool (`torch.empty(..., pin_memory=True)`).
  - Swap manager using dedicated CUDA copy streams (`non_blocking=True`) to move block IDs between GPU and RAM (`swap_out` / `swap_in`).
  - Preemption policy when GPU free blocks hit zero (evict newest/lowest-priority running sequence or recompute vs. swap trade-off).
- **What you learn:** When VRAM runs out, how engines avoid OOM crashes, pinned vs. pageable DMA transfers, and swap bandwidth (measured GB/s vs. theoretical PCIe link speed).
- **Runnable outcome:** Deliberately tight KV pool (e.g., artificially capped to 64–128 blocks) serving concurrent requests cleanly via RAM swap-out/swap-in, reporting real swap GB/s.

### Milestone 6 — Continuous Batching Scheduler
- **Goal:** Replace static batching with iteration-level scheduling: drop finished (`EOS`) sequences after every single decode step and admit waiting/swapped sequences immediately.
- **What we build:**
  - Sequence state machine (`WAITING`, `RUNNING`, `SWAPPED`, `FINISHED`).
  - Iteration-level scheduler managing token budgets, dynamic batch compaction, EOS eviction (instant block reclamation), and mixed/batched prefill+decode execution.
- **What you learn:** Why static batching wastes GPU cycles waiting on the slowest sequence, how iteration-level scheduling boosts throughput, and prefill-vs-decode interference.
- **Runnable outcome:** Benchmark comparing Milestone 3/4 static batching vs. Milestone 6 continuous batching on mixed-length prompts (showing higher tok/s and lower tail latency).

### Milestone 7 — Prefix Caching: Hash-Based KV Block Reuse
- **Goal:** Reuse already-computed KV blocks across requests that share a common prefix (system prompts, few-shot examples, multi-turn history).
- **What we build:**
  - Content-addressed block hashing `hash(parent_block_hash, block_token_ids)` + reference counting in the block allocator.
  - Eviction of zero-ref cached blocks (LRU) only when free blocks are needed.
- **What you learn:** Radix/hash prefix caching (how SGLang/vLLM Automatic Prefix Caching cut TTFT), copy-on-write safety for partial trailing blocks.
- **Runnable outcome:** Repeated system-prompt requests skipping prefill on cached prefix blocks with measurable TTFT drop.

### Milestone 8 — CUDA Graphs & Static-Shape Decode Replay
- **Goal:** Eliminate CPU Python/PyTorch kernel-launch overhead during decode by capturing fixed-shape GPU execution graphs and replaying them across steps.
- **What we build:**
  - Pre-allocated static decode buffers (token IDs, positions, `block_table`, `context_lens`, output logits) updated in-place before replay.
  - Batch-size bucketing & padding (`B ∈ {1, 2, 4, 8, ...}`) so the continuous batching scheduler replays the closest captured `torch.cuda.CUDAGraph` without dynamic allocations or host-device syncs inside the forward pass.
- **What you learn:** Why CPU dispatch latency bottlenecks small-model `TPOT`, how CUDA Graphs cache kernel launch topologies and GPU buffer addresses, why variable-length decode requires padding/bucketing, and the eager-vs-CUDA-Graph latency gap.
- **Runnable outcome:** Eager PyTorch vs. CUDA-Graph-captured decode benchmark showing reduced `TPOT` and CPU utilization across bucketed batch sizes.

### Milestone 9 — DIY 4-Bit Weight Quantization
- **Goal:** Build group-wise INT4 weight quantization from scratch so `Qwen2.5-1.5B` / `3B` fits comfortably in 4 GB VRAM.
- **What we build:**
  - Offline quantizer packing two 4-bit unsigned weights per `uint8` byte + per-group (`group_size=64` or `128`) `fp16` scales and zero-points.
  - Custom `INT4Linear` drop-in replacement for `nn.Linear`.
- **What you learn:** Weight-only quantization math, quantization error vs. model size trade-off, why unpacking into a full `fp16` matrix in PyTorch still wastes VRAM bandwidth (motivating Milestone 10's fused CUDA kernel).
- **Runnable outcome:** `Qwen2.5-1.5B-Instruct` (or `3B`) running inside 4 GB VRAM with Milestone 6–8 engine features intact.

### Milestone 10 — Custom CUDA C++ Kernels via `nvcc`
- **Goal:** Eliminate PyTorch gather/dequantization memory bottlenecks with 2 focused CUDA C++ kernels compiled for `sm_75`.
- **What we build:**
  - Kernel 1: **PagedAttention decode kernel** — reads non-contiguous KV blocks directly using the block table in thread-block SRAM/registers (no full contiguous gather tensor).
  - Kernel 2: **Fused INT4 GEMV decode kernel** — unpacks `uint8` weights on the fly in registers and accumulates dot products without materializing an `fp16` weight matrix.
  - **CUDA toolchain (already configured in M4.5):** Use `/usr/local/cuda/bin/nvcc` (`12.9.86`) with `-ccbin /home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++` and `CXX=/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++` (`-arch=sm_75`).
- **What you learn:** CUDA thread/warp/block mapping, coalesced global memory reads, shared memory reductions, and profiling kernel speedup vs. PyTorch eager ops.
- **Runnable outcome:** Side-by-side latency & TPOT benchmark (PyTorch baseline vs. custom CUDA `sm_75` kernels).

### Milestone 11 — Async OpenAI-Compatible Serving
- **Goal:** Expose the engine over HTTP with token-by-token streaming and live telemetry.
- **What we build:**
  - Async background engine loop driving step-level scheduling.
  - FastAPI server with `POST /v1/chat/completions` (SSE `text/event-stream` streaming) and `GET /metrics` (KV pool usage, active/waiting/swapped sequences, cache hit rate, swap GB/s).
- **What you learn:** Decoupling request arrival (`asyncio`) from GPU batch steps, streaming token latency, backpressure.
- **Runnable outcome:** Concurrent `curl` / Python async clients streaming responses simultaneously from your local engine.

### Milestone 12 — Benchmark Suite & Resume Packaging
- **Goal:** Produce reproducible, verifiable numbers and clean documentation for your portfolio/resume.
- **What we build:**
  - Automated benchmark suite reporting TTFT (p50/p95), TPOT, throughput (`tok/s`, `req/s`) across concurrency levels, KV fragmentation %, prefix cache speedup, PCIe swap GB/s, and CUDA vs. PyTorch kernel speedups.
  - Clean `README.md` with architecture diagram and verified results from your GTX 1650 SUPER.

---

## Further Optimizations (Beyond Milestone 12)

Optional stretch extensions once the core 12-milestone engine is complete, targeting even higher single-batch `tok/s`, long-context throughput, and tail latency:

- **Operator & Weight Fusion (`qkv_proj`, `gate_up_proj`, fused elementwise kernels):**
  - Pack `Q+K+V` projections into one fused linear (`qkv_proj`) and `gate+up` into one linear (`gate_up_proj`), and fuse `RMSNorm`, `RoPE`, and `SwiGLU` kernels to cut intermediate GDDR6 writes, redundant input-activation reads, and kernel-launch overhead.
- **Speculative Decoding (Draft Model / N-gram / EAGLE Head):**
  - Use a small draft model (or lightweight n-gram / EAGLE predictor) to propose $K$ candidate tokens and verify all $K$ in a single target-model forward pass—turning one memory-bandwidth-bound `B = 1` weight read into multiple accepted tokens per step.
- **FlashDecoding (Split-K) & Length-Aware Scheduling:**
  - Split long-context KV scans across multiple parallel thread blocks with `log-sum-exp` merging to prevent SM underutilization, and group/isolate extreme long-context requests to protect short-request `TPOT`.
