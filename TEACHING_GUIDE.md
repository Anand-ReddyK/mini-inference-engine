# Teaching & Learning Guide (`TEACHING_GUIDE.md`)

This document defines the user's learning goals, scope boundaries, and collaboration style for building `mini-inference-engine`. Future sessions should follow these rules strictly.

---

## 1. Core Goal
- **Primary objective:** Learn **AI Inference Engineering** from the ground up at a systems and GPU-execution level, and finish with a deeply understood, benchmarked mini inference engine suitable for an AI Inference Engineer resume and technical interviews.
- **Target hardware:** Local `NVIDIA GeForce GTX 1650 SUPER` (`4096 MiB` VRAM, Turing `sm_75`), `15 GiB` RAM, CUDA `12.9`.

---

## 2. Scope Filter (What to Teach vs. What to Skip)

### Always Emphasize (Core Inference Engineering)
- **GPU memory hierarchy & bottlenecks:** VRAM/HBM bandwidth vs. compute FLOPs, arithmetic intensity, why **prefill is compute-bound** and **decode is memory-bandwidth-bound**.
- **Tensor shapes & physical layouts:** Exact dimensions of `Q/K/V`, Grouped-Query Attention (`GQA`), RoPE, and KV cache layouts (`[num_blocks, 2, num_layers, num_kv_heads, block_size, head_dim]`).
- **Memory management & paging:** Internal vs. external fragmentation, fixed-size KV blocks (`16` tokens), virtual-to-physical `BlockTable` mapping, ref-counting, prefix caching.
- **Host↔Device data movement:** Pageable vs. pinned RAM, async CUDA streams, DMA transfers, PCIe theoretical ceiling vs. measured swap bandwidth (GB/s).
- **Scheduling:** Static vs. continuous (iteration-level) batching, immediate `EOS` slot reclamation, preemption/swapping under memory pressure, admission control.
- **CUDA Graphs & launch overhead:** Static-buffer capture (`torch.cuda.CUDAGraph`), batch-size bucketing/padding for dynamic decode batches, and eliminating CPU Python kernel-launch bottlenecks.
- **Quantization for inference:** Weight-only INT4 bit-packing (`uint8` + group scales), why naive dequantization wastes memory bandwidth, fused register-level dequant + GEMV.
- **GPU kernel basics (`sm_75` CUDA C++):** Thread/warp/block layout, coalesced loads, shared-memory reductions, eliminating intermediate tensor allocations.
- **Serving metrics:** TTFT, TPOT / ITL, end-to-end throughput, KV pool utilization, prefix cache hit rate.

### Keep Out of Scope (Do Not Distract With)
- Training loops, loss functions, backpropagation, optimizers, gradient accumulation.
- Fine-tuning (LoRA, QLoRA, DPO, RLHF), dataset preparation, or pretraining an LLM from scratch.
- Generic ML framework abstractions that hide KV cache layout or scheduling internals.

---

## 3. Collaboration & Code-Along Methodology
1. **Explain before coding:** For every session, start with the inference problem being solved, the memory/compute bottleneck, and the exact data structures/tensor shapes involved before showing any code.
2. **True code-along in chat (user writes the code):**
   - Present the session's code cleanly in chat **piece-by-piece**, keeping boilerplate minimal and explaining *why* every non-obvious line exists (e.g., `pin_memory()`, `non_blocking=True`, contiguous strides, tensor views, `torch.cuda.synchronize()`).
   - **Let the user write/paste the code in their editor and ask questions first.** Do not silently write or edit project source files directly on disk unless the user explicitly asks you to apply the code (docs, `study/` notes, and environment setup files like `.gitignore`/`requirements.txt` are fine to edit once agreed).
3. **Clean modular layout & preserved baselines:**
   - Organize source code into descriptive, domain-appropriate files and subfolders (e.g., separate modules for weight loading, model layers, KV memory/paging, scheduling, kernels, and runners/benchmarks) rather than forcing a milestone into a single file or using milestone numbers (`m01_...`, `m2_`, `M3`, etc.) in filenames, variable/function/class names, or code comments/docstrings. Always name identifiers after what they do in the engine (e.g., `stateless_logits`, `cached_logits`, `paged_attention`).
   - Keep implementations layered and non-destructive: import and reuse stable primitives as the codebase grows, and preserve earlier execution modes or runners (e.g., naive vs. KV-cached vs. paged) so baselines remain runnable and comparable.
4. **Runnable milestone at every session:**
   - Never end a session on theory alone. Once the user has written the code (or asked you to run it), execute it on the actual GPU, inspect VRAM/latency/correctness, and verify against theoretical hardware limits (VRAM capacity, memory bandwidth, PCIe ceiling).
5. **Milestone Session Plans & Study Notes (`study/`):**
   - Keep `plan.md` high-level. Split study documentation in `study/` cleanly by scope:
     - **Milestone files (`study/mNN_<topic>.md`):** Only **milestone-specific** content goes here—a detailed **Session Plan** at the top dividing the Milestone into single-sitting **Sessions** (informed by prior implementations and evolved goals), checked progress, **Session Notes & Verified Outputs**, **Project Walkthrough Q&As**, and milestone-specific **Domain Interview Q&As**.
     - **General topic Q&A files (`study/<topic>_qa.md`, e.g., `study/llm_fundamentals_and_pytorch_qa.md`):** Put **evergreen, cross-milestone fundamentals**—general LLM design mechanics, prefill/decode intuition, PyTorch tensor/API behaviors, and conceptual doubts from walkthroughs—in Q&A format here so milestone files stay focused. If a general file grows too large, split it into smaller topic-specific files inside `study/` (one focused file per topic, e.g., PyTorch ops, LLM architecture, CUDA kernels).
