# Milestone 1 — Environment Setup & GPU/PCIe Baseline

**Roadmap reference:** [plan.md](../plan.md#milestone-1--environment-setup--gpupcie-baseline-m01_gpu_probepy)
**Target deliverable:** Working CUDA Python environment + `m01_gpu_probe.py` reporting verified `sm_75` capability, VRAM headroom, Qwen2.5 KV block capacity, GPU VRAM (D2D) bandwidth, and pageable vs. pinned Host↔Device (PCIe) transfer speeds.

---

## Session Plan

- [x] **Session 1: CUDA Python Environment & `sm_75` Hardware Sanity Check**
  - **Problem & concepts:** Isolating dependencies in a Python `3.12` `.venv` (system `/usr/bin/python3` is `3.15.2`, which lacks prebuilt CUDA PyTorch wheels), verifying NVIDIA driver + PyTorch CUDA runtime visibility, Turing `sm_75` FP16 execution (vs. lack of native `BF16` tensor cores), and measuring real allocatable VRAM vs. total `4096 MiB` after CUDA context overhead.
  - **Target files:** `.gitignore`, `requirements.txt`, `.venv/`, and initial `m01_gpu_probe.py` (GPU capability, VRAM `mem_get_info()` probe, FP16 Tensor Core matmul smoke check). Also note whether a system CUDA toolkit (`nvcc` for Milestone 9) is installed or only the driver runtime.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py --section env` prints GPU name, `sm_75`, driver/runtime CUDA versions, exact free vs. total VRAM (MiB), and passes an `FP16` matmul sanity check.
  - **Carryover note (for Milestone 9):** `/usr/local/cuda-12.9` only contains `cuda-driver-devel-12-9`, `cuda-opencl-12-9`, and `cuda-toolkit-*-config-common` RPMs (`nvcc` is not installed yet). Install `cuda-nvcc` before starting Milestone 9 custom CUDA C++ kernels.

- [x] **Session 2: VRAM Headroom Budget, Qwen2.5 KV Math & GDDR6 Bandwidth Baseline**
  - **Problem & concepts:** Translating raw free VRAM into serving capacity using `Qwen/Qwen2.5-0.5B-Instruct` architectural dimensions (`GQA` with `num_kv_heads=2`, `head_dim=64`, `num_layers=24`), computing exact KV bytes/token and 16-token block capacity, and measuring device-to-device (D2D) GDDR6 memory bandwidth with `torch.cuda.Event` to establish the memory-bound decode ceiling.
  - **Target files:** Extend `m01_gpu_probe.py` with Qwen2.5 config inspection (`AutoConfig` / verified constants), KV pool capacity math (`FP16` 0.5B + `INT4` 1.5B preview), and a D2D copy bandwidth benchmark.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py --section memory` outputs the VRAM budget breakdown, KV bytes/token, max 16-token blocks & concurrent context tokens, and measured D2D VRAM bandwidth (GB/s) vs. theoretical GDDR6 peak.

- [x] **Session 3: Pageable vs. Pinned Host↔Device PCIe Bandwidth & Async Stream Probe**
  - **Problem & concepts:** Understanding OS pageable memory vs. page-locked (`pin_memory=True`) DMA buffers, why pageable copies incur an extra CPU staging copy, `non_blocking=True` async CUDA stream transfers, and measuring sustained H2D/D2H bandwidth (GB/s) across KV-block and multi-MB batch sizes to preview Milestone 5 swap latency.
  - **Target files:** Complete `m01_gpu_probe.py` with the pageable vs. pinned H2D/D2H benchmark (`--section pcie` and full default run) and derived swap-time-per-block estimates.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py` runs end-to-end cleanly, outputting the complete GPU, VRAM/KV capacity, GDDR6 D2D, and PCIe H2D/D2H baseline table for Milestone 1 notes.

---

## Session Notes & Verified Outputs

### Session 1 — CUDA Python Environment & `sm_75` Hardware Sanity Check
- **What we built:**
  - Isolated Python `3.12.16` `.venv/` (with `torch==2.15.0+cu132`, `transformers==5.24.1`, `safetensors==0.8.0`), `.gitignore`, and `requirements.txt`.
  - `m01_gpu_probe.py` (`--section env`) implementing `_find_nvcc()`, `_query_driver_version()`, architecture/precision detection (`sm_75`), real VRAM headroom probing via `torch.cuda.mem_get_info()`, and an `FP16` vs `FP32` `(1024, 1024)` matmul sanity check with explicit `torch.cuda.synchronize()`.
- **Key findings & verified measurements:**
  - **Driver vs. Runtime vs. `nvcc`:** PyTorch bundles its own CUDA `13.2` runtime inside `.venv`, so Milestones 1–8 work without `nvcc`. On this host (`driver 620.73.04`), `/usr/local/cuda-12.9` has `cuda-driver-devel` / `cuda-opencl` / config-common RPMs (`cuda-fedora41.repo`) but **no `nvcc`** — flagged for Milestone 9.
  - **Turing `sm_75` (TU116 GTX 1650 SUPER):** Native `FP16` at 2× FP32 rate via dedicated FP16 CUDA cores (TU116 has no Tensor Cores) and **no native `BF16`** (`sm_80+`).
  - **Real VRAM headroom:** Out of `4096 MiB` physical GDDR6, CUDA reports **`3727.0 MiB` (`3,908,042,752` bytes)** driver-allocatable total after firmware/display reservations.
    - With desktop + co-located dictation model active: **`1723.5 MiB`** free (`2003.5 MiB` occupied + CUDA context).
    - With dictation model turned off: **`2770.3 MiB`** free (`956.7 MiB` occupied + CUDA context).
  - **FP16 numerical sanity (`1024 × 1024`, scaled by `0.05`):** `Finite check: PASS`, `Max |FP16 - FP32| = 0.000181`, `Mean |FP16 - FP32| = 0.000023`.

### Session 2 — VRAM Headroom Budget, Qwen2.5 KV Math & GDDR6 Bandwidth Baseline
- **What we built:**
  - Extended `m01_gpu_probe.py` (`--section memory`) with `ModelSpec`, `_resolve_model_spec()` (local HF cache lookup with verified offline presets), `_print_kv_budget()`, and `_benchmark_d2d_bandwidth()` using `torch.cuda.Event(enable_timing=True)`.
- **Key findings & verified measurements (`2,952.6 MiB` free VRAM):**
  - **Qwen2.5-0.5B (`FP16` weights `~950 MiB`, `256 MiB` activation reserve):**
    - `24` layers, `14Q / 2KV` heads (`7:1` GQA), `head_dim=64` -> **`12,288 B/tok` (`12.0 KiB/tok`)**, **`192.0 KiB/block`** (`16` tokens).
    - Leaving `1,746.6 MiB` for KV -> **`9,315` blocks (`149,040` concurrent tokens)**.
  - **Qwen2.5-1.5B (`INT4` weights preview `~1,000 MiB`, `256 MiB` reserve):**
    - `28` layers, `12Q / 2KV` heads (`6:1` GQA), `head_dim=128` -> **`28,672 B/tok` (`28.0 KiB/tok`)**, **`448.0 KiB/block`** (`16` tokens; KV cache remains `FP16`).
    - Leaving `1,696.6 MiB` for KV -> **`3,877` blocks (`62,032` concurrent tokens)**.
  - **GDDR6 D2D Bandwidth (`256 MiB` buffer = `512 MiB` read+write per copy, `5` warmup + `20` timed iters):**
    - `Avg copy time = 3.284 ms` -> **`163.50 GB/s`** (**`85.2%`** of `192.0 GB/s` theoretical peak: `128-bit × 12 Gbps`).
    - Ideal `batch=1` decode bandwidth ceiling for `Qwen2.5-0.5B` (`~0.996 GB` FP16 weights/step): **`~164.1 tok/s`**.

### Session 3 — Pageable vs. Pinned Host↔Device PCIe Bandwidth & Async Stream Probe
- **What we built:**
  - Completed `m01_gpu_probe.py` (`--section pcie` and full default run) with `_query_pcie_link()`, `_benchmark_pcie_copy()` on a dedicated `torch.cuda.Stream()`, `run_pcie_section()` sweeping `192 KiB` (`1` KV block), `3 MiB` (`16` KV blocks), and `64 MiB` (`bulk batch`), and a Milestone 5 KV swap preview.
- **Key findings & verified measurements (PCIe Gen 3 ×16, `15.75 GB/s` theoretical unidirectional peak):**
  - **Sustained `64 MiB` pinned DMA peak:** **`12.82–12.88 GB/s` H2D (`81.4–81.7%`)**, **`13.05–13.12 GB/s` D2H (`83.0–83.3%`)** vs. pageable `9.84–10.25 GB/s` H2D and `9.68–9.77 GB/s` D2H.
  - **1 KV block (`192 KiB`) swap latency & jitter:**
    - **Pinned:** rock-steady **`0.018 ms` H2D (`~10.8–11.0 GB/s`)** and **`0.016–0.018 ms` D2H (`~10.6–12.3 GB/s`)** (`~0.015 ms` amortized at `64 MiB` sustained BW).
    - **Pageable:** high run-to-run jitter (`0.018–0.052 ms` H2D) and consistently degraded **D2H (`0.044–0.084 ms`, `2.33–4.50 GB/s`)** — up to **4.6× slower** than pinned on `D2H` (`swap_out`).
  - **Clean-desktop full-run headroom check (`3,198.2 MiB` free after `[1]-[4]`):** `Qwen2.5-0.5B` reaches **`10,625` KV blocks (`170,000` concurrent tokens)**; `Qwen2.5-1.5B (INT4)` reaches **`4,439` blocks (`71,024` tokens)**.

---

## Project Walkthrough Q&As

1. **Q: Why did your inference engine probe `torch.cuda.mem_get_info()` at startup instead of assuming your GTX 1650 SUPER gives you `4096 MiB`?**
   - **A:** `4096 MiB` is raw physical GDDR6, not usable process VRAM. On my machine, driver/display reservations reduce CUDA-visible total VRAM to `3727.0 MiB`, and desktop processes + PyTorch's CUDA primary context take another `~957 MiB` (or `~2004 MiB` when a co-located dictation model is running), leaving `2770.3 MiB` (or `1723.5 MiB`) actually allocatable for weights and KV cache. Sizing a KV block pool from real `mem_get_info()` headroom prevents startup OOMs.
2. **Q: How can PyTorch run CUDA `13.2` when `nvcc` isn't even installed on the machine?**
   - **A:** PyTorch wheels bundle their own CUDA runtime libraries (`libcudart`, `cuBLAS`, `cuDNN`), which only require a compatible NVIDIA kernel/user-mode driver (`620.73.04`, supporting up to CUDA `13.5`). `nvcc` is only needed when compiling custom `.cu` CUDA C++ extensions from source (deferred to Milestone 9).
3. **Q: How did you size your KV cache capacity and establish a decode throughput ceiling before writing the model?**
   - **A:** Using `Qwen2.5-0.5B-Instruct` dimensions (`24` layers, `2` KV heads, `head_dim=64`, `FP16`), each token takes `12 KiB` (`192 KiB` per 16-token block), giving `9,315` blocks (`149k` tokens) out of `2,952.6 MiB` free VRAM after weights and a `256 MiB` activation reserve. Measuring sustained GDDR6 D2D bandwidth gave `163.50 GB/s` (`85.2%` of `192 GB/s`), setting an upper decode bound of `~164.1 tok/s` at `batch=1`.
4. **Q: Why did you benchmark both `192 KiB` and `64 MiB` pinned vs. pageable transfers, and what did that tell you for your KV swap manager?**
   - **A:** On PCIe Gen 3 ×16 (`15.75 GB/s` peak), pinned memory reached `12.82–12.88 GB/s` H2D and `13.05–13.12 GB/s` D2H (`~82–83%` efficiency), with `192 KiB` (`1` KV block) transferring in a steady `0.016–0.018 ms` (`~0.015 ms` amortized). Pageable D2H (`swap_out`) dropped to `2.33–4.50 GB/s` at `192 KiB` and `7.05–8.14 GB/s` at `3 MiB`, and cannot run truly asynchronously—proving that a `pin_memory=True` host pool on a dedicated CUDA `copy_stream` is essential to avoid stalling decode steps during preemption.

---

## Domain Interview Q&As

**Q: What is the difference between `FP16` and `BF16`, and why does your inference engine use `FP16` (`torch.float16`) instead of `BF16` on a GTX 1650 SUPER (`sm_75`)?**
- **Bit layout & trade-off:** Both use 16 bits (2 bytes, half the VRAM and memory bandwidth of 32-bit `FP32`), split into `1` sign bit + exponent bits (value *range*) + mantissa bits (decimal *precision*):
  - **`FP16` (`1 / 5 / 10`):** Higher precision (10 mantissa bits), smaller max range (max `65,504`, which can overflow during training gradients but is generally safe for inference).
  - **`BF16` (`1 / 8 / 7`):** Same dynamic range as `FP32` (8 exponent bits) with lower decimal precision, making it popular for modern LLM training and serving on newer GPUs.
- **Hardware generation (`sm_XX` / Compute Capability):** `sm_XX` identifies a GPU's Streaming Multiprocessor ISA generation (`sm_75` = Turing, `sm_80` = Ampere, `sm_89` = Ada, `sm_90` = Hopper). Native `BF16` circuits were introduced in **Ampere (`sm_80`)**.
- **Turing `TU116` vs. `TU10x` (CUDA Cores vs. Tensor Cores):** A GTX 1650 SUPER uses the Turing `TU116` (`sm_75`) chip, which has dedicated `FP16` CUDA cores running at **2× `FP32` throughput**, but omits the matrix-multiply **Tensor Cores** found on RTX 20-series (`TU10x`) cards and lacks native `BF16` hardware. Running `bfloat16` on `sm_75` forces slow software emulation (`BF16 -> FP32 -> BF16`) or unsupported-kernel errors, so `torch.float16` is the right native precision on this hardware.

**Q: What is the difference between the NVIDIA driver, the CUDA runtime, and `nvcc`?**
- **A:** The NVIDIA driver provides the kernel module and user-mode GPU interface (`libcuda.so`) and sets the ceiling for supported CUDA versions. The CUDA runtime (`libcudart`) and math libraries (`cuBLAS`, `cuDNN`) provide the high-level API/kernels that applications like PyTorch call (often bundled inside Python wheels). `nvcc` is the ahead-of-time compiler driver used to compile `.cu` device code into PTX/CUBIN binaries.

**Q: Why can't you accurately benchmark or validate an asynchronous GPU operation without `torch.cuda.synchronize()`?**
- **A:** PyTorch GPU operations enqueue work asynchronously into a CUDA stream and return immediately on the CPU. Without `torch.cuda.synchronize()` (or an implicit sync such as `.item()` / `.cpu()`), host code measures only Python/CUDA kernel launch overhead rather than actual GPU execution time.

**Q: Why did you scale random `FP16` matmul inputs by `0.05` in your sanity check?**
- **A:** `FP16` (`1/5/10`) has a max finite value of `65,504` and only ~3 decimal digits of precision. Scaling normal inputs by `0.05` keeps `1024`-element dot-product accumulations well below overflow so we isolate and measure mantissa rounding error (`max 0.000181`, `mean 0.000023` vs `FP32`) rather than `Inf`/`NaN` overflow.

**Q: How does Grouped-Query Attention (`GQA`) reduce KV cache memory and decode bandwidth compared to `MHA` and `MQA`, and what is its exact impact on Qwen2.5?**
- **MHA vs. MQA vs. GQA:**
  - **Multi-Head Attention (`MHA`):** Every query head has its own Key and Value head ($H_{kv} = H_q$), which maximizes quality but makes the KV cache grow linearly with $H_q$.
  - **Multi-Query Attention (`MQA`):** All query heads share a single KV head ($H_{kv} = 1$), minimizing KV memory and bandwidth at some quality cost.
  - **Grouped-Query Attention (`GQA`):** Splits the $H_q$ query heads into $H_{kv}$ groups ($1 < H_{kv} < H_q$) that share KV heads, keeping near-MHA quality while shrinking the KV cache by $H_q / H_{kv}$.
- **Exact KV & serving impact:** Because $\text{KV bytes/token} = 2 \times \text{num\_layers} \times H_{kv} \times d_{\text{head}} \times \text{sizeof}(\text{dtype})$, `Qwen2.5-0.5B-Instruct` (`24` layers, `14` Q heads, `2` KV heads, `head_dim=64`, `FP16`) achieves a **7× KV reduction** — **`12 KiB/token`** (`192 KiB` per 16-token block) instead of `84 KiB/token` under MHA. Given `1,746.4 MiB` of KV headroom (`2,952.4 MiB` free VRAM minus weights and `256 MiB` reserve), GQA increases capacity from `~21.3k` tokens to **`149,024` concurrent tokens (`9,314` blocks)** and cuts KV memory traffic 7× per memory-bound decode step.

**Q: Why is LLM decode memory-bandwidth-bound while prefill is compute-bound, and how does `D2D` bandwidth relate to `tokens/sec`?**
- **A:** In **prefill**, $N$ prompt tokens reuse each loaded weight matrix together (high arithmetic intensity: ~$2N$ FLOPs per weight byte loaded), saturating GPU compute. In **decode** (`batch=1`), generating 1 token streams the entire model weight set and KV cache from GDDR6 once per token (~1–2 FLOPs/byte), so latency is bounded by $\text{Bytes Read} / \text{Effective VRAM BW}$. With `163.50 GB/s` measured GDDR6 bandwidth and `~0.996 GB` FP16 weights for `Qwen2.5-0.5B`, the physical `batch=1` ceiling is `~164.1 tok/s`.

**Q: When benchmarking GPU-to-GPU memory bandwidth (`dst.copy_(src)`), why do we use `torch.cuda.Event`, a `256 MiB` buffer, warmup runs, and a `2×` byte multiplier?**
- **A:** `torch.cuda.Event` timestamps directly inside the CUDA stream rather than measuring CPU launch overhead; a `256 MiB` buffer far exceeds the GPU's `1 MiB` L2 cache so every byte traverses external GDDR6; warmup runs wake the memory clock out of `P8` idle (`405 MHz`) up to boost (`6001 MHz`); and `dst.copy_(src)` both reads `N` bytes and writes `N` bytes, so total GDDR6 traffic is `2 × N`.

**Q: How do PCIe generation, lanes (`×16`), `GT/s`, and line encoding (`8b/10b` vs. `128b/130b`) determine theoretical Host↔Device bandwidth (`15.75 GB/s` on PCIe 3.0 ×16)?**
- **Link parameters:**
  - **Generation (`Gen 1`–`Gen 5`):** Sets the raw per-lane signaling rate in **GT/s** (Gigatransfers/sec on the wire, e.g., `Gen 1 = 2.5`, `Gen 2 = 5.0`, **`Gen 3 = 8.0`**, `Gen 4 = 16.0`, `Gen 5 = 32.0 GT/s`). At idle the GPU down-clocks to `Gen 1` (`pcie.link.gen.current = 1`) to save power and ramps to `Gen 3` under active transfers.
  - **Lanes (`width = 16`, written `×16`):** Number of parallel physical TX/RX wire pairs between CPU and GPU; **unidirectional** bandwidth measures one direction at a time (`H2D` or `D2H`).
  - **Line encoding (`8b/10b` vs. `128b/130b`):** Serial links embed framing/clock-recovery bits into the wire stream. `Gen 1/2` use `8b/10b` (`80%` payload, `20%` overhead), whereas `Gen 3+` use `128b/130b` (`98.46%` payload, `1.54%` overhead).
- **Calculation for PCIe Gen 3 ×16:**
  - Usable rate per lane: `8.0 GT/s × (128 / 130) / 8 = 0.9846 GB/s`.
  - Total unidirectional peak across `16` lanes: `16 × 0.9846 GB/s = 15.75 GB/s` (in practice, TLP packet/chipset overhead limits pinned DMA transfers to `~75–85%` of this ceiling, ~10× slower than `163.50 GB/s` GDDR6).

**Q: Why is pinned (`pin_memory=True`) host memory faster and required for `non_blocking=True` async PCIe transfers, and why did `pageable` `D2H` degrade more than `H2D` in our probe?**
- **A:** Standard OS allocations are **pageable**, so the OS may relocate virtual pages at any time; the GPU DMA engine cannot safely access them directly. Every `pageable` transfer forces the CUDA driver to allocate an internal pinned staging buffer and run a synchronous CPU `memcpy`, silently ignoring `non_blocking=True` and blocking the host thread. With `pin_memory=True`, physical RAM frames are page-locked so the GPU DMA engine reads/writes directly over PCIe on a dedicated `torch.cuda.Stream()` while the CPU/compute stream proceeds concurrently. In our benchmarks, `pageable` `D2H` (`swap_out`) suffered most (`2.33–4.50 GB/s` at `192 KiB`, `7.05–8.14 GB/s` at `3 MiB` vs. `10.6–13.4 GB/s` pinned) because the CPU must wait for each DMA chunk to land in the staging buffer before copying across host cachelines into the user tensor.

**Q: Why must we touch (`fill_(1)`) newly allocated CPU buffers before benchmarking PCIe copies, and why do we `del` pinned buffers promptly?**
- **A:** On Linux, `torch.empty(...)` reserves virtual address space lazily (demand paging) and maps physical `4 KiB` frames only on first touch; pre-faulting via `fill_(1)` keeps OS page-fault latency out of PCIe timings. Pinned buffers lock physical RAM (`mlock`-style) so the OS cannot swap them out—allocating them in a bounded pool and freeing unused buffers prevents starving system RAM.
