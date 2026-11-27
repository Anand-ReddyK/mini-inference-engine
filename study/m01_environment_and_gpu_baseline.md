# Milestone 1 — Environment Setup & GPU/PCIe Baseline

**Roadmap reference:** [plan.md](../plan.md#milestone-1--environment-setup--gpupcie-baseline-m01_gpu_probepy)
**Target deliverable:** Working CUDA Python environment + `m01_gpu_probe.py` reporting verified `sm_75` capability, VRAM headroom, Qwen2.5 KV block capacity, GPU VRAM (D2D) bandwidth, and pageable vs. pinned Host↔Device (PCIe) transfer speeds.

---

## Session Plan

- [ ] **Session 1: CUDA Python Environment & `sm_75` Hardware Sanity Check**
  - **Problem & concepts:** Isolating dependencies in a Python `3.12` `.venv` (system `/usr/bin/python3` is `3.15.2`, which lacks prebuilt CUDA PyTorch wheels), verifying NVIDIA driver + PyTorch CUDA runtime visibility, Turing `sm_75` FP16 execution (vs. lack of native `BF16` tensor cores), and measuring real allocatable VRAM vs. total `4096 MiB` after CUDA context overhead.
  - **Target files:** `.gitignore`, `requirements.txt`, `.venv/`, and initial `m01_gpu_probe.py` (GPU capability, VRAM `mem_get_info()` probe, FP16 Tensor Core matmul smoke check). Also note whether a system CUDA toolkit (`nvcc` for Milestone 9) is installed or only the driver runtime.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py --section env` prints GPU name, `sm_75`, driver/runtime CUDA versions, exact free vs. total VRAM (MiB), and passes an `FP16` matmul sanity check.

- [ ] **Session 2: VRAM Headroom Budget, Qwen2.5 KV Math & GDDR6 Bandwidth Baseline**
  - **Problem & concepts:** Translating raw free VRAM into serving capacity using `Qwen/Qwen2.5-0.5B-Instruct` architectural dimensions (`GQA` with `num_kv_heads=2`, `head_dim=64`, `num_layers=24`), computing exact KV bytes/token and 16-token block capacity, and measuring device-to-device (D2D) GDDR6 memory bandwidth with `torch.cuda.Event` to establish the memory-bound decode ceiling.
  - **Target files:** Extend `m01_gpu_probe.py` with Qwen2.5 config inspection (`AutoConfig` / verified constants), KV pool capacity math (`FP16` 0.5B + `INT4` 1.5B preview), and a D2D copy bandwidth benchmark.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py --section memory` outputs the VRAM budget breakdown, KV bytes/token, max 16-token blocks & concurrent context tokens, and measured D2D VRAM bandwidth (GB/s) vs. theoretical GDDR6 peak.

- [ ] **Session 3: Pageable vs. Pinned Host↔Device PCIe Bandwidth & Async Stream Probe**
  - **Problem & concepts:** Understanding OS pageable memory vs. page-locked (`pin_memory=True`) DMA buffers, why pageable copies incur an extra CPU staging copy, `non_blocking=True` async CUDA stream transfers, and measuring sustained H2D/D2H bandwidth (GB/s) across KV-block and multi-MB batch sizes to preview Milestone 5 swap latency.
  - **Target files:** Complete `m01_gpu_probe.py` with the pageable vs. pinned H2D/D2H benchmark (`--section pcie` and full default run) and derived swap-time-per-block estimates.
  - **Runnable check:** `.venv/bin/python m01_gpu_probe.py` runs end-to-end cleanly, outputting the complete GPU, VRAM/KV capacity, GDDR6 D2D, and PCIe H2D/D2H baseline table for Milestone 1 notes.

---

## Session Notes & Verified Outputs

*(Updated at the end of each completed session.)*

---

## Project Walkthrough Q&As

*(Updated as sessions complete.)*

---

## Domain Interview Q&As

*(Updated as sessions complete.)*
