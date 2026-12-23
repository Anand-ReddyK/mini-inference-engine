# mini-inference-engine

A from-scratch, inference-only LLM serving engine written in PyTorch and custom `sm_75` CUDA C++, built and benchmarked on a 4 GB **NVIDIA GeForce GTX 1650 SUPER** (`TU116`, `sm_75`, `0` Tensor Cores).

Built without `AutoModelForCausalLM` or training abstractions to keep direct control over weight loading, KV cache memory layout, paging, PCIe DMA offloading, and custom GPU kernels.

---

## Implemented Architecture

```mermaid
flowchart LR
    In["Prompt / Decode Tokens"] --> Model["QwenModel (FP16, 24 layers, 7:1 GQA)"]
    Model -->|"M = 1"| GEMV["cuBLAS FP16 GEMV"]
    Model -->|"2 <= M <= 16"| Skinny["Custom sm_75 Skinny-M CUDA Kernel"]
    Model -->|"M >= 17 (Prefill)"| GEMM["cuBLAS GEMM"]
    Model <-->|"16-tok blocks (192 KiB)"| Paged["PagedKVCache (VRAM Pool)"]
    Paged <-->|"Async DMA (copy_stream)"| Swap["SwapManager (Pinned Host Pool)"]
    Preempt["PreemptionManager (LIFO Evict / FIFO Restore)"] -.-> Paged
    Preempt -.-> Swap
```

### Core Components

- **Model & Streaming Weight Loader (`models/`):**
  - [qwen_weights.py](models/qwen_weights.py): Streams HF `safetensors` directly to `FP16` CUDA tensors with tied `embed_tokens` / `lm_head` pointers (`494.03M` unique parameters, `950.2 MiB` VRAM).
  - [layers.py](models/layers.py) & [qwen2.py](models/qwen2.py): `RMSNorm` (`FP32` variance), lazy `FP32` RoPE (`rope_theta=1e6`), `SwiGLU` MLP, and `7:1` Grouped-Query Attention across stateless, contiguous-KV, and paged-KV execution paths.
- **KV Cache, Paging & Preemption (`engine/`):**
  - [kv_cache.py](engine/kv_cache.py): Pre-allocated contiguous KV cache splitting compute-bound `prefill()` and bandwidth-bound `decode_step()`.
  - [paged_kv_cache.py](engine/paged_kv_cache.py) & [block_manager.py](engine/block_manager.py): Global 6D GPU KV pool `[num_blocks, 2, num_layers, num_kv_heads, 16, head_dim]` (`12.0 KiB/tok`, `192.0 KiB/block`), LIFO free-list `BlockAllocator`, and per-sequence `BlockManager` bounding internal fragmentation to `< 1` block (`<= 15` tokens).
  - [swap_manager.py](engine/swap_manager.py): Bounded page-locked (`pin_memory=True`) host-RAM KV pool with `non_blocking=True` per-block `cudaMemcpyAsync` on a dedicated FIFO `copy_stream` and RAW/WAR stream synchronization.
  - [preemption.py](engine/preemption.py): LIFO tail eviction and FIFO restoration with `headroom_blocks` hysteresis and zero-active deadlock protection.
- **Custom `sm_75` Skinny-M CUDA Kernel (`kernels/`):**
  - [skinny_gemm.cu](kernels/csrc/skinny_gemm.cu), [skinny_gemm.py](kernels/skinny_gemm.py), & [linear.py](kernels/linear.py): On `TU116` (`0` Tensor Cores), `cuBLAS` switches at `M >= 2` to a `64`-row `FP16 SIMT` fallback (`~138 ms/step` at `B = 2`). Assigning one warp per output row with vectorized `half2` loads, `M` `FP32` register accumulators (`2 <= M <= 16`), and `__shfl_down_sync` warp reductions keeps small-batch decode memory-bandwidth-bound.
- **Runners & Profilers (`runners/`, `m01_gpu_probe.py`):**
  - [naive_generate.py](runners/naive_generate.py), [kv_generate.py](runners/kv_generate.py), [paged_generate.py](runners/paged_generate.py), [compare_gemm.py](runners/compare_gemm.py), and [swap_generate.py](runners/swap_generate.py).

---

## Verified Benchmarks (`GTX 1650 SUPER`, `Qwen/Qwen2.5-0.5B-Instruct` FP16)

### Hardware Baseline ([m01_gpu_probe.py](m01_gpu_probe.py))
- **VRAM:** `3,727.0 MiB` driver-allocatable out of `4,096 MiB` physical GDDR6
- **GDDR6 D2D Bandwidth:** `163.50 GB/s` (`85.2%` of `192.0 GB/s` theoretical peak)
- **PCIe Gen 3 ×16 (`15.75 GB/s` peak):** Pinned `64 MiB` reaches `12.82–12.88 GB/s` H2D and `13.05–13.12 GB/s` D2H; `1`–`1024`-block swap sweep plateaus at `12.09–12.38 GB/s` D2H and `11.06–11.15 GB/s` H2D (`~16.9 µs/block` avg)

### Stateless vs. Contiguous KV vs. Paged KV
- **Eliminating $O(N^2)$ recomputation (`T = 1024`, `B = 1`):** `0.56 tok/s` (`1,790.45 ms`) → **`55.24 tok/s` (`18.10 ms`)** (**`98.59×` speedup**, `-97.8 MiB` peak VRAM)
- **Contiguous vs. Paged (`B = 2`, `max_new_tokens = 128`):** `48.00 MiB` reserved (`91.67%` internal frag) → **`4.12 MiB` peak** (`22` blocks, `8.24%` peak internal frag, **`11.6×` less KV VRAM**)

### Skinny-M `sm_75` CUDA Kernel vs. `cuBLAS` ([compare_gemm.py](runners/compare_gemm.py))

| Batch `B` (`seq_len=128`) | `cuBLAS` `F.linear` | Skinny-M `sm_75` | Speedup | Effective BW |
| ---: | ---: | ---: | ---: | ---: |
| `1` (`GEMV`) | `24.11 ms` (`41.47 tok/s`) | `24.19 ms` (`41.34 tok/s`) | `1.00×` | `40.9 GB/s` |
| `2` | `132.11 ms` (`15.14 agg`) | **`22.40 ms` (`89.29 agg`)** | **`5.90×`** | `44.1 GB/s` |
| `4` | `134.93 ms` (`29.64 agg`) | **`22.58 ms` (`177.11 agg`)** | **`5.97×`** | `43.8 GB/s` |
| `8` | `134.51 ms` (`59.48 agg`) | **`22.75 ms` (`351.60 agg`)** | **`5.91×`** | `43.5 GB/s` |
| `16` | `138.65 ms` (`115.40 agg`) | **`24.49 ms` (`653.45 agg`)** | **`5.66×`** | `40.3 GB/s` |

- **End-to-end generation (`B = 4`, `max_new_tokens = 128`):** `15.38` → **`93.46 agg tok/s`** (**`6.08×` faster**, `0` leaked blocks).

### VRAM Exhaustion, Preemption & CPU Offloading ([swap_generate.py](runners/swap_generate.py))

- **Fair Capped-VRAM OOM Sweep (`80` GPU blocks = `15.00 MiB`, `max_new_tokens = 128`):**

| Batch | Peak Demand | Paged Only | Paged `tok/s` | Swapping | Preemptions | DMA `ms` | Swap `tok/s` |
| ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| `2`–`6` | `22`–`66 blks` | `OK` | `83.61`–`235.95` | `OK` | `0` | `0.00` | `82.10`–`228.45` |
| `8` | `87 blks` | **`OOM (crashed)`** | `-` | **`OK (8/8)`** | `1` | `0.41` | **`293.02`** |
| `10` | `104 blks` | **`OOM (crashed)`** | `-` | **`OK (10/10)`** | `3` | `1.05` | **`298.80`** |
| `12` | `119 blks` | **`OOM (crashed)`** | `-` | **`OK (12/12)`** | `7` | `2.23` | **`313.80`** |

- **Pure Swap Overhead vs. Context Length at Fixed `B = 4` (zero batch-shrink penalty):**
  - `T = 128` (`6.0 MiB`): In-VRAM `23.68 ms (168.9 tok/s)` | `+H2D`: `24.49 ms (163.3 tok/s, 1.03×)` | `+D2H+H2D`: `26.64 ms (150.2 tok/s, 1.12×)`
  - `T = 1024` (`48.0 MiB`): In-VRAM `23.49 ms (170.3 tok/s)` | `+H2D`: `28.24 ms (141.6 tok/s, 1.20×)` | `+D2H+H2D`: `32.68 ms (122.4 tok/s, 1.39×)`
  - `T = 2048` (`96.0 MiB`): In-VRAM `24.91 ms (160.6 tok/s)` | `+H2D`: `34.20 ms (117.0 tok/s, 1.37×)` | `+D2H+H2D`: `42.87 ms (93.3 tok/s, 1.72×)`

---

## Setup & Usage

### Environment
```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

> Compiling the `kernels/csrc/skinny_gemm.cu` JIT extension requires `nvcc` (`/usr/local/cuda/bin/nvcc`) and a CUDA-supported host `g++` (`<= 14`; configured in `kernels/skinny_gemm.py` via `_CUDA_GCC14`).

### Verification & Benchmarks
```bash
# Hardware, VRAM headroom, GDDR6 D2D, and PCIe pinned/pageable baseline
.venv/bin/python m01_gpu_probe.py

# Model equivalence & Skinny-M numerical parity
.venv/bin/python -m models.qwen2 --check-logits
.venv/bin/python -m models.qwen2 --check-kv-equivalence
.venv/bin/python -m models.qwen2 --check-paged-equivalence
.venv/bin/python -m models.qwen2 --check-skinny-parity

# Unit & integration tests
.venv/bin/python -m engine.tests.test_kv_cache
.venv/bin/python -m engine.tests.test_paged_kv_cache
.venv/bin/python -m engine.tests.test_swap_manager
.venv/bin/python -m engine.tests.test_preemption
.venv/bin/python -m kernels.tests.test_skinny_gemm

# Runners & comparative benchmarks
.venv/bin/python -m runners.kv_generate --compare-naive
.venv/bin/python -m runners.paged_generate --compare-contiguous
.venv/bin/python -m runners.compare_gemm
.venv/bin/python -m runners.swap_generate --compare-unconstrained
.venv/bin/python -m runners.swap_generate --compare-oom-sweep --num-blocks 80
.venv/bin/python -m runners.swap_generate --profile-swap-context --swap-batch-size 4
```

---

## Roadmap

- [x] GPU/PCIe baseline probe (`m01_gpu_probe.py`)
- [x] Minimal FP16 `Qwen2.5-0.5B` worker (`safetensors` loader, RoPE, GQA, SwiGLU)
- [x] Contiguous KV cache (`prefill()` / `decode_step()`)
- [x] Paged KV cache (`16`-token blocks, `BlockAllocator`, `BlockManager`)
- [x] Custom `sm_75` Skinny-M FP16 CUDA kernel (`2 <= M <= 16`)
- [x] VRAM preemption & pinned CPU RAM offloading (`SwapManager`, `PreemptionManager`)
- [ ] Continuous batching scheduler (`WAITING`, `RUNNING`, `SWAPPED`, `FINISHED`)
- [ ] Hash-based prefix caching with reference counting
- [ ] Bucketed CUDA Graphs for decode replay
- [ ] Group-wise INT4 weight quantization (`Qwen2.5-1.5B` / `3B` inside 4 GB VRAM)
- [ ] Fused PagedAttention & INT4 GEMV CUDA kernels (`nvcc`)
- [ ] Async FastAPI OpenAI-compatible SSE server & metrics endpoint
