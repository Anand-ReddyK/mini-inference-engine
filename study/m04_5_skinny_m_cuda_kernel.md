# Milestone 4.5 — Skinny-M FP16 CUDA Kernel for Small-Batch Decode

**Roadmap reference:** [plan.md](../plan.md#milestone-45--skinny-m-fp16-cuda-kernel-for-small-batch-decode)  
**Target deliverable:** Custom `sm_75` `nvcc` CUDA C++ skinny-M `FP16` matmul kernel (`2 <= M <= 16`) in `kernels/`, a clean `Linear` dispatch hook (`models/layers.py`, `models/qwen2.py`) preserving `cuBLAS` for `M = 1` and `M >= 17`, and a dedicated side-by-side `cuBLAS` GEMM vs. Skinny-M CUDA comparison runner (`runners/compare_gemm.py`) importing `runners/paged_generate.py` to show the `tok/s` increase.

---

## Carryover & Motivation from Milestone 4

- **The `TU116` `64`-Row `FP16 SIMT` Cliff (Measured in M4 Session 3):**
  - On `GTX 1650 SUPER` (`TU116`, `sm_75`, **0 Tensor Cores**, `192 GB/s` GDDR6), `B = 1` decode hits `cuBLAS` `FP16 GEMV` (`~18.5–25.2 ms/step`, `~40–54 tok/s`).
  - At `B = 2`, `cuBLAS` switches to `64`-row GEMM tiling (`ceil(M / 64)` tiles) and falls back to an untuned `FP16 SIMT` software loop costing **`~138–145 ms/step`** (`14.52 agg tok/s` at `B = 2`, `7.26 tok/s` per sequence)—leaving `62/64` tile rows wasted.
  - This milestone eliminates that `~5.5×` latency cliff for small-batch decode (`2 <= M <= 16`) by reading each weight row **once** from GDDR6 and accumulating `M` batch rows in registers.
- **Verified CUDA Build Toolchain (Already Installed — Do Not Reinstall):**
  - `nvcc`: `/usr/local/cuda/bin/nvcc` (`12.9.86`)
  - Host compiler: `/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++` (`GCC 14.4.0`, needed because Fedora 45's system `GCC 16` headers fail in `nvcc 12.9`)
  - Build env/flags for `torch.utils.cpp_extension.load`: `TORCH_CUDA_ARCH_LIST="7.5"`, `CXX=/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++`, `PATH=/usr/local/cuda/bin:$PATH`, and `extra_cuda_cflags=['-O3', '-arch=sm_75', '-ccbin', '/home/anand004/.local/opt/cuda-gcc14/bin/x86_64-conda-linux-gnu-g++']`.
- **Non-Destructive Baselines:** Keep a runtime toggle (`use_skinny_gemm=True/False`) so the old `cuBLAS` `F.linear` path remains directly runnable and comparable side-by-side in both unit microbenchmarks and end-to-end decode sweeps.

---

## Session Plan

- [x] **Session 1: CUDA C++ Extension Setup & Skinny-M `FP16` Kernel (`kernels/csrc/skinny_gemm.cu`, `kernels/skinny_gemm.py`)**
  - **Problem & concepts:**
    - Why `cuBLAS` small-`M` heuristics hurt non-Tensor-Core GPUs (`TU116`) and how inference engines (`llama.cpp` `mmvq`, `Marlin`, `ExLlama`) keep `2 <= M <= 16` bandwidth-bound: load each `W[n, k]` row once using vectorized `half2` (`32`-bit / `64`-bit) global reads, keep `M` `float` accumulators per thread in registers, compute `M` dot products simultaneously, and reduce across the warp via `__shfl_down_sync`.
    - Supporting `[M, K] @ [N, K]^T + bias` (`bias` optional, since Qwen2.5 `q/k/v_proj` have biases while `o/gate/up/down_proj` and `lm_head` do not).
    - Compiling and caching the `sm_75` extension cleanly via `torch.utils.cpp_extension.load` with the isolated `GCC 14.4.0` host compiler.
  - **Target modules:**
    - `kernels/__init__.py`
    - `kernels/csrc/skinny_gemm.cu` (CUDA C++ `FP16` skinny-M kernel + PyTorch C++ binding `skinny_gemm_fp16`)
    - `kernels/skinny_gemm.py` (JIT loader + `skinny_linear(x, weight, bias=None)` wrapper)
    - `kernels/tests/test_skinny_gemm.py` (parity vs. `F.linear` across all Qwen2.5 projection shapes `K=896, N=896/128/4864/151936` and `K=4864, N=896` for `M = 2..16`, plus per-shape `cuBLAS` vs. Skinny-M microbenchmark)
  - **Runnable check:** `.venv/bin/python -m kernels.tests.test_skinny_gemm` compiles the `sm_75` extension cleanly, passes `FP16` numerical parity against `F.linear` for `M = 2..16` (with and without bias), and prints per-layer `ms` and `GB/s` vs. `cuBLAS`.

- [x] **Session 2: Engine Dispatch Hook & End-to-End Model Parity (`kernels/linear.py`, `models/layers.py`, `models/qwen2.py`)**
  - **Problem & concepts:**
    - Designing a clean `linear_fp16(x, weight, bias=None)` dispatch hook that flattens `[..., K]` to `[M, K]`, routes `2 <= M <= 16` (on CUDA `float16`) to `skinny_gemm_fp16`, and keeps `M = 1` (`cuBLAS GEMV`) and `M >= 17` (prefill / large-batch `cuBLAS GEMM`) untouched.
    - Exposing a clean toggle (`set_skinny_gemm_enabled(bool)` / `is_skinny_gemm_enabled()`) so `cuBLAS` `F.linear` can be re-selected at runtime without code edits.
    - Verifying end-to-end model parity across `prefill_paged()` + `decode_step_paged()` for `B = 2, 4, 8, 16` against `cuBLAS` `F.linear`.
  - **Target modules:**
    - `kernels/linear.py` (`linear_fp16`, `set_skinny_gemm_enabled`, `is_skinny_gemm_enabled`)
    - `models/layers.py` (route `q/k/v/o_proj` in `paged_grouped_query_attention` and `gate/up/down_proj` in `mlp` through `linear_fp16`)
    - `models/qwen2.py` (route `lm_head` through `linear_fp16` and add multi-batch `B = 2..16` Skinny-M vs. `cuBLAS` parity verification)
  - **Runnable check:** `.venv/bin/python -m models.qwen2 --check-paged-equivalence` (and `--check-skinny-parity`) passes `16/16` greedy token equivalence and tight `max_logit_diff` across `B = 2, 4, 8, 16`.

- [x] **Session 3: Side-by-Side `cuBLAS` GEMM vs. Skinny-M Benchmark & `tok/s` Analysis (`runners/compare_gemm.py`)**
  - **Problem & concepts:**
    - Running a direct side-by-side comparison of the **Old (`cuBLAS` `F.linear`)** vs. **Current (Skinny-M `sm_75` CUDA Kernel)** implementations in a dedicated runner (`runners/compare_gemm.py`) that imports `generate_paged_batch` and helpers from `runners/paged_generate.py` (keeping `paged_generate.py` clean).
    - Quantifying `ms/step`, per-sequence `tok/s`, aggregate `tok/s`, speedup (`×`), and effective GDDR6 weight bandwidth (`GB/s` vs. `192 GB/s` theoretical peak) across batch sizes (`B = 1, 2, 4, 8, 12, 16, 32, 64`) and real multi-sequence generation to see how `tok/s` scales once the `~140 ms` `cuBLAS` cliff is removed.
    - Pinpointing the remaining fixed overhead in `B = 2..16` (eager PyTorch paged-gather + Python kernel-launch overhead, motivating Milestones 8 & 10).
  - **Target modules:**
    - `runners/compare_gemm.py` (standalone comparison runner importing `runners.paged_generate` and toggling `set_skinny_gemm_enabled(False/True)` to print side-by-side batch-scaling and end-to-end generation `tok/s` tables)
  - **Runnable check:** `.venv/bin/python -m runners.compare_gemm` outputs the side-by-side `cuBLAS` vs. Skinny-M batch-scaling table (`B = 1..64`) and multi-sequence generation `tok/s` comparison.

---

## Kernel Design Walkthrough Notes

1. **Why does the Skinny-M kernel target `M = 2..16` (skipping `M = 1` and stopping before `M = 64`)?**
   - **Why skip `M = 1`:** `cuBLAS` already dispatches `M = 1` to a dedicated bandwidth-bound `FP16 GEMV` kernel (`~25.2 ms/step`) with zero tile padding. The `64`-row `FP16 SIMT` cliff only triggers at `M >= 2` (`~137.8 ms/step` at `B = 2`, wasting `62/64 = 96.9%` of the tile).
   - **Why cap at `M = 16` instead of `64`:** Each thread holds `M` `FP32` accumulators (`float acc[M]`) in **registers** plus ~10 loop/address registers. On `TU116` (`sm_75`), an SM has `65,536` 32-bit registers for up to `1,024` active threads (`64` registers/thread budget for full occupancy). At `M = 16`, `26` registers/thread fits comfortably with full occupancy, whereas `M = 64` (`74` registers/thread) would exceed the budget—forcing **low occupancy** or **register spilling** to slow VRAM—while `cuBLAS`'s `64`-row tiled GEMM already fills `50%–100%` of its tile for `M = 32..64`.
2. **Why does the kernel assign `32` GPU threads per output neuron?**
   - NVIDIA GPUs schedule threads in fixed hardware groups of `32` threads called a **warp** (`lane_id = 0..31`), executing instructions in lockstep (**SIMT**).
   - **Memory coalescing:** When all `32` lanes read adjacent `4`-byte `half2` values simultaneously, `32 × 4 B = 128 B` merges into **one full 128-byte GDDR6 cache-line transaction** (`16` threads would waste half the warp and half the cache line).
   - **Zero-barrier reduction:** Threads in the same warp exchange partial sums directly register-to-register via `__shfl_down_sync` without touching **shared memory** or stalling at `__syncthreads()` (which `64` threads / `2` warps would require).
3. **Why read `2` `FP16` weights at a time (`half2`), how it fits Qwen2.5's dimensions, and how quantization multiplies this win:**
   - **Memory coalescing & register balance (no DL math trick):** `half2` is just a `const __half2*` cast grouping `2` adjacent `16`-bit (`2`-byte) weights into one `32`-bit (`4`-byte) global load. `32 lanes × 4 B = 128 B` fills one full GDDR6 cache line per warp instruction while using only `4` temporary registers (`wf.x, wf.y, xf.x, xf.y`). (`float4` / `8` weights at once uses fewer loop iterations, `4` vs. `14`, but moves the exact same `1,792` bytes from GDDR6 while consuming `16` temporary registers on top of `acc[M]`.)
   - **Exact alignment with Qwen2.5-0.5B:** With `FP16` (`2 B/weight`), `hidden_size K = 896` (`448` `half2` pairs = `14 × 32` exact warp iterations) and `intermediate_size K = 4864` (`2432` `half2` pairs = `76 × 32` exact warp iterations) divide evenly across `32` lanes with zero idle lanes.
   - **Forward link to quantization (Milestones 9–10):** Because small-batch decode (`M = 1..16`) is GDDR6 bandwidth-bound on weights, shrinking each weight from `FP16` (`2 B`) to `INT8` (`1 B`) or packed `INT4` (`0.5 B`) cuts the bytes moved per step by `2×` (`INT8`) or `~3–3.5×` (`INT4`, accounting for per-group `scale`/`zero_point` metadata)—yielding a direct decode `tok/s` speedup **as long as** dequantization happens inside registers on the fly (Milestone 10) rather than unpacking to `FP16` in VRAM (Milestone 9).




---

## Session Notes & Verified Outputs

### Session 1 — CUDA C++ Extension Setup & Skinny-M `FP16` Kernel (`kernels/csrc/skinny_gemm.cu`, `kernels/skinny_gemm.py`)
- **What we built:**
  - [kernels/csrc/skinny_gemm.cu](../kernels/csrc/skinny_gemm.cu): `sm_75` CUDA C++ kernel (`WARPS_PER_BLOCK=8`, 1 warp per output neuron `n`) reading `weight[n, :]` once via vectorized `half2` `__ldg` loads, holding `M` `FP32` register accumulators (`float acc[M]`, templated `M=2..16`), and reducing across 32 lanes via `__shfl_down_sync` before adding optional `bias[n]`.
  - [kernels/skinny_gemm.py](../kernels/skinny_gemm.py): JIT extension loader via `torch.utils.cpp_extension.load` targeting `sm_75` with isolated `GCC 14.4.0` (`-ccbin`) cached into `kernels/build/`, plus `skinny_linear(x, weight, bias=None)`.
  - [kernels/tests/test_skinny_gemm.py](../kernels/tests/test_skinny_gemm.py): `FP16` parity check against `F.linear` across all Qwen2.5-0.5B projection shapes (`M = 2..16`) and per-shape `cuBLAS` vs. Skinny-M microbenchmark.
- **Verified outputs (`python -m kernels.tests.test_skinny_gemm`):**
  - **Numerical parity (`M = 2..16`):** `[PASS]` across all 5 projection shapes (`max_diff = 0.00098–0.00195`).
  - **Per-layer speedups vs. `cuBLAS` `F.linear`:**
    - `q_proj / o_proj` (`896 -> 896`): `0.228–0.255 ms` -> `0.013–0.024 ms` (**`10.48×–17.91×`**)
    - `k_proj / v_proj` (`896 -> 128`): `0.047–0.053 ms` -> `0.017–0.020 ms` (**`2.37×–2.99×`**)
    - `gate_proj / up_proj` (`896 -> 4864`): `1.151–1.195 ms` -> `0.052–0.109 ms` (**`10.57×–22.63×`**, up to `167.3 GB/s`)
    - `down_proj` (`4864 -> 896`): `1.202–1.232 ms` -> `0.052–0.104 ms` (**`11.79×–23.42×`**, up to `168.9 GB/s`)
    - `lm_head` (`896 -> 151936`): `33.433–34.559 ms` -> `1.601–3.617 ms` (**`9.29×–20.95×`**, up to `170.1 GB/s` / `88.6%` of `192 GB/s` theoretical peak).

### Session 2 — Engine Dispatch Hook & End-to-End Model Parity (`kernels/linear.py`, `models/layers.py`, `models/qwen2.py`)
- **What we built:**
  - [kernels/linear.py](../kernels/linear.py): Runtime-toggleable `linear_fp16(x, weight, bias=None)` + `set_skinny_gemm_enabled(bool)` / `is_skinny_gemm_enabled()`. Routes CUDA `float16` inputs with `2 <= M <= 16` (`M = x.numel() // K`) to `skinny_linear`, leaving `M = 1` (`cuBLAS GEMV`), `M >= 17` (prefill / large batches), and disabled mode on `F.linear`.
  - [models/layers.py](../models/layers.py): Wired `q/k/v/o_proj` in `paged_grouped_query_attention` and `gate/up/down_proj` in `swiglu_mlp` through `linear_fp16`.
  - [models/qwen2.py](../models/qwen2.py): Wired `lm_head` in `_forward_with_paged_kv` through `linear_fp16` and added `--check-skinny-parity`.
- **Why Free-Running Greedy Diverged at `B=2` & How Teacher-Forced Parity Solves It:**
  - **Initial error:** Free-running greedy decode at `B=2` matched `16/16` tokens on sequence `0`, and matched the first `13` tokens on sequence `1` (`max_logit_diff = 0.058–0.111` across `decode_step=1..13`), then suddenly jumped to `max_logit_diff = 17.875` at step `14`.
  - **Root cause (1-ULP `FP16` tie flip):** Inspecting `top2` logits at `decode_step=13` showed `ref top2=[(3283, 21.891), (304, 21.875)]` (`1` FP16 ULP apart = `0.0156`) vs. `skinny top2=[(3283, 21.891), (304, 21.891)]` (exact `FP16` tie caused by different `FP32` warp-reduction order vs. `cuBLAS`). Python's `argmax` broke the tie toward the smaller index (`304 < 3283`), causing steps `14..16` to condition on a different token prefix (`"...capital city"` vs. `"...capital in"`).
  - **Teacher-forced parity check:** To verify numerical correctness across all `16` steps without a 1-ULP tie forking subsequent inputs, `_check_skinny_parity` first records `cuBLAS` reference tokens (`ref_tokens`), then runs `Skinny-M` feeding `forced_tokens=ref_tokens` at each step while still recording `Skinny-M`'s own predictions and logits. It asserts `worst_logit_diff < 0.25` across all steps and verifies any `argmax` difference (`tie_flips`) occurred strictly within a `< 0.05` top-2 logit margin.
- **Verified outputs:**
  - **`python -m models.qwen2 --check-skinny-parity`:**
    - `B=2`: `16 steps teacher-forced | worst_logit_diff=0.19434 | tie_flips=0` (`PASS`)
    - `B=4`: `16 steps teacher-forced | worst_logit_diff=0.20996 | tie_flips=1` (`PASS`)
    - `B=8`: `16 steps teacher-forced | worst_logit_diff=0.21875 | tie_flips=0` (`PASS`)
    - `B=16`: `16 steps teacher-forced | worst_logit_diff=0.21289 | tie_flips=4` (`PASS`)
  - **`python -m models.qwen2 --check-paged-equivalence`:**
    - Single-stream parity (`47` prompt tokens, `16` steps): `16/16` match, `last max_logit_diff=0.04688`.
    - Heterogeneous `[2, 1]` batched decode (`lens=(5, 47)`, `16` steps): `Seq 10` (`20` tok, blocks `[3, 5]`) and `Seq 20` (`62` tok, blocks `[2, 1, 0, 4]`) both match `16/16`, `max_logit_diff=0.08203` (`PASS`).

### Session 3 — Side-by-Side `cuBLAS` GEMM vs. Skinny-M Benchmark & `tok/s` Analysis (`runners/compare_gemm.py`)
- **What we built:**
  - [runners/compare_gemm.py](../runners/compare_gemm.py): Dedicated side-by-side comparison runner importing `generate_paged_batch`, `DEFAULT_PROMPTS`, `_decode_step_flops`, and `_gpu_theoretical_peaks` from [runners/paged_generate.py](../runners/paged_generate.py) (keeping `paged_generate.py` clean) and toggling `set_skinny_gemm_enabled(False)` vs. `set_skinny_gemm_enabled(True)`.
- **Verified outputs (`python -m runners.compare_gemm`):**
  - **GPU Peak (`NVIDIA GeForce GTX 1650 SUPER`, `20` SMs @ `1.73 GHz`):** `FP16=8.83 TFLOP/s | FP32=4.42 TFLOP/s | MemBW=192.0 GB/s`.
  - **Batch Scaling (`seq_len=128`, `iters=10`):**
    - `B=1` (`cuBLAS GEMV`): `24.11 ms` (`41.47 agg tok/s`) vs. `24.19 ms` (`41.34 agg tok/s`) — `1.00×` (unchanged).
    - `B=2`: `132.11 ms` (`15.14 agg`, `7.57/seq`) -> **`22.40 ms`** (**`89.29 agg tok/s`**, `44.65/seq`) — **`5.90×` faster**.
    - `B=4`: `134.93 ms` (`29.64 agg`, `7.41/seq`) -> **`22.58 ms`** (**`177.11 agg tok/s`**, `44.28/seq`) — **`5.97×` faster**.
    - `B=8`: `134.51 ms` (`59.48 agg`, `7.43/seq`) -> **`22.75 ms`** (**`351.60 agg tok/s`**, `43.95/seq`) — **`5.91×` faster**.
    - `B=12`: `138.64 ms` (`86.56 agg`, `7.21/seq`) -> **`24.72 ms`** (**`485.47 agg tok/s`**, `40.46/seq`) — **`5.61×` faster**.
    - `B=16`: `138.65 ms` (`115.40 agg`, `7.21/seq`) -> **`24.49 ms`** (**`653.45 agg tok/s`**, `40.84/seq`) — **`5.66×` faster** (beating `B=64`'s `423.02 agg tok/s` with `4×` smaller batch and `6.3×` lower per-token latency).
    - `B=32`: `141.97 ms` (`225.41 agg`) vs. `141.88 ms` (`225.55 agg`) — `1.00×` (`cuBLAS` handoff).
    - `B=64`: `151.29 ms` (`423.02 agg`) vs. `153.54 ms` (`416.82 agg`) — `0.99×` (`cuBLAS` handoff).
  - **End-to-End Multi-Sequence Generation (`B=4`, `max_new_tokens=128`, `4` mixed-length prompts):**
    - `Old cuBLAS (F.linear)`: `prefill=447.57 ms | decode=17235.35 ms (265 toks, mean step=135.71 ms) | agg=15.38 tok/s | leaked=0`.
    - `New Skinny-M (sm_75)`: `prefill=423.50 ms | decode=2835.37 ms (265 toks, mean step=22.33 ms) | agg=93.46 tok/s | leaked=0`.
    - **Net gain:** `15.38 -> 93.46 agg tok/s` (**`6.08×` faster, `+507.9%`**).
  - **Key takeaway for Milestones 8 & 10:** End-to-end step latency stays nearly flat at `22.4–24.5 ms` across `B = 1..16` (`40–44 GB/s` effective weight bandwidth vs. `170.1 GB/s` in the isolated `lm_head` microbenchmark) because eager PyTorch paged-gather + Python kernel-launch overhead across `24` layers consumes `~14–16 ms` per step—the exact bottleneck Milestone 8 (CUDA Graphs) and Milestone 10 (PagedAttention CUDA kernel) target next.

---

## Project Walkthrough Q&As

1. **Q: How did you diagnose and fix the `TU116` small-batch decode throughput cliff without changing your model architecture?**
   - **A:** Milestone 4's batch sweep showed `B = 2` jumping from `25.16 ms` (`B = 1` `GEMV`) to `137.78 ms` because `cuBLAS` on `sm_75` (`0` Tensor Cores) dispatches `M >= 2` to `64`-row `FP16 SIMT` GEMM tiles. I wrote a custom `sm_75` CUDA C++ skinny-M kernel (`2 <= M <= 16`) in [kernels/csrc/skinny_gemm.cu](../kernels/csrc/skinny_gemm.cu) and routed `Linear` projections through a runtime-toggleable `linear_fp16` hook ([kernels/linear.py](../kernels/linear.py)). That dropped `B = 2..16` decode latency from `132–139 ms` to `22.4–24.7 ms` (`5.61×–5.97×` faster), lifting `B = 16` aggregate throughput from `115.40` to `653.45 tok/s` and `B = 4` end-to-end generation from `15.38` to `93.46 tok/s` (`6.08×`).
2. **Q: Why did `B=2` free-running greedy decode diverge at token 13 even though the kernel passed unit parity with `max_diff <= 0.00195`?**
   - **A:** Across 24 layers, `FP32` warp-tree accumulation order differs slightly from `cuBLAS`, yielding `0.058–0.111` logit deltas on identical prefixes. On token 13 of `"The capital of France is..."`, `cuBLAS` scored `[(3283, 21.891), (304, 21.875)]` (`1` FP16 ULP apart) while `Skinny-M` hit an exact `FP16` tie `[(3283, 21.891), (304, 21.891)]`, flipping `argmax` to token `304` and branching the remaining 3 steps onto a different prefix (`max_logit_diff = 17.875`). Using teacher-forced verification (`forced_tokens=ref_tokens`) confirmed `worst_logit_diff <= 0.21875` across all `B = 2, 4, 8, 16` steps and verified all `tie_flips` had `< 0.05` top-2 margin.
3. **Q: Why does `Skinny-M` hit `170.1 GB/s` (`88.6%` of `192 GB/s` peak) on `lm_head` in isolation, yet end-to-end `B=16` decode reports `40.3 GB/s` (`24.49 ms/step`)?**
   - **A:** `_measure_batch_step` divides linear weight bytes (`~0.99 GB` for `0.5B` FP16) by the *entire* `24.49 ms` step, which includes `~14–16 ms` of eager PyTorch paged-KV gather, `repeat_interleave`, masking, and Python dispatch overhead across `24` layers. Eliminating the `~115 ms` `cuBLAS` GEMM stall exposes that launch/gather overhead directly, motivating CUDA Graphs (Milestone 8) and a fused PagedAttention kernel (Milestone 10).

---

## Domain Interview Q&As

**Q: Why is `M = 2..16` still memory-bandwidth-bound on `FP16` GPUs, and how does a skinny-M kernel exploit that?**
- **A:** Each `FP16` weight read (`2` bytes) performs `2M` FLOPs across a batch of `M` rows, giving arithmetic intensity `M` FLOP/byte (`2..16` FLOP/byte)—far below typical GPU compute ridge points (`~46` FLOP/byte on `TU116` at `8.83 TFLOP/s` / `192 GB/s`, and `150+` on Tensor-Core GPUs). Standard `64`-row GEMM tiles waste up to `97%` of tile rows at `B = 2`, whereas a skinny-M kernel assigns one warp per output row `n`, reads `weight[n, :]` **once** from GDDR6 with coalesced `half2` loads, holds `M` `FP32` accumulators in registers, and reduces via `__shfl_down_sync`.

**Q: Why accumulate `FP16` dot products in `FP32` registers (`float acc[M]`) and keep `M <= 16`?**
- **A:** Accumulating `K = 4864` products directly in `FP16` risks precision loss and overflow (`FP16` max `65504`, only `10` mantissa bits), so `float acc[M]` preserves accuracy (`<= 0.00195` max diff vs. `cuBLAS`) before a single `__float2half` store. Capping `M <= 16` keeps per-thread register usage around `~26` registers (`65,536` registers/SM ÷ `1,024` threads = `64` regs/thread budget on `sm_75`), maintaining full SM occupancy without spilling `acc[M]` to local memory.

**Q: How should you test numerical parity of a custom LLM GEMM kernel end-to-end when `FP16` rounding can flip greedy `argmax`?**
- **A:** Free-running autoregressive comparison is fragile to `1`-ULP ties because one coin flip changes all subsequent token inputs. Instead, run **teacher-forced parity**: record the reference engine's tokens (`ref_tokens`), run the custom kernel while feeding `ref_tokens` as the next-step input at every position, assert a tight `max_logit_diff` bound across all steps (`< 0.25`), and assert that any `argmax` discrepancy occurs strictly when the reference `top1 - top2` logit margin is within floating-point noise (`< 0.05`).
