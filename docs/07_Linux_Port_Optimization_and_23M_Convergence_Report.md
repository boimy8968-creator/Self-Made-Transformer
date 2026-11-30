# Linux Port, Optimization, and 23.2M Convergence Report

**Project:** Pure C++/CUDA Transformer Engine (`Self-Made-Transformer`)  
**Branch:** `linux-port` (Commits `3c386cb` and `2d250b8`, building on `main` `2720e93`)  
**Target Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM, Compute Capability `sm_89`, Driver `615.78.08`)  
**Build Toolchain:** Arch Linux, `g++ (GCC) 16.2.1 20260810`, `nvcc` CUDA `13.4.92` (`V13.4.92`), `CMake 4.4.5`  
**Final Verified Checkpoint:** `model_ckpt.bin` / `model_ckpt_23M_12k_loss164.bin` (`279,003,939` bytes, `23,240,704` unique params, step `12,000`)

---

## 1. Executive Summary

This report documents the full engineering transition of `Self-Made-Transformer` from a Windows/MSVC prototype (`3.71M` parameters, stalled at ~`2.6` cross-entropy loss) to a native Linux/CUDA engine (`23.24M` parameters, verified at **`1.64894` mean cross-entropy loss** and **`5.20144` perplexity** across `409,600` evaluated tokens).

Across two milestone commits (`3c386cb` and `2d250b8`), **21 source, header, and build files** were ported, debugged, optimized, and scaled:

| Stage | Commit | Key Scope | Measured Result / Impact |
| :--- | :--- | :--- | :--- |
| **Baseline (`main`)** | `2720e93` | Windows/MSVC, Win32 `CreateFileMapping`, `D=256, H=8, L=2, S=128` (`3.71M` params), constant LR `5e-4`, unshuffled sequential reads | Stalled at `~2.6` cross-entropy loss |
| **Linux Port** | `3c386cb` | CMake `sm_89` build, strict GCC 16 headers, POSIX `mmap` data loader, eager `train_loop.cu`, gated telemetry | Clean GCC 16 / CUDA 13.4 build; `train_loop` at `2.60433 ms/step`; clean inference stdout |
| **Optimization & Scaling (P0+P2+P1+Chat)** | `2d250b8` | Unique RNG seeds, $1/\sqrt{2L}$ residual init, `S+1` random-offset sampling, `64×64×16` tiled `bmm` backward, zero-copy `view()`, reusable clip workspace, `D=512, H=8, L=6, S=256` (`23.24M` params), warmup + cosine LR, `4×` grad accum, `"SMT2"` v2 checkpoints, chat `<eos>` fix | `--overfit-test`: `9.06922 -> 0.000739686` in `300` steps (`183.485 ms/step`); full `12,000`-step run (`98.3M` tokens): **`1.64894` eval CE loss** (`5.20144` PPL) |

```mermaid
flowchart TD
    B["Baseline Windows Build (2720e93): 3.71M Params, Loss ~2.6"] --> P["Linux Port (3c386cb)"]
    P --> P0["P0: RNG Seed Fix, 1/sqrt(2L) Init, K%16 Guard, S+1 Random Sampling, --overfit-test"]
    P0 --> P2["P2: Tiled bmm Backward, Async Memset, Reusable Clip Buffer, Zero-Copy view()"]
    P2 --> P1["P1: D=512 L=6 S=256 (23.24M), Grad Accum 4x, Warmup+Cosine LR, SMT2 Checkpoints"]
    P1 --> CF["Chat Fix: encode(..., add_eos=false) Preserves Prompt Continuation"]
    CF --> V["Verified Build (2026-11-30): Eval CE Loss 1.64894 (PPL 5.20144) at 32,064 tok/s"]
```

---

## 2. Detailed Change Log & Technical Impact

### Phase A — Windows-to-Linux Port (`3c386cb`)

| File | Change Made | Effect on Project |
| :--- | :--- | :--- |
| [build.bat](file:///home/atharv/Documents/Self-Made-Transformer/build.bat), [build_train.bat](file:///home/atharv/Documents/Self-Made-Transformer/build_train.bat) | Deleted Windows MSVC batch scripts | Removed Windows-only `vcvars64.bat` / `NMake` build entrypoints |
| [build.sh](file:///home/atharv/Documents/Self-Made-Transformer/build.sh), [build_train.sh](file:///home/atharv/Documents/Self-Made-Transformer/build_train.sh) | Created executable Bash build wrappers prepending `/opt/cuda/bin` to `PATH` and invoking `cmake .. && make` / `make train_loop` | Reproducible one-command Linux builds for `cuda_engine`, `train_loop`, and `preprocess` |
| [CMakeLists.txt](file:///home/atharv/Documents/Self-Made-Transformer/CMakeLists.txt) | Set `CMAKE_CUDA_ARCHITECTURES 89`, `CMAKE_CXX_FLAGS "-O3 -std=c++17 -Wall -pthread"`, `CMAKE_CUDA_FLAGS "-arch=sm_89 -O3 -std=c++17 --default-stream per-thread -Xcompiler -Wall -Xcompiler -pthread"`; removed `-w` and `CMAKE_CUDA_COMPILER_WORKS TRUE`; defined `cuda_engine`, `train_loop`, and `preprocess` | Enforced strict `-Wall` diagnostics under GCC 16 and native Ada Lovelace (`sm_89`) code generation with CUDA separable compilation |
| [core/graph_runner.h](file:///home/atharv/Documents/Self-Made-Transformer/core/graph_runner.h), [core/graph_runner.cpp](file:///home/atharv/Documents/Self-Made-Transformer/core/graph_runner.cpp) | Added `#include <stdexcept>` and `#include <string>`; reordered initializer list to `graph(nullptr), instance(nullptr), is_captured(false)` | Resolved GCC 16 missing `std::runtime_error`/`std::string` errors and eliminated `-Wreorder` warning |
| [core/tensor.cpp](file:///home/atharv/Documents/Self-Made-Transformer/core/tensor.cpp) | Added `#include <cmath>`; cast `static_cast<size_t>(total_size)` in `Tensor::fill()` | Fixed `std::sqrt` compile error in `Tensor::grad_norm()` and eliminated `-Wsign-compare` warning |
| [training/checkpoint.cpp](file:///home/atharv/Documents/Self-Made-Transformer/training/checkpoint.cpp), [layers/embedding.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/embedding.cu), [inference/inference.h](file:///home/atharv/Documents/Self-Made-Transformer/inference/inference.h) | Added explicit `#include <memory>`, `<stdexcept>`, `<cstdint>`, `<vector>` | Eliminated fragile transitive standard-header dependencies across GCC 16 translation units |
| [data/data_loader.h](file:///home/atharv/Documents/Self-Made-Transformer/data/data_loader.h), [data/data_loader.cu](file:///home/atharv/Documents/Self-Made-Transformer/data/data_loader.cu) | Removed `<windows.h>`, `HANDLE`, `CreateFileA`, `GetFileSizeEx`, `CreateFileMappingA`, `MapViewOfFile`, `UnmapViewOfFile`, `CloseHandle`; replaced with `int fd`, `<fcntl.h>`, `<sys/mman.h>`, `<sys/stat.h>`, `<unistd.h>`, `open()`, `fstat()`, `mmap(..., PROT_READ, MAP_PRIVATE, ...)`, `MAP_FAILED` checks, `munmap()`, and `close()` | Enabled native Linux virtual memory file mapping of `data/train_tokens.bin` (`1.87 GB`) with zero Win32 dependencies |
| [training/train_loop.cu](file:///home/atharv/Documents/Self-Made-Transformer/training/train_loop.cu) | Removed `CUDAGraphRunner` stream capture around dynamic `cudaMallocAsync`/`cudaMemset` tensor allocations; added `cudaDeviceSynchronize()` around warmup/timed eager loops and `cudaFreeAsync(d_t, 0)`; added `int target_class = (int)targets[idx];` in `cross_entropy_forward_kernel` | Fixed runtime crash (`operation failed due to a previous error during capture`) caused by synchronous/unsupported allocation patterns inside `cudaStreamBeginCapture`; benchmark runs cleanly at `2.60433 ms/step` |
| [layers/modules.h](file:///home/atharv/Documents/Self-Made-Transformer/layers/modules.h) | Gated `[Softmax Telemetry] Max Pre-Softmax Logit` diagnostic and its `cudaMemcpy(..., cudaMemcpyDeviceToHost)` behind `#ifdef DEBUG_TELEMETRY` and routed it to `std::cerr` | Removed stdout pollution mid-response during `--chat` and eliminated periodic D2H sync stalls during default builds |

---

### Phase B — Convergence Audit Fixes, Performance Optimizations & Model Scaling (`2d250b8`)

#### 1. P0 — Correctness, Initialization & Data Pipeline
- **Unique Atomic RNG Seeds ([layers/modules.h](file:///home/atharv/Documents/Self-Made-Transformer/layers/modules.h#L15-L42), [layers/embedding.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/embedding.cu#L59-L67)):**
  - *Before:* Every `Linear` and `Embedding` layer constructed `std::mt19937 gen(42)`. Inside every attention layer, $W_q = W_k = W_v = W_{\text{out}}$ identically, and all Transformer blocks `0..L-1` initialized to identical weights.
  - *After:* Added `next_layer_init_seed()` (`std::atomic<uint32_t>` starting at `42` for `Linear`) and `seed_counter` (`10000` for `Embedding`).
  - *Effect:* Every projection matrix, block, and embedding table initializes with independent `N(0, std)` draws, breaking $Q/K/V$ and inter-block symmetry from step `1`.
- **GPT-2 Residual Output Scaling $1/\sqrt{2L}$ ([layers/encoder.h](file:///home/atharv/Documents/Self-Made-Transformer/layers/encoder.h), [layers/encoder.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/encoder.cu), [layers/modules.h](file:///home/atharv/Documents/Self-Made-Transformer/layers/modules.h)):**
  - *Change:* Stored `(vocab_size, embed_dim, num_heads, num_blocks, max_seq_len)` on [`TransformerEncoder`](file:///home/atharv/Documents/Self-Made-Transformer/layers/encoder.h#L20-L34) and initialized residual projections `mhsa.out_proj` and `mlp2` with `init_std = 0.02f / std::sqrt(2.0f * num_blocks)` (`0.0057735f` at `L = 6`).
  - *Effect:* Prevents residual variance from growing linearly with depth when scaling from `L = 2` to `L = 6`.
- **`bmm` Tiling Bounds Guard ([layers/bmm.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/bmm.cu#L467)):**
  - *Change:* Tightened `aligned` from `K % 4 == 0` to `K % BK == 0` (`BK = 16`).
  - *Effect:* Eliminates silent tail truncation in `bmm_forward_kernel` / `bmm_forward_transB_kernel` whenever `K` is divisible by `4` but not `16`.
- **`S + 1` Random-Offset Batching & Pinned Staging ([data/data_loader.h](file:///home/atharv/Documents/Self-Made-Transformer/data/data_loader.h), [data/data_loader.cu](file:///home/atharv/Documents/Self-Made-Transformer/data/data_loader.cu)):**
  - *Before:* `BinaryDataLoader` streamed sequentially from offset `0`, covering only `20.48M / 468.41M` (`4.37%`) of `data/train_tokens.bin` in 10,000 steps, while `cast_and_shift_targets_kernel` forced `target = 0` (`<pad>`, nonexistent in the dataset) at `s = S - 1` (`0.78%` label corruption).
  - *After:* Added `get_next_batch_pair()` with `std::mt19937_64 rng(1337)`, pinned host buffer `h_stage_ints` (`cudaMallocHost`), `cudaEvent_t stage_copy_done`, and `split_inputs_targets_kernel`. Samples `B` independent `S + 1` windows across `[0, total_tokens - (S + 1)]`, emitting exact `[B, S]` float inputs and `[B * S]` `int32` shifted targets.
  - *Effect:* Eliminated bogus `<pad>` targets, exposed all `468,408,570` tokens (`1.95%` `<unk>`, `6.1642 nats` unigram entropy), and guaranteed true async DMA from pinned host memory even though Linux returns `cudaErrorNotSupported (801)` from `cudaHostRegister` on read-only file-backed `mmap`.
- **Single-Batch Overfit Verification Mode ([main.cu](file:///home/atharv/Documents/Self-Made-Transformer/main.cu#L232-L280)):**
  - *Change:* Added `--overfit-test` (`weight_decay = 0.0f`, single fixed batch, leaves `model_ckpt.bin` untouched).
  - *Effect:* Verified end-to-end forward/backward gradient correctness down to `0.000739686` loss prior to launching the 12,000-step run.

#### 2. P2 — Throughput & Memory Optimizations
- **Tiled Backward BMM Kernels ([layers/bmm.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/bmm.cu#L223-L398)):**
  - *Before:* `bmm_backward_A_kernel` and `bmm_backward_B_kernel` executed naive global-memory scalar loops per output element (`O(N)` / `O(M)` uncached global reads + `atomicAdd` per thread).
  - *After:* Implemented `64×64×16` shared-memory tiled kernels (`BM = 64, BN = 64, BK = 16, TM = 4, TN = 4`, `+1` padding to eliminate bank conflicts, `4×4` register blocking, coalesced global loads). Unified `transB` true/false cases in `bmm_backward_B_kernel` as $L^T R$ using `atomicAdd` on final tile stores to safely accumulate `b_stride_B == 0` broadcast weights.
  - *Effect:* Made scaling to `D = 512, L = 6, S = 256` (`23.24M` params, `B = 8`) practical on an RTX 4060 Laptop GPU at **`~183.5 ms` per micro-batch**.
- **Async Gradient Zeroing ([core/tensor.cpp](file:///home/atharv/Documents/Self-Made-Transformer/core/tensor.cpp#L53)):**
  - *Change:* Replaced synchronous `cudaMemset` in `Tensor::Tensor` with `cudaMemsetAsync(..., cudaStreamPerThread)`.
  - *Effect:* Removed ~20 host-device synchronization barriers per Transformer block per micro-batch.
- **Reusable Gradient-Clip Workspace ([training/clip_grad.cu](file:///home/atharv/Documents/Self-Made-Transformer/training/clip_grad.cu#L38-L108)):**
  - *Before:* `clip_grad_norm` performed synchronous `cudaMalloc`, `cudaMemcpy`, and `cudaFree` inside a loop for every parameter tensor (`100` tensors -> `100` alloc/free cycles per step).
  - *After:* Added a persistent `ClipWorkspace` buffer (`d_partial` + `h_partial`) packing all parameter block partial sums into a single contiguous device allocation with one D2H `cudaMemcpy` and `double`-precision host summation.
  - *Effect:* Eliminated per-step CUDA allocator stalls and improved global norm reduction precision.
- **Zero-Copy Contiguous `view()` ([layers/permute.cu](file:///home/atharv/Documents/Self-Made-Transformer/layers/permute.cu#L92-L149)):**
  - *Before:* Every `view()` call allocated a brand-new `Tensor` (`data` + `grad`) and launched `copy_kernel` + `permute_backward_kernel`.
  - *After:* Added `is_contiguous()`; contiguous reshapes return a metadata view sharing `input->data` and `input->grad` `std::shared_ptr`s while keeping `out->parents.push_back(input)` for topological autograd traversal and omitting the backward closure (avoiding duplicate gradient accumulation). Non-contiguous inputs fall back to `copy_kernel`.
  - *Effect:* Eliminated 4 tensor allocations/copies per Transformer block (`24` per forward/backward pass at `L = 6`) plus the `encoded -> [B*S, D]` reshape copy before `lm_head`.
- **Log-Step-Only D2H Telemetry ([main.cu](file:///home/atharv/Documents/Self-Made-Transformer/main.cu#L80-L127)):**
  - *Change:* Extracted `run_microbatch_step()` and `sample_and_check_grad_norms()` so `loss` D2H `cudaMemcpy` and `Tensor::grad_norm()` (which copies full `[V, D]` gradient arrays to host) execute only on log steps (`every 20 steps`), not every micro-batch.

#### 3. P1 — Architecture Scaling, Schedule, Checkpointing & Chat Fix
- **Scaled Target Architecture & Hyperparameters ([main.cu](file:///home/atharv/Documents/Self-Made-Transformer/main.cu#L158-L320)):**
  - Scaled from `D=256, H=8, L=2, S=128` (`3,709,952` params) to **`D=512, H=8, L=6, S=256`** (`head_dim = 64`, **`23,240,704` unique params**).
  - Micro-batch `B = 8` × `grad_accum_steps = 4` = **`8,192` tokens per optimizer step** (micro-batch losses scaled by `1.0f / grad_accum_steps` via `layers/scale.h`), fitting comfortably inside 8 GB VRAM.
  - Optimizer: `AdamW(max_lr = 6e-4, min_lr = 3e-5, beta1 = 0.9, beta2 = 0.95, eps = 1e-8, weight_decay = 0.1)`.
  - Learning rate schedule (`compute_cosine_lr`): `500`-step linear warmup followed by cosine decay to `3e-5` over `12,000` optimizer steps (`98,304,000` tokens = ~`21.0%` of `data/train_tokens.bin`), indexed via `optimizer.t` so resumed runs continue smoothly along the curve.
- **Versioned `"SMT2"` Checkpoints ([training/checkpoint.h](file:///home/atharv/Documents/Self-Made-Transformer/training/checkpoint.h), [training/checkpoint.cpp](file:///home/atharv/Documents/Self-Made-Transformer/training/checkpoint.cpp)):**
  - Added magic `0x534D5432` (`"SMT2"`), `version = 2`, and 6 architecture metadata fields (`V, D, H, L, S, optimizer_step`), `inspect_checkpoint()`, per-tensor size headers, bounds checks (`map_size`, `str_len`, `param_count`), and atomic `.tmp` + `std::rename` writes.
  - Legacy or shape-mismatched `model_ckpt.bin` files now fail cleanly with descriptive exceptions in `--train --resume` and warn safely in `--chat` without crashing.
- **Chat Prompt `<eos>` Fix ([data/tokenizer.h](file:///home/atharv/Documents/Self-Made-Transformer/data/tokenizer.h), [data/tokenizer.cpp](file:///home/atharv/Documents/Self-Made-Transformer/data/tokenizer.cpp), [main.cu](file:///home/atharv/Documents/Self-Made-Transformer/main.cu#L208), [inference/inference.cu](file:///home/atharv/Documents/Self-Made-Transformer/inference/inference.cu#L18)):**
  - *Before:* `Tokenizer::encode()` unconditionally appended token `3` (`<eos>`), causing `Once upon a time` to encode as `2 47 51 6 170 3` and prompting the model to start a brand new story after `<eos>`.
  - *After:* Added `bool add_eos = true` to `Tokenizer::encode()`; `--chat` (`main.cu` and `inference/inference.cu`) passes `tokenizer.encode(prompt, false, false)`, keeping `<bos>` (`2`) and omitting `<eos>` (`3`), while `tools/preprocess.cpp` retains default `add_eos = true`.

---

## 3. Current Build Documentation (Verified State)

### Build Environment & Compiler Configuration
Verified on `2026-11-30`:
- **C++ Host Compiler:** `/usr/bin/c++` — `g++ (GCC) 16.2.1 20260810`
- **CUDA Compiler:** `/opt/cuda/bin/nvcc` — `Cuda compilation tools, release 13.4, V13.4.92` (`Build cuda_13.4.r13.4/compiler.38855100_0`)
- **Build System:** `cmake version 4.4.5` (`Unix Makefiles` generator)
- **GPU:** `NVIDIA GeForce RTX 4060 Laptop GPU`, `8188 MiB`, Driver `615.78.08`
- **Actual Compile Flags (`build/CMakeFiles/cuda_engine.dir/flags.make`):**
  - `CUDA_FLAGS`: `-arch=sm_89 -O3 -std=c++17 --default-stream per-thread -Xcompiler -Wall -Xcompiler -pthread --generate-code=arch=compute_89,code=[compute_89,sm_89]`
  - `CXX_FLAGS`: `-O3 -std=c++17 -Wall -pthread -std=gnu++17`
  - **Device Linking:** `CUDA_SEPARABLE_COMPILATION ON` (`-rdc=true` + `nvcc -dlink` producing `cmake_device_link.o`, linked against `-lcudadevrt -lcudart_static -lrt -lpthread -ldl`).
  - **Embedded GPU ELF (`cuobjdump --list-elf build/cuda_engine`):** `cuda_engine.1.sm_89.cubin`

### Built Targets & Verification Commands

| Artifact | Size | Build Command | Verification Result |
| :--- | :--- | :--- | :--- |
| [build/cuda_engine](file:///home/atharv/Documents/Self-Made-Transformer/build/cuda_engine) | `1,978,808` bytes (`1.9M`) | `./build.sh` | Built cleanly (`exit 0`); `--chat`, `--overfit-test`, and `--train` verified |
| [build/train_loop](file:///home/atharv/Documents/Self-Made-Transformer/build/train_loop) | `2,043,616` bytes (`2.0M`) | `./build.sh` / `./build_train.sh` | Built cleanly (`exit 0`); executed `100` eager iterations at **`2.60433 ms/step`** |
| [build/preprocess](file:///home/atharv/Documents/Self-Made-Transformer/build/preprocess) | `59,120` bytes (`58K`) | `./build.sh` | Built cleanly (`exit 0`); `./build/preprocess` CLI confirmed |

---

## 4. Losses, Evaluation & Generation Metrics

### A. Cross-Stage Loss Comparison

| Model / Stage | Params | Context (`S`) | Tokens Seen | Measured Loss (CE) | Perplexity | Source / Verification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline (`main`, pre-port)** | `3,709,952` (`D=256, L=2`) | `128` | `~14.3M` (`t=7000`) | `~2.6` (stalled) | `~13.46` | Baseline plateau reported prior to optimization |
| **Overfit Sanity Check (`--overfit-test`, step 1 -> 300)** | `23,240,704` (`D=512, L=6`) | `256` | 1 fixed batch (`2,048` tok/step) | `9.06922 -> 0.000739686` | `8683.8 -> 1.00074` | Observed `./build/cuda_engine --overfit-test` run (`183.485 ms/step`) |
| **Final Trained Checkpoint (`model_ckpt.bin`, step 12,000)** | `23,240,704` (`D=512, L=6`) | `256` | `98,304,000` (`12k × 8,192`) | **`1.64894`** *(eval over 409,600 tok)* | **`5.20144`** | Measured via read-only evaluator on `200` random batches from `data/train_tokens.bin`; matches archived filename `model_ckpt_23M_12k_loss164.bin` |

### B. Single-Batch Overfit Verification Trajectory (`./build/cuda_engine --overfit-test`)
Run on `D=512, H=8, L=6, S=256, B=8` (`weight_decay = 0.0f`, `max_lr = 6e-4f`, `min_lr = 6e-5f`, `warmup = 20`, `steps = 300`):

| Step | Learning Rate | CE Loss | `GradNorm LM` | `GradNorm L0_Q` | Cumulative Avg Step Time |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `3.000e-05` | `9.06922` | `1.67532` | `0.0354385` | `273.638 ms/step` |
| 25 | `5.997e-04` | `2.51510` | `1.50727` | `0.0675984` | `184.371 ms/step` |
| 50 | `5.858e-04` | `0.0216149` | `0.133598` | `0.0175594` | `182.471 ms/step` |
| 75 | `5.519e-04` | `0.0025677` | `0.0112563` | `1.313e-04` | `181.966 ms/step` |
| 100 | `5.007e-04` | `0.00148506` | `0.00216838` | `2.926e-05` | `181.961 ms/step` |
| 125 | `4.361e-04` | `0.00121198` | `0.0016232` | `1.178e-05` | `182.244 ms/step` |
| 150 | `3.632e-04` | `0.00105583` | `9.489e-04` | `8.212e-06` | `182.317 ms/step` |
| 175 | `2.878e-04` | `9.444e-04` | `9.340e-04` | `4.283e-06` | `182.616 ms/step` |
| 200 | `2.156e-04` | `9.006e-04` | `0.00428408` | `2.655e-06` | `182.805 ms/step` |
| 225 | `1.524e-04` | `8.158e-04` | `2.766e-04` | `1.930e-06` | `182.954 ms/step` |
| 250 | `1.030e-04` | `7.811e-04` | `3.898e-04` | `1.232e-06` | `183.131 ms/step` |
| 275 | `7.141e-05` | `7.579e-04` | `7.960e-04` | `8.929e-07` | `183.305 ms/step` |
| 300 | `6.002e-05` | `7.397e-04` | `7.577e-04` | `6.494e-07` | `183.485 ms/step` |

### C. Final Checkpoint Evaluation (`model_ckpt.bin` at Step `12,000`)
Measured directly via forward evaluation over **`200` random batches (`409,600` tokens)** sampled from `data/train_tokens.bin` (`B = 8, S = 256`):
- **Mean Cross-Entropy Loss:** **`1.64894`**
- **Perplexity ($\exp(\text{CE})$):** **`5.20144`**
- **Per-Batch Loss Range:** `[1.37851, 2.02259]`
- **Forward Evaluation Speed:** `63.8723 ms/batch` (**`32,064 tok/s`**)

### D. Verified Interactive Chat Outputs (`./build/cuda_engine --chat`, Step `12,000`)
Observed directly after the `add_eos = false` tokenizer fix (`temperature = 0.8, top_p = 0.9, max_new_tokens = 32`):
- Prompt `Once upon a time` -> `Debug [Encoded]: 2 47 51 6 170`  
  Output: `Once upon a time there was a young boy named He loved to go to the park and play with his friends.`
- Prompt `Lily had a` -> `Debug [Encoded]: 2 42 22 6`  
  Output: `Lily had a on her head. She had a long dress and a pretty dress. She liked to play with her dolls. She did not like to share her things. She was selfish. She`
- Prompt `Ben wanted to` -> `Debug [Encoded]: 2 95 40 7`  
  Output: `Ben wanted to show Lily his new toy. He took it from her and said, "Look, Lily, I have a new toy to play with!"`

---

## 5. Checkpoint & Weight Statistics (`model_ckpt.bin`)

### A. Checkpoint Metadata & Memory Footprint
- **Files:** `model_ckpt.bin` and `model_ckpt_23M_12k_loss164.bin` (identical contents, SHA-256 `1d4c33a22eabe19a41b5e73190dc8cb40ccd4ddbb49b6ba19e8f5ad11d1e371d`)
- **File Size:** `279,003,939` bytes (`~266.08 MiB` on disk)
- **Header:** `magic = 0x534D5432` (`SMT2`), `version = 2`, `V = 8192`, `D = 512`, `H = 8`, `L = 6`, `S = 256`, `opt_step = 12000`
- **Total Unique Parameters:** **`23,240,704`** across **`100`** parameter tensors (`0` NaNs, `0` Infs, `0` trailing unread bytes)
  - Tied Embeddings (`token_embed.weight`): `4,194,304` (`18.05%`)
  - Positional Embeddings (`pos_embed.weight`): `131,072` (`0.56%`)
  - `6` Transformer Blocks (`3,152,384` / block): `18,914,304` (`81.38%`)
  - Final LayerNorm (`final_ln.weight` + `bias`): `1,024` (`0.004%`)
- **Static FP32 Training VRAM (`w + g + m + v`, `16 bytes/param`):** `371,851,264` bytes (**`354.63 MiB`**)

### B. Key Numerical Observations from Trained Weights & Moments
1. **Healthy Zero-Mean Matrix Projections:** All 2D weight matrices (`q/k/v/out`, `mlp1`, `mlp2`) remain tightly centered near `mean ≈ 0` with `std` in `0.0108–0.0399` and `max |w| <= 0.777`, confirming decoupled weight decay (`0.1`) prevented logit or weight drift.
2. **Depth-Wise Residual Conditioning:** `block0.mhsa.out_proj.weight` retains a tighter `std = 0.010791` while deeper blocks (`block1–5`) grow to `0.0278–0.0326`; `block0.ln1.weight` adapts to `mean = 0.486571` before rising across depth (`0.819 -> 0.945 -> 0.969 -> 0.927 -> 0.967`).
3. **Final LayerNorm Temperature Scaling:** Because `token_embed.weight` (tied with `lm_head`) is regularized by weight decay (`rms = 0.039903`) while 1D LayerNorm weights are exempt from weight decay, `final_ln.weight` learned `mean = 2.226899` (`max = 3.08094`), acting as an effective logit scale prior to softmax.
4. **Softmax Shift-Invariance in `k_proj.bias`:** Adding a constant bias to $K$ shifts all attention logits $q_t \cdot (k_s + b_k)$ equally per query row and cancels inside row-wise softmax. Consequently, `k_proj.bias` gradients vanish up to floating-point rounding (`m_rms ≈ 7.1e-12 – 1.3e-11`, `v_mean ≈ 1.0e-21 – 2.6e-21`, `rms ≈ 0.00021 – 0.00125`), matching theoretical attention behavior.

### C. Full 100-Tensor Weight Statistics (`model_ckpt.bin`, Step `12,000`)

| # | Tensor | Numel | Mean | Std | RMS | L2 Norm | Min | Max | NaN/Inf |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `token_embed.weight` | 4,194,304 | +0.001180 | 0.039886 | 0.039903 | 81.7213 | -0.77683 | +0.70080 | 0 |
| 1 | `pos_embed.weight` | 131,072 | -0.000090 | 0.013724 | 0.013724 | 4.9687 | -0.67072 | +0.33892 | 0 |
| 2 | `block0.mhsa.q_proj.weight` | 262,144 | -0.000009 | 0.023318 | 0.023318 | 11.9389 | -0.21110 | +0.19145 | 0 |
| 3 | `block0.mhsa.q_proj.bias` | 512 | -0.006817 | 0.220975 | 0.221080 | 5.0025 | -0.54048 | +0.58257 | 0 |
| 4 | `block0.mhsa.k_proj.weight` | 262,144 | -0.000025 | 0.024229 | 0.024229 | 12.4052 | -0.17597 | +0.17946 | 0 |
| 5 | `block0.mhsa.k_proj.bias` | 512 | +0.000002 | 0.000206 | 0.000206 | 0.0047 | -0.00099 | +0.00105 | 0 |
| 6 | `block0.mhsa.v_proj.weight` | 262,144 | +0.000001 | 0.013175 | 0.013175 | 6.7456 | -0.09945 | +0.10211 | 0 |
| 7 | `block0.mhsa.v_proj.bias` | 512 | -0.000304 | 0.003966 | 0.003977 | 0.0900 | -0.02872 | +0.01428 | 0 |
| 8 | `block0.mhsa.out_proj.weight` | 262,144 | -0.000000 | 0.010791 | 0.010791 | 5.5250 | -0.31211 | +0.31195 | 0 |
| 9 | `block0.mhsa.out_proj.bias` | 512 | -0.000275 | 0.026615 | 0.026616 | 0.6023 | -0.14242 | +0.25487 | 0 |
| 10 | `block0.ln1.weight` | 512 | +0.486571 | 0.100953 | 0.496934 | 11.2443 | +0.24421 | +0.89351 | 0 |
| 11 | `block0.ln1.bias` | 512 | -0.000271 | 0.028597 | 0.028598 | 0.6471 | -0.09562 | +0.12843 | 0 |
| 12 | `block0.mlp1.weight` | 1,048,576 | +0.000003 | 0.033366 | 0.033366 | 34.1672 | -0.26473 | +0.25375 | 0 |
| 13 | `block0.mlp1.bias` | 2,048 | -0.035266 | 0.028851 | 0.045564 | 2.0620 | -0.15914 | +0.31185 | 0 |
| 14 | `block0.mlp2.weight` | 1,048,576 | -0.000081 | 0.027253 | 0.027253 | 27.9068 | -0.35003 | +0.31618 | 0 |
| 15 | `block0.mlp2.bias` | 512 | +0.000098 | 0.036643 | 0.036643 | 0.8291 | -0.36586 | +0.12705 | 0 |
| 16 | `block0.ln2.weight` | 512 | +0.945035 | 0.053583 | 0.946553 | 21.4181 | +0.77663 | +1.27219 | 0 |
| 17 | `block0.ln2.bias` | 512 | +0.001516 | 0.029061 | 0.029100 | 0.6585 | -0.11838 | +0.12429 | 0 |
| 18 | `block1.mhsa.q_proj.weight` | 262,144 | -0.000081 | 0.028679 | 0.028679 | 14.6835 | -0.14528 | +0.14154 | 0 |
| 19 | `block1.mhsa.q_proj.bias` | 512 | +0.001495 | 0.050386 | 0.050408 | 1.1406 | -0.16986 | +0.15184 | 0 |
| 20 | `block1.mhsa.k_proj.weight` | 262,144 | +0.000013 | 0.027884 | 0.027884 | 14.2765 | -0.41179 | +0.44073 | 0 |
| 21 | `block1.mhsa.k_proj.bias` | 512 | +0.000018 | 0.000567 | 0.000567 | 0.0128 | -0.00259 | +0.00222 | 0 |
| 22 | `block1.mhsa.v_proj.weight` | 262,144 | -0.000037 | 0.029970 | 0.029970 | 15.3444 | -0.14543 | +0.15560 | 0 |
| 23 | `block1.mhsa.v_proj.bias` | 512 | -0.000256 | 0.010367 | 0.010371 | 0.2347 | -0.02885 | +0.02980 | 0 |
| 24 | `block1.mhsa.out_proj.weight` | 262,144 | +0.000015 | 0.027787 | 0.027787 | 14.2270 | -0.35492 | +0.25857 | 0 |
| 25 | `block1.mhsa.out_proj.bias` | 512 | -0.000120 | 0.034006 | 0.034006 | 0.7695 | -0.12518 | +0.12400 | 0 |
| 26 | `block1.ln1.weight` | 512 | +0.819115 | 0.052016 | 0.820765 | 18.5718 | +0.65552 | +1.22797 | 0 |
| 27 | `block1.ln1.bias` | 512 | -0.010963 | 0.072671 | 0.073493 | 1.6630 | -0.26142 | +0.34185 | 0 |
| 28 | `block1.mlp1.weight` | 1,048,576 | -0.000233 | 0.037033 | 0.037033 | 37.9221 | -0.18741 | +0.18942 | 0 |
| 29 | `block1.mlp1.bias` | 2,048 | -0.033970 | 0.008795 | 0.035090 | 1.5880 | -0.06709 | +0.02212 | 0 |
| 30 | `block1.mlp2.weight` | 1,048,576 | -0.000006 | 0.030524 | 0.030524 | 31.2570 | -0.21411 | +0.17182 | 0 |
| 31 | `block1.mlp2.bias` | 512 | +0.000037 | 0.019525 | 0.019525 | 0.4418 | -0.16088 | +0.08820 | 0 |
| 32 | `block1.ln2.weight` | 512 | +1.070917 | 0.117431 | 1.077336 | 24.3773 | +0.06902 | +1.28676 | 0 |
| 33 | `block1.ln2.bias` | 512 | -0.010470 | 0.112728 | 0.113213 | 2.5617 | -0.27046 | +0.26328 | 0 |
| 34 | `block2.mhsa.q_proj.weight` | 262,144 | -0.000038 | 0.034832 | 0.034832 | 17.8340 | -0.17208 | +0.17545 | 0 |
| 35 | `block2.mhsa.q_proj.bias` | 512 | -0.000270 | 0.047993 | 0.047994 | 1.0860 | -0.13471 | +0.13827 | 0 |
| 36 | `block2.mhsa.k_proj.weight` | 262,144 | +0.000011 | 0.033026 | 0.033026 | 16.9093 | -0.43929 | +0.46287 | 0 |
| 37 | `block2.mhsa.k_proj.bias` | 512 | -0.000029 | 0.001254 | 0.001254 | 0.0284 | -0.01118 | +0.00752 | 0 |
| 38 | `block2.mhsa.v_proj.weight` | 262,144 | -0.000026 | 0.031299 | 0.031299 | 16.0251 | -0.14829 | +0.14875 | 0 |
| 39 | `block2.mhsa.v_proj.bias` | 512 | -0.000748 | 0.010026 | 0.010054 | 0.2275 | -0.03372 | +0.02459 | 0 |
| 40 | `block2.mhsa.out_proj.weight` | 262,144 | +0.000012 | 0.029082 | 0.029082 | 14.8900 | -0.17165 | +0.17820 | 0 |
| 41 | `block2.mhsa.out_proj.bias` | 512 | +0.000037 | 0.036084 | 0.036084 | 0.8165 | -0.12370 | +0.23124 | 0 |
| 42 | `block2.ln1.weight` | 512 | +0.945083 | 0.050936 | 0.946455 | 21.4158 | +0.73524 | +1.38441 | 0 |
| 43 | `block2.ln1.bias` | 512 | -0.010440 | 0.066997 | 0.067805 | 1.5343 | -0.22892 | +0.41402 | 0 |
| 44 | `block2.mlp1.weight` | 1,048,576 | -0.000168 | 0.037030 | 0.037030 | 37.9191 | -0.17389 | +0.19520 | 0 |
| 45 | `block2.mlp1.bias` | 2,048 | -0.036763 | 0.009626 | 0.038002 | 1.7198 | -0.07123 | +0.01181 | 0 |
| 46 | `block2.mlp2.weight` | 1,048,576 | +0.000010 | 0.033426 | 0.033426 | 34.2282 | -0.29852 | +0.17617 | 0 |
| 47 | `block2.mlp2.bias` | 512 | +0.000121 | 0.025238 | 0.025238 | 0.5711 | -0.23020 | +0.27067 | 0 |
| 48 | `block2.ln2.weight` | 512 | +1.107932 | 0.085893 | 1.111256 | 25.1449 | +0.10136 | +1.26451 | 0 |
| 49 | `block2.ln2.bias` | 512 | -0.009599 | 0.122065 | 0.122441 | 2.7705 | -0.32131 | +0.27508 | 0 |
| 50 | `block3.mhsa.q_proj.weight` | 262,144 | +0.000000 | 0.033985 | 0.033985 | 17.4001 | -0.16693 | +0.19612 | 0 |
| 51 | `block3.mhsa.q_proj.bias` | 512 | +0.002700 | 0.050539 | 0.050611 | 1.1452 | -0.13849 | +0.12724 | 0 |
| 52 | `block3.mhsa.k_proj.weight` | 262,144 | -0.000007 | 0.032944 | 0.032944 | 16.8674 | -0.38217 | +0.43051 | 0 |
| 53 | `block3.mhsa.k_proj.bias` | 512 | -0.000019 | 0.000935 | 0.000935 | 0.0212 | -0.00321 | +0.00402 | 0 |
| 54 | `block3.mhsa.v_proj.weight` | 262,144 | -0.000050 | 0.033454 | 0.033454 | 17.1283 | -0.17131 | +0.16429 | 0 |
| 55 | `block3.mhsa.v_proj.bias` | 512 | +0.000035 | 0.009498 | 0.009498 | 0.2149 | -0.02804 | +0.02983 | 0 |
| 56 | `block3.mhsa.out_proj.weight` | 262,144 | +0.000004 | 0.031022 | 0.031022 | 15.8831 | -0.27182 | +0.22811 | 0 |
| 57 | `block3.mhsa.out_proj.bias` | 512 | +0.000199 | 0.036109 | 0.036110 | 0.8171 | -0.07229 | +0.32331 | 0 |
| 58 | `block3.ln1.weight` | 512 | +0.969417 | 0.048636 | 0.970636 | 21.9630 | +0.73360 | +1.30924 | 0 |
| 59 | `block3.ln1.bias` | 512 | -0.006767 | 0.060592 | 0.060969 | 1.3796 | -0.18276 | +0.34910 | 0 |
| 60 | `block3.mlp1.weight` | 1,048,576 | -0.000109 | 0.037092 | 0.037092 | 37.9826 | -0.18490 | +0.18604 | 0 |
| 61 | `block3.mlp1.bias` | 2,048 | -0.036616 | 0.009509 | 0.037830 | 1.7120 | -0.07180 | +0.01502 | 0 |
| 62 | `block3.mlp2.weight` | 1,048,576 | -0.000019 | 0.035102 | 0.035102 | 35.9446 | -0.29118 | +0.22717 | 0 |
| 63 | `block3.mlp2.bias` | 512 | +0.000127 | 0.033245 | 0.033245 | 0.7522 | -0.16601 | +0.45308 | 0 |
| 64 | `block3.ln2.weight` | 512 | +1.128358 | 0.066092 | 1.130292 | 25.5756 | +0.15322 | +1.28225 | 0 |
| 65 | `block3.ln2.bias` | 512 | -0.004613 | 0.118234 | 0.118324 | 2.6774 | -0.28193 | +0.25498 | 0 |
| 66 | `block4.mhsa.q_proj.weight` | 262,144 | +0.000050 | 0.032618 | 0.032618 | 16.7006 | -0.15763 | +0.13964 | 0 |
| 67 | `block4.mhsa.q_proj.bias` | 512 | -0.004008 | 0.050495 | 0.050654 | 1.1462 | -0.12910 | +0.12342 | 0 |
| 68 | `block4.mhsa.k_proj.weight` | 262,144 | +0.000019 | 0.031907 | 0.031907 | 16.3363 | -0.27702 | +0.24905 | 0 |
| 69 | `block4.mhsa.k_proj.bias` | 512 | -0.000003 | 0.000579 | 0.000579 | 0.0131 | -0.00253 | +0.00229 | 0 |
| 70 | `block4.mhsa.v_proj.weight` | 262,144 | -0.000016 | 0.032153 | 0.032153 | 16.4625 | -0.18887 | +0.22657 | 0 |
| 71 | `block4.mhsa.v_proj.bias` | 512 | +0.000478 | 0.008985 | 0.008998 | 0.2036 | -0.02871 | +0.02936 | 0 |
| 72 | `block4.mhsa.out_proj.weight` | 262,144 | +0.000004 | 0.029837 | 0.029837 | 15.2765 | -0.21018 | +0.20290 | 0 |
| 73 | `block4.mhsa.out_proj.bias` | 512 | +0.000340 | 0.033707 | 0.033709 | 0.7627 | -0.10508 | +0.34315 | 0 |
| 74 | `block4.ln1.weight` | 512 | +0.927022 | 0.046082 | 0.928167 | 21.0020 | +0.72744 | +1.16002 | 0 |
| 75 | `block4.ln1.bias` | 512 | -0.004180 | 0.063336 | 0.063474 | 1.4362 | -0.18782 | +0.23365 | 0 |
| 76 | `block4.mlp1.weight` | 1,048,576 | -0.000052 | 0.037502 | 0.037502 | 38.4016 | -0.20055 | +0.19574 | 0 |
| 77 | `block4.mlp1.bias` | 2,048 | -0.036007 | 0.011378 | 0.037762 | 1.7089 | -0.08837 | +0.00346 | 0 |
| 78 | `block4.mlp2.weight` | 1,048,576 | -0.000005 | 0.036119 | 0.036119 | 36.9856 | -0.41075 | +0.39647 | 0 |
| 79 | `block4.mlp2.bias` | 512 | +0.000129 | 0.034921 | 0.034922 | 0.7902 | -0.10372 | +0.46259 | 0 |
| 80 | `block4.ln2.weight` | 512 | +1.155005 | 0.056804 | 1.156401 | 26.1664 | +0.26761 | +1.28843 | 0 |
| 81 | `block4.ln2.bias` | 512 | -0.001886 | 0.118302 | 0.118317 | 2.6772 | -0.25797 | +0.25670 | 0 |
| 82 | `block5.mhsa.q_proj.weight` | 262,144 | +0.000012 | 0.033316 | 0.033316 | 17.0580 | -0.15589 | +0.15171 | 0 |
| 83 | `block5.mhsa.q_proj.bias` | 512 | +0.002851 | 0.049654 | 0.049736 | 1.1254 | -0.15958 | +0.16005 | 0 |
| 84 | `block5.mhsa.k_proj.weight` | 262,144 | -0.000012 | 0.032730 | 0.032730 | 16.7576 | -0.32032 | +0.29413 | 0 |
| 85 | `block5.mhsa.k_proj.bias` | 512 | -0.000059 | 0.000996 | 0.000997 | 0.0226 | -0.00337 | +0.00483 | 0 |
| 86 | `block5.mhsa.v_proj.weight` | 262,144 | -0.000006 | 0.034755 | 0.034755 | 17.7945 | -0.17029 | +0.19413 | 0 |
| 87 | `block5.mhsa.v_proj.bias` | 512 | -0.000480 | 0.010184 | 0.010196 | 0.2307 | -0.04324 | +0.02779 | 0 |
| 88 | `block5.mhsa.out_proj.weight` | 262,144 | -0.000001 | 0.032621 | 0.032621 | 16.7021 | -0.41926 | +0.46593 | 0 |
| 89 | `block5.mhsa.out_proj.bias` | 512 | +0.000110 | 0.031638 | 0.031638 | 0.7159 | -0.10095 | +0.30733 | 0 |
| 90 | `block5.ln1.weight` | 512 | +0.967485 | 0.050235 | 0.968789 | 21.9212 | +0.77973 | +1.25880 | 0 |
| 91 | `block5.ln1.bias` | 512 | -0.001402 | 0.054586 | 0.054604 | 1.2356 | -0.14442 | +0.22168 | 0 |
| 92 | `block5.mlp1.weight` | 1,048,576 | +0.000054 | 0.037447 | 0.037447 | 38.3460 | -0.19130 | +0.17443 | 0 |
| 93 | `block5.mlp1.bias` | 2,048 | -0.034139 | 0.017155 | 0.038207 | 1.7291 | -0.13914 | +0.06512 | 0 |
| 94 | `block5.mlp2.weight` | 1,048,576 | +0.000008 | 0.035374 | 0.035374 | 36.2233 | -0.48439 | +0.31489 | 0 |
| 95 | `block5.mlp2.bias` | 512 | +0.000372 | 0.030810 | 0.030812 | 0.6972 | -0.07398 | +0.20304 | 0 |
| 96 | `block5.ln2.weight` | 512 | +1.100234 | 0.036383 | 1.100835 | 24.9091 | +0.95306 | +1.27190 | 0 |
| 97 | `block5.ln2.bias` | 512 | -0.002480 | 0.095731 | 0.095763 | 2.1669 | -0.18431 | +0.19353 | 0 |
| 98 | `final_ln.weight` | 512 | +2.226899 | 0.146221 | 2.231695 | 50.4975 | +1.61671 | +3.08094 | 0 |
| 99 | `final_ln.bias` | 512 | +0.008573 | 0.091035 | 0.091437 | 2.0690 | -0.29729 | +0.34666 | 0 |

### D. Full 100-Tensor AdamW Moment State (`t = 12,000`)

| # | Tensor | `m` RMS | `v` Mean | `v` Max | # | Tensor | `m` RMS | `v` Mean | `v` Max |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| 0 | `token_embed.weight` | 5.205e-05 | 5.269e-08 | 4.240e-04 | 50 | `block3.mhsa.q_proj.weight` | 2.279e-05 | 1.055e-08 | 5.496e-06 |
| 1 | `pos_embed.weight` | 1.065e-04 | 2.256e-07 | 1.277e-05 | 51 | `block3.mhsa.q_proj.bias` | 2.356e-05 | 1.185e-08 | 6.211e-08 |
| 2 | `block0.mhsa.q_proj.weight` | 1.966e-05 | 6.868e-09 | 5.484e-06 | 52 | `block3.mhsa.k_proj.weight` | 2.143e-05 | 8.934e-09 | 1.479e-06 |
| 3 | `block0.mhsa.q_proj.bias` | 1.237e-05 | 3.530e-09 | 6.657e-08 | 53 | `block3.mhsa.k_proj.bias` | 1.279e-11 | 1.903e-21 | 1.277e-20 |
| 4 | `block0.mhsa.k_proj.weight` | 1.099e-05 | 2.382e-09 | 7.639e-07 | 54 | `block3.mhsa.v_proj.weight` | 5.194e-05 | 5.531e-08 | 2.562e-05 |
| 5 | `block0.mhsa.k_proj.bias` | 1.065e-11 | 2.604e-21 | 4.844e-20 | 55 | `block3.mhsa.v_proj.bias` | 7.714e-05 | 1.068e-07 | 2.710e-07 |
| 6 | `block0.mhsa.v_proj.weight` | 5.598e-05 | 6.728e-08 | 4.109e-05 | 56 | `block3.mhsa.out_proj.weight` | 3.545e-05 | 2.459e-08 | 2.664e-07 |
| 7 | `block0.mhsa.v_proj.bias` | 4.637e-04 | 3.969e-06 | 7.373e-05 | 57 | `block3.mhsa.out_proj.bias` | 9.222e-05 | 1.507e-07 | 3.143e-07 |
| 8 | `block0.mhsa.out_proj.weight` | 6.714e-05 | 8.642e-08 | 2.255e-05 | 58 | `block3.ln1.weight` | 6.519e-05 | 7.241e-08 | 6.019e-06 |
| 9 | `block0.mhsa.out_proj.bias` | 1.988e-03 | 6.814e-05 | 5.436e-04 | 59 | `block3.ln1.bias` | 8.053e-05 | 1.328e-07 | 3.983e-07 |
| 10 | `block0.ln1.weight` | 8.982e-05 | 1.861e-07 | 4.083e-06 | 60 | `block3.mlp1.weight` | 2.520e-05 | 1.214e-08 | 9.041e-06 |
| 11 | `block0.ln1.bias` | 2.740e-04 | 1.389e-06 | 6.315e-06 | 61 | `block3.mlp1.bias` | 2.377e-05 | 1.064e-08 | 2.077e-07 |
| 12 | `block0.mlp1.weight` | 4.216e-05 | 3.181e-08 | 2.090e-05 | 62 | `block3.mlp2.weight` | 1.846e-05 | 6.564e-09 | 1.198e-06 |
| 13 | `block0.mlp1.bias` | 4.030e-05 | 2.768e-08 | 6.385e-07 | 63 | `block3.mlp2.bias` | 8.354e-05 | 1.264e-07 | 2.464e-07 |
| 14 | `block0.mlp2.weight` | 5.217e-05 | 5.358e-08 | 8.443e-05 | 64 | `block3.ln2.weight` | 4.107e-05 | 3.137e-08 | 9.017e-07 |
| 15 | `block0.mlp2.bias` | 1.378e-04 | 3.707e-07 | 8.750e-07 | 65 | `block3.ln2.bias` | 3.984e-05 | 3.871e-08 | 6.839e-08 |
| 16 | `block0.ln2.weight` | 1.286e-04 | 2.812e-07 | 2.495e-05 | 66 | `block4.mhsa.q_proj.weight` | 1.693e-05 | 5.535e-09 | 1.401e-06 |
| 17 | `block0.ln2.bias` | 1.145e-04 | 2.171e-07 | 9.301e-07 | 67 | `block4.mhsa.q_proj.bias` | 1.970e-05 | 6.936e-09 | 3.158e-08 |
| 18 | `block1.mhsa.q_proj.weight` | 1.722e-05 | 5.393e-09 | 8.539e-06 | 68 | `block4.mhsa.k_proj.weight` | 1.630e-05 | 5.188e-09 | 3.691e-07 |
| 19 | `block1.mhsa.q_proj.bias` | 1.703e-05 | 5.277e-09 | 4.784e-08 | 69 | `block4.mhsa.k_proj.bias` | 7.109e-12 | 1.047e-21 | 9.486e-21 |
| 20 | `block1.mhsa.k_proj.weight` | 1.772e-05 | 5.696e-09 | 3.123e-06 | 70 | `block4.mhsa.v_proj.weight` | 3.234e-05 | 2.237e-08 | 1.485e-05 |
| 21 | `block1.mhsa.k_proj.bias` | 9.517e-12 | 2.034e-21 | 3.147e-20 | 71 | `block4.mhsa.v_proj.bias` | 5.480e-05 | 6.855e-08 | 1.997e-07 |
| 22 | `block1.mhsa.v_proj.weight` | 8.158e-05 | 1.143e-07 | 9.840e-05 | 72 | `block4.mhsa.out_proj.weight` | 2.536e-05 | 1.232e-08 | 2.606e-07 |
| 23 | `block1.mhsa.v_proj.bias` | 9.873e-05 | 1.374e-07 | 9.422e-07 | 73 | `block4.mhsa.out_proj.bias` | 7.886e-05 | 1.083e-07 | 2.324e-07 |
| 24 | `block1.mhsa.out_proj.weight` | 4.385e-05 | 3.718e-08 | 3.186e-06 | 74 | `block4.ln1.weight` | 4.383e-05 | 3.961e-08 | 1.874e-06 |
| 25 | `block1.mhsa.out_proj.bias` | 1.259e-04 | 3.135e-07 | 7.440e-07 | 75 | `block4.ln1.bias` | 5.672e-05 | 8.395e-08 | 2.204e-07 |
| 26 | `block1.ln1.weight` | 7.392e-05 | 8.758e-08 | 1.003e-05 | 76 | `block4.mlp1.weight` | 2.513e-05 | 1.200e-08 | 1.172e-05 |
| 27 | `block1.ln1.bias` | 1.217e-04 | 2.110e-07 | 4.834e-07 | 77 | `block4.mlp1.bias` | 2.346e-05 | 9.625e-09 | 4.708e-07 |
| 28 | `block1.mlp1.weight` | 2.071e-05 | 8.128e-09 | 8.259e-06 | 78 | `block4.mlp2.weight` | 1.893e-05 | 6.859e-09 | 4.500e-07 |
| 29 | `block1.mlp1.bias` | 2.548e-05 | 1.195e-08 | 2.123e-07 | 79 | `block4.mlp2.bias` | 7.326e-05 | 8.772e-08 | 2.025e-07 |
| 30 | `block1.mlp2.weight` | 1.927e-05 | 7.061e-09 | 2.635e-06 | 80 | `block4.ln2.weight` | 4.183e-05 | 3.313e-08 | 7.158e-07 |
| 31 | `block1.mlp2.bias` | 1.216e-04 | 2.816e-07 | 6.129e-07 | 81 | `block4.ln2.bias` | 4.571e-05 | 3.777e-08 | 7.700e-08 |
| 32 | `block1.ln2.weight` | 3.683e-05 | 2.907e-08 | 1.636e-06 | 82 | `block5.mhsa.q_proj.weight` | 1.777e-05 | 6.100e-09 | 8.896e-07 |
| 33 | `block1.ln2.bias` | 5.624e-05 | 4.917e-08 | 9.903e-08 | 83 | `block5.mhsa.q_proj.bias` | 1.950e-05 | 6.962e-09 | 4.250e-08 |
| 34 | `block2.mhsa.q_proj.weight` | 1.859e-05 | 7.476e-09 | 4.308e-06 | 84 | `block5.mhsa.k_proj.weight` | 1.790e-05 | 6.238e-09 | 3.660e-07 |
| 35 | `block2.mhsa.q_proj.bias` | 2.007e-05 | 8.173e-09 | 3.380e-08 | 85 | `block5.mhsa.k_proj.bias` | 8.084e-12 | 1.141e-21 | 8.051e-21 |
| 36 | `block2.mhsa.k_proj.weight` | 1.811e-05 | 6.265e-09 | 5.188e-07 | 86 | `block5.mhsa.v_proj.weight` | 2.808e-05 | 1.559e-08 | 6.798e-06 |
| 37 | `block2.mhsa.k_proj.bias` | 1.167e-11 | 1.865e-21 | 1.830e-20 | 87 | `block5.mhsa.v_proj.bias` | 5.060e-05 | 4.996e-08 | 1.411e-07 |
| 38 | `block2.mhsa.v_proj.weight` | 7.158e-05 | 1.041e-07 | 6.460e-05 | 88 | `block5.mhsa.out_proj.weight` | 2.518e-05 | 1.198e-08 | 7.910e-08 |
| 39 | `block2.mhsa.v_proj.bias` | 8.907e-05 | 1.500e-07 | 6.036e-07 | 89 | `block5.mhsa.out_proj.bias` | 6.141e-05 | 6.756e-08 | 1.338e-07 |
| 40 | `block2.mhsa.out_proj.weight` | 4.218e-05 | 3.424e-08 | 1.846e-06 | 90 | `block5.ln1.weight` | 4.955e-05 | 4.276e-08 | 1.609e-06 |
| 41 | `block2.mhsa.out_proj.bias` | 1.094e-04 | 2.318e-07 | 4.808e-07 | 91 | `block5.ln1.bias` | 7.201e-05 | 8.814e-08 | 2.065e-07 |
| 42 | `block2.ln1.weight` | 6.498e-05 | 7.982e-08 | 5.526e-06 | 92 | `block5.mlp1.weight` | 2.803e-05 | 1.475e-08 | 1.015e-05 |
| 43 | `block2.ln1.bias` | 9.850e-05 | 1.925e-07 | 4.812e-07 | 93 | `block5.mlp1.bias` | 2.385e-05 | 1.244e-08 | 1.539e-06 |
| 44 | `block2.mlp1.weight` | 2.498e-05 | 1.226e-08 | 3.954e-05 | 94 | `block5.mlp2.weight` | 2.629e-05 | 1.286e-08 | 6.616e-06 |
| 45 | `block2.mlp1.bias` | 2.570e-05 | 1.335e-08 | 5.746e-07 | 95 | `block5.mlp2.bias` | 5.961e-05 | 8.662e-08 | 9.651e-07 |
| 46 | `block2.mlp2.weight` | 1.989e-05 | 7.585e-09 | 4.370e-06 | 96 | `block5.ln2.weight` | 7.501e-05 | 1.112e-07 | 3.534e-06 |
| 47 | `block2.mlp2.bias` | 1.061e-04 | 2.028e-07 | 4.771e-07 | 97 | `block5.ln2.bias` | 5.635e-05 | 9.657e-08 | 1.384e-06 |
| 48 | `block2.ln2.weight` | 4.617e-05 | 3.554e-08 | 2.074e-06 | 98 | `final_ln.weight` | 1.855e-04 | 1.383e-07 | 4.897e-06 |
| 49 | `block2.ln2.bias` | 4.439e-05 | 5.261e-08 | 9.709e-08 | 99 | `final_ln.bias` | 6.285e-05 | 9.141e-08 | 1.188e-06 |

---

## 6. Usage Quick Reference (Final Build)

```bash
# Full build (cuda_engine, train_loop, preprocess)
./build.sh

# Overfit sanity check (D=512, H=8, L=6, S=256, B=8, 300 steps; preserves model_ckpt.bin)
./build/cuda_engine --overfit-test

# Full training run (12,000 optimizer steps x 8,192 tokens/step, saves SMT2 v2 checkpoints every 500 steps)
./build/cuda_engine --train

# Resume an SMT2 v2 checkpoint
./build/cuda_engine --train --resume

# Interactive chat (auto-inspects SMT2 checkpoint dimensions, omits trailing <eos>)
./build/cuda_engine --chat
```
