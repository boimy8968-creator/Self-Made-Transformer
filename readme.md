# Self-Made-Transformer: Bare-Metal C++/CUDA GPT Engine

A from-scratch, zero-framework Transformer training and inference engine written in **pure C++17 and CUDA** (no PyTorch, no cuBLAS, no cuDNN). Built and benchmarked natively on Arch Linux for an **NVIDIA RTX 4060 Laptop GPU (`sm_89`)**.

* **Model Scale:** `23,240,704` unique parameters (`D=512, H=8, L=6, S=256, V=8,192`, weight-tied embeddings)
* **Convergence:** Trained for `12,000` steps (`98.3M` tokens on TinyStories) to **`1.64894` eval CE loss** (**`5.20144` perplexity**)
* **Kernel Performance:** Hand-written `64×64×16` shared-memory tiled FP32 BMM kernels hitting **\~1.98 TFLOPS** and **87.25% SM throughput** with **2.02% DRAM utilization**
* **Throughput:** **`32,064 tokens/sec`** batched forward evaluation (`63.87 ms` per `B=8, S=256` batch)

---

## Architecture & Systems Highlights

* **Custom Autograd Engine (`core/`):** Dynamic reverse-mode DAG using `std::shared_ptr<float>` with asynchronous `cudaFreeAsync` deleters, type-erased backward closures (`ClosurePtr`), and `std::weak_ptr` cycle-breaking to hold host RAM flat at **\~150 MB**.
* **Hand-Written CUDA Kernels (`layers/`):**
  * **Tiled BMM (`bmm.cu`):** `64×64×16` shared-memory tiling, `4×4` register blocking, `+1` shared-memory padding (bank-conflict free), and `float4` 128-bit vectorized loads for both forward and backward passes.
  * **Warp-Shuffle Reductions (`layernorm.cu`, `softmax.cu`, `loss.cu`):** Register-level `__shfl_down_sync` reductions for Pre-LN LayerNorm, Safe-Softmax, and Log-Sum-Exp Cross-Entropy.
  * **Zero-Copy `view()` (`permute.cu`):** Shares `data`/`grad` device pointers on contiguous reshapes, eliminating 24+ tensor allocations per forward/backward pass.
* **Linux Zero-Copy Data Pipeline (`data/`):** POSIX `mmap` over a `1.87 GB` pre-tokenized binary corpus (`468.4M` tokens) with `S+1` random-offset sampling, pinned host staging (`cudaMallocHost`), and async PCIe DMA transfers.
* **Training & Inference (`training/`, `inference/`):** Decoupled AdamW (`wd=0.1` on 2D tensors only), warmup + cosine LR schedule, `4×` gradient accumulation (`8,192` tokens/step), versioned `"SMT2"` atomic checkpoints, KV-Cache, and GPU Bitonic-Sort Top-$p$ sampling.

---

## NVIDIA Nsight Compute Profiling (RTX 4060, `sm_89`)

Profiled with `ncu` on the `23.24M` architecture (`B=8, S=256, D=512, H=8`):

| Operation (Kernel) | Matrix Shape $(B, M, N, K)$ | Duration | Effective Throughput | SM Compute % | DRAM BW % | DRAM Traffic |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Q/K/V / Out Proj** (`bmm_forward_transB`) | $(8, 256, 512, 512)$ | `560.06 µs` | **1,917 GFLOPS** | **84.06%** | `4.19%` | `5.25 MB` (`9.4 GB/s`) |
| **Attention $Q K^T$** (`bmm_forward_transB`) | $(64, 256, 256, 64)$ | `300.51 µs` | **1,787 GFLOPS** | **80.66%** | `15.50%` | `10.43 MB` (`34.7 GB/s`) |
| **Attention $P V$** (`bmm_forward`) | $(64, 256, 64, 256)$ | `283.65 µs` | **1,893 GFLOPS** | **83.35%** | `33.10%` | `21.01 MB` (`74.1 GB/s`) |
| **MLP Up-Proj** (`bmm_forward_transB`) | $(8, 256, 2048, 512)$ | `2.17 ms` | **1,979 GFLOPS** | **87.25%** | `2.02%` | `11.19 MB` (`5.2 GB/s`) |
| **MLP Down-Proj** (`bmm_forward_transB`) | $(8, 256, 512, 2048)$ | `2.21 ms` | **1,943 GFLOPS** | **85.08%** | `3.72%` | `21.01 MB` (`9.5 GB/s`) |
| **Safe-Softmax** (`softmax_forward`) | `16,384 × 256` | `221.92 µs` | — | `68.38%` | `33.39%` | — |
| **LayerNorm** (`layernorm_forward`) | `2,048 × 512` | `62.50 µs` | — | `64.47%` | `26.33%` | — |

---

## Convergence & Generation Results

| Stage | Params | Tokens Seen | Eval CE Loss | Perplexity | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Single-Batch Overfit Check** | `23.24M` | 1 batch × 300 steps | `9.069 → 0.00074` | `8683.8 → 1.0007` | End-to-end autograd verification |
| **Full Training (`step 12,000`)** | `23.24M` | `98.3M` | **`1.64894`** | **`5.20144`** | Evaluated over `409,600` random tokens (`32,064 tok/s`) |

**Sample `--chat` output (`T=0.8, top_p=0.9`):**

> **Prompt:** `Ben wanted to`\
> **Output:** `Ben wanted to show Lily his new toy. He took it from her and said, "Look, Lily, I have a new toy to play with!"`

---

## Key Engineering Post-Mortems

1. **Autograd Closure Reference Cycle (29.4 GB RAM Leak):** Capturing `std::shared_ptr<Tensor> out` by value inside `out->backward_closure` created an unbreakable cycle. Switching to `std::weak_ptr` and explicitly nullifying `backward_closure.ptr` + `parents.clear()` during the backward sweep flattened host RAM to `~150 MB`.
2. **BMM 2D Weight Stride VRAM Bleed:** Computing `b_stride_B = B_rows * B_cols` for 2D weights caused batches `1..B-1` to read and `atomicAdd` up to 4 MB past the buffer. Fixing `b_stride_B = 0` for 2D tensors restored clean gradient flow.
3. **Numerical Stability Armor:** Eliminated FP32 `NaN`s via Safe-Softmax row-max subtraction ($\exp(>88.7f)$), textbook Log-Sum-Exp NLL ($-\log(0)$), LayerNorm variance clamping ($\sqrt{-\delta}$), and $\frac{1}{B \cdot S}$ cross-entropy gradient averaging.

---

## Build & Run (Linux)

```bash
# Build cuda_engine, train_loop, and preprocess (GCC + nvcc sm_89)
./build.sh

# Single-batch overfit verification (preserves model_ckpt.bin)
./build/cuda_engine --overfit-test

# Train 23.24M model (12,000 steps, saves SMT2 v2 checkpoints)
./build/cuda_engine --train

# Interactive chat
./build/cuda_engine --chat
```