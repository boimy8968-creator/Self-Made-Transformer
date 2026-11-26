#include "../training/clip_grad.h"
#include <cuda_runtime.h>
#include <cmath>
#include <iostream>

__global__ void sum_squares_kernel(const float* __restrict__ grad, float* __restrict__ partial_sums, int size) {
    extern __shared__ float sdata[];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = 0.0f;
    if (i < size) {
        float g = grad[i];
        sum = g * g;
    }
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

__global__ void scale_gradients_kernel(float* __restrict__ grad, float scale, int size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) {
        grad[i] *= scale;
    }
}

namespace {
struct ClipWorkspace {
    float* d_partial = nullptr;
    size_t capacity = 0;
    std::vector<float> h_partial;

    ~ClipWorkspace() {
        if (d_partial) cudaFree(d_partial);
    }

    void ensure(size_t needed_blocks) {
        if (needed_blocks > capacity) {
            if (d_partial) {
                cudaFree(d_partial);
                d_partial = nullptr;
            }
            cudaMalloc(&d_partial, needed_blocks * sizeof(float));
            capacity = needed_blocks;
        }
        if (h_partial.size() < needed_blocks) {
            h_partial.resize(needed_blocks);
        }
    }
};
} // namespace

void clip_grad_norm(const std::vector<std::shared_ptr<Tensor>>& parameters, float max_norm) {
    static ClipWorkspace ws;
    const int threads = 256;

    size_t total_blocks = 0;
    for (const auto& p : parameters) {
        if (!p->requires_grad || !p->grad || p->total_size <= 0) continue;
        total_blocks += static_cast<size_t>((p->total_size + threads - 1) / threads);
    }
    if (total_blocks == 0) return;

    ws.ensure(total_blocks);

    size_t offset = 0;
    for (const auto& p : parameters) {
        if (!p->requires_grad || !p->grad || p->total_size <= 0) continue;
        int size = p->total_size;
        int blocks = (size + threads - 1) / threads;
        sum_squares_kernel<<<blocks, threads, threads * sizeof(float)>>>(
            p->grad.get(), ws.d_partial + offset, size);
        offset += static_cast<size_t>(blocks);
    }

    cudaMemcpy(ws.h_partial.data(), ws.d_partial, total_blocks * sizeof(float), cudaMemcpyDeviceToHost);

    double total_sq_norm = 0.0;
    for (size_t i = 0; i < total_blocks; ++i) {
        total_sq_norm += static_cast<double>(ws.h_partial[i]);
    }

    float total_norm = static_cast<float>(std::sqrt(total_sq_norm));

    if (total_norm > max_norm) {
        float scale_factor = max_norm / (total_norm + 1e-6f);
        for (const auto& p : parameters) {
            if (!p->requires_grad || !p->grad || p->total_size <= 0) continue;
            int size = p->total_size;
            int blocks = (size + threads - 1) / threads;
            scale_gradients_kernel<<<blocks, threads>>>(p->grad.get(), scale_factor, size);
        }
    }
}
