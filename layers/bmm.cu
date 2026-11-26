#include "../layers/bmm.h"
#include <cuda_runtime.h>
#include <stdexcept>

#define BM 64
#define BN 64
#define BK 16
#define TM 4
#define TN 4

// ==========================================
// 1. GPU Worker: BMM Forward (Normal)
// ==========================================
__global__ void bmm_forward_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int batch_stride_A, int batch_stride_B, int batch_stride_C) 
{
    int batch_idx = blockIdx.z;
    const float* batch_A = A + batch_idx * batch_stride_A;
    const float* batch_B = B + batch_idx * batch_stride_B;
    float* batch_C = C + batch_idx * batch_stride_C;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;

    __shared__ float s_A[BM * BK];
    __shared__ float s_B[BK * BN];

    float r_C[TM][TN] = {0.0f};
    float r_A[TM];
    float r_B[TN];

    int load_a_row = tid / 4;
    int load_a_col = (tid % 4) * 4;
    int load_b_row = tid / 16;
    int load_b_col = (tid % 16) * 4;

    int num_tiles = K / BK;

    for (int t = 0; t < num_tiles; ++t) {
        int global_a_row = by * BM + load_a_row;
        int global_a_col = t * BK + load_a_col;
        
        if (global_a_row < M && global_a_col < K) {
            float4 vec_A = reinterpret_cast<const float4*>(&batch_A[global_a_row * K + global_a_col])[0];
            s_A[load_a_row * BK + load_a_col + 0] = vec_A.x;
            s_A[load_a_row * BK + load_a_col + 1] = vec_A.y;
            s_A[load_a_row * BK + load_a_col + 2] = vec_A.z;
            s_A[load_a_row * BK + load_a_col + 3] = vec_A.w;
        } else {
            s_A[load_a_row * BK + load_a_col + 0] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 1] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 2] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 3] = 0.0f;
        }

        int global_b_row = t * BK + load_b_row;
        int global_b_col = bx * BN + load_b_col;

        if (global_b_row < K && global_b_col < N) {
            float4 vec_B = reinterpret_cast<const float4*>(&batch_B[global_b_row * N + global_b_col])[0];
            s_B[load_b_row * BN + load_b_col + 0] = vec_B.x;
            s_B[load_b_row * BN + load_b_col + 1] = vec_B.y;
            s_B[load_b_row * BN + load_b_col + 2] = vec_B.z;
            s_B[load_b_row * BN + load_b_col + 3] = vec_B.w;
        } else {
            s_B[load_b_row * BN + load_b_col + 0] = 0.0f;
            s_B[load_b_row * BN + load_b_col + 1] = 0.0f;
            s_B[load_b_row * BN + load_b_col + 2] = 0.0f;
            s_B[load_b_row * BN + load_b_col + 3] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) r_A[i] = s_A[(ty * TM + i) * BK + k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) r_B[j] = s_B[k * BN + (tx * TN + j)];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    r_C[i][j] += r_A[i] * r_B[j];
                }
            }
        }
        __syncthreads();
    }

    int thread_row = by * BM + ty * TM;
    int thread_col = bx * BN + tx * TN;

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int out_row = thread_row + i;
            int out_col = thread_col + j;
            if (out_row < M && out_col < N) {
                batch_C[out_row * N + out_col] = r_C[i][j];
            }
        }
    }
}


// ==========================================
// 2. GPU Worker: BMM Forward (Transposed B)
// ==========================================
__global__ void bmm_forward_transB_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int batch_stride_A, int batch_stride_B, int batch_stride_C) 
{
    // C = A * B^T
    // A: [M, K], B: [N, K]
    
    int batch_idx = blockIdx.z;
    const float* batch_A = A + batch_idx * batch_stride_A;
    const float* batch_B = B + batch_idx * batch_stride_B; // B is physically N x K
    float* batch_C = C + batch_idx * batch_stride_C;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;

    __shared__ float s_A[BM * BK];
    __shared__ float s_B[BK * BN]; // We will transpose it into shared memory

    float r_C[TM][TN] = {0.0f};
    float r_A[TM];
    float r_B[TN];

    int load_a_row = tid / 4;
    int load_a_col = (tid % 4) * 4;
    int load_b_row = tid / 4; // Read rows of B (which are N dims)
    int load_b_col = (tid % 4) * 4;

    int num_tiles = K / BK;

    for (int t = 0; t < num_tiles; ++t) {
        // Load A
        int global_a_row = by * BM + load_a_row;
        int global_a_col = t * BK + load_a_col;
        
        if (global_a_row < M && global_a_col < K) {
            float4 vec_A = reinterpret_cast<const float4*>(&batch_A[global_a_row * K + global_a_col])[0];
            s_A[load_a_row * BK + load_a_col + 0] = vec_A.x;
            s_A[load_a_row * BK + load_a_col + 1] = vec_A.y;
            s_A[load_a_row * BK + load_a_col + 2] = vec_A.z;
            s_A[load_a_row * BK + load_a_col + 3] = vec_A.w;
        } else {
            s_A[load_a_row * BK + load_a_col + 0] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 1] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 2] = 0.0f;
            s_A[load_a_row * BK + load_a_col + 3] = 0.0f;
        }

        // Load B^T (Read B which is N x K, write to s_B which expects K x BN)
        int global_b_row = bx * BN + load_b_row; // Row in B corresponds to column in C (N dimension)
        int global_b_col = t * BK + load_b_col;  // Col in B corresponds to inner dimension K
        
        if (global_b_row < N && global_b_col < K) {
            float4 vec_B = reinterpret_cast<const float4*>(&batch_B[global_b_row * K + global_b_col])[0];
            // Write transposed into s_B
            s_B[(load_b_col + 0) * BN + load_b_row] = vec_B.x;
            s_B[(load_b_col + 1) * BN + load_b_row] = vec_B.y;
            s_B[(load_b_col + 2) * BN + load_b_row] = vec_B.z;
            s_B[(load_b_col + 3) * BN + load_b_row] = vec_B.w;
        } else {
            s_B[(load_b_col + 0) * BN + load_b_row] = 0.0f;
            s_B[(load_b_col + 1) * BN + load_b_row] = 0.0f;
            s_B[(load_b_col + 2) * BN + load_b_row] = 0.0f;
            s_B[(load_b_col + 3) * BN + load_b_row] = 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) r_A[i] = s_A[(ty * TM + i) * BK + k];
            #pragma unroll
            for (int j = 0; j < TN; ++j) r_B[j] = s_B[k * BN + (tx * TN + j)];

            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    r_C[i][j] += r_A[i] * r_B[j];
                }
            }
        }
        __syncthreads();
    }

    int thread_row = by * BM + ty * TM;
    int thread_col = bx * BN + tx * TN;

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int out_row = thread_row + i;
            int out_col = thread_col + j;
            if (out_row < M && out_col < N) {
                batch_C[out_row * N + out_col] = r_C[i][j];
            }
        }
    }
}

// ==========================================
// 2B. GPU Workers: Tiled BMM Backward
// ==========================================
__global__ void bmm_backward_A_kernel(
    float* __restrict__ dA, const float* __restrict__ dC, const float* __restrict__ B,
    int M, int N, int K, int b_stride_A, int b_stride_B, int b_stride_C, bool transB)
{
    int batch_idx = blockIdx.z;
    float* batch_dA = dA + batch_idx * b_stride_A;
    const float* batch_dC = dC + batch_idx * b_stride_C;
    const float* batch_B = B + batch_idx * b_stride_B;

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;

    __shared__ float s_L[BM][BK + 1];
    __shared__ float s_R[BK][BN + 1];

    float r_out[TM][TN] = {0.0f};
    float r_L[TM];
    float r_R[TN];

    int num_tiles = (N + BK - 1) / BK;
    for (int t = 0; t < num_tiles; ++t) {
        // Load dC tile [BM, BK] -> s_L[64][16]
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int lr = step * 16 + (tid / 16);
            int lc = tid % 16;
            int gm = by * BM + lr;
            int gn = t * BK + lc;
            s_L[lr][lc] = (gm < M && gn < N) ? batch_dC[gm * N + gn] : 0.0f;
        }

        // Load B tile [BK, BN] -> s_R[16][64] (inner N, outer K)
        if (transB) {
            // B is [N, K]: coalesced along K
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int rr = step * 4 + (tid / 64);
                int rc = tid % 64;
                int gn = t * BK + rr;
                int gk = bx * BN + rc;
                s_R[rr][rc] = (gn < N && gk < K) ? batch_B[gn * K + gk] : 0.0f;
            }
        } else {
            // B is [K, N]: coalesced along N, transpose into s_R[n_local][k_local]
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int gk_local = step * 16 + (tid / 16);
                int gn_local = tid % 16;
                int gk = bx * BN + gk_local;
                int gn = t * BK + gn_local;
                s_R[gn_local][gk_local] = (gk < K && gn < N) ? batch_B[gk * N + gn] : 0.0f;
            }
        }

        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) r_L[i] = s_L[ty * TM + i][p];
            #pragma unroll
            for (int j = 0; j < TN; ++j) r_R[j] = s_R[p][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    r_out[i][j] += r_L[i] * r_R[j];
                }
            }
        }
        __syncthreads();
    }

    int base_row = by * BM + ty * TM;
    int base_col = bx * BN + tx * TN;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int out_row = base_row + i;
        if (out_row < M) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int out_col = base_col + j;
                if (out_col < K) {
                    batch_dA[out_row * K + out_col] += r_out[i][j];
                }
            }
        }
    }
}

__global__ void bmm_backward_B_kernel(
    float* __restrict__ dB, const float* __restrict__ A, const float* __restrict__ dC,
    int M, int N, int K, int b_stride_A, int b_stride_B, int b_stride_C, bool transB)
{
    // Computes dB[limit1, limit2] += L^T[limit1, M] @ R[M, limit2]
    int batch_idx = blockIdx.z;
    float* batch_dB = dB + batch_idx * b_stride_B;
    const float* batch_A = A + batch_idx * b_stride_A;
    const float* batch_dC = dC + batch_idx * b_stride_C;

    int limit1 = transB ? N : K;
    int limit2 = transB ? K : N;
    const float* L_mat = transB ? batch_dC : batch_A; // [M, limit1]
    const float* R_mat = transB ? batch_A : batch_dC; // [M, limit2]

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * blockDim.x + tx;

    __shared__ float s_L[BM][BK + 1];
    __shared__ float s_R[BK][BN + 1];

    float r_out[TM][TN] = {0.0f};
    float r_L[TM];
    float r_R[TN];

    int num_tiles = (M + BK - 1) / BK;
    for (int t = 0; t < num_tiles; ++t) {
        // Load L_mat^T tile [BM, BK] (coalesced along limit1)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int l_col = tid % 64;
            int l_row = step * 4 + (tid / 64);
            int gm = t * BK + l_row;
            int g1 = by * BM + l_col;
            s_L[l_col][l_row] = (gm < M && g1 < limit1) ? L_mat[gm * limit1 + g1] : 0.0f;
        }

        // Load R_mat tile [BK, BN] (coalesced along limit2)
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int r_row = step * 4 + (tid / 64);
            int r_col = tid % 64;
            int gm = t * BK + r_row;
            int g2 = bx * BN + r_col;
            s_R[r_row][r_col] = (gm < M && g2 < limit2) ? R_mat[gm * limit2 + g2] : 0.0f;
        }

        __syncthreads();

        #pragma unroll
        for (int p = 0; p < BK; ++p) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) r_L[i] = s_L[ty * TM + i][p];
            #pragma unroll
            for (int j = 0; j < TN; ++j) r_R[j] = s_R[p][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    r_out[i][j] += r_L[i] * r_R[j];
                }
            }
        }
        __syncthreads();
    }

    int base_row = by * BM + ty * TM;
    int base_col = bx * BN + tx * TN;
    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int out_row = base_row + i;
        if (out_row < limit1) {
            #pragma unroll
            for (int j = 0; j < TN; ++j) {
                int out_col = base_col + j;
                if (out_col < limit2) {
                    atomicAdd(&batch_dB[out_row * limit2 + out_col], r_out[i][j]);
                }
            }
        }
    }
}

// ==========================================
// 1. GPU Worker: BMM Forward (Scalar Fallback for Edge Cases)
// ==========================================
__global__ void bmm_forward_scalar_kernel(
    const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C,
    int M, int N, int K, int batch_stride_A, int batch_stride_B, int batch_stride_C, bool transB) 
{
    int batch_idx = blockIdx.z;
    const float* batch_A = A + batch_idx * batch_stride_A;
    const float* batch_B = B + batch_idx * batch_stride_B;
    float* batch_C = C + batch_idx * batch_stride_C;

    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;

    if (row < M && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float a_val = batch_A[row * K + k];
            float b_val = transB ? batch_B[col * K + k] : batch_B[k * N + col];
            sum += a_val * b_val;
        }
        batch_C[row * N + col] = sum;
    }
}

// ==========================================
// 3. Host Manager: Graph Builder
// ==========================================
std::shared_ptr<Tensor> bmm(std::shared_ptr<Tensor> A, std::shared_ptr<Tensor> B, bool transB) {
    if (A->shape.size() < 2 || B->shape.size() < 2) {
        throw std::invalid_argument("BMM requires at least 2D tensors.");
    }
    
    int ndimA = A->shape.size();
    int ndimB = B->shape.size();
    
    int M = A->shape[ndimA - 2];
    int K = A->shape[ndimA - 1];
    
    int B_rows = B->shape[ndimB - 2];
    int B_cols = B->shape[ndimB - 1];
    
    int N = transB ? B_rows : B_cols;
    int K_check = transB ? B_cols : B_rows;
    
    if (K != K_check) {
        throw std::invalid_argument("Error: Inner matrix dimensions mismatch.");
    }

    int batches = 1;
    for (int i = 0; i < ndimA - 2; ++i) batches *= A->shape[i];

    std::vector<int> out_shape = A->shape;
    out_shape[ndimA - 2] = M;
    out_shape[ndimA - 1] = N;

    bool req_grad = A->requires_grad || B->requires_grad;
    auto out = std::make_shared<Tensor>(out_shape, req_grad);

    int b_stride_A = (ndimA >= 3) ? A->strides[ndimA - 3] : M * K;
    int b_stride_B = (ndimB >= 3) ? B->strides[ndimB - 3] : 0;
    int b_stride_C = M * N; // Output is always allocated contiguously

    bool aligned = (K % BK == 0) && (transB || (N % 4 == 0));

    if (aligned) {
        dim3 threads(16, 16);
        dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM, batches);
        if (transB) {
            bmm_forward_transB_kernel<<<blocks, threads>>>(
                A->data.get(), B->data.get(), out->data.get(), M, N, K, b_stride_A, b_stride_B, b_stride_C);
        } else {
            bmm_forward_kernel<<<blocks, threads>>>(
                A->data.get(), B->data.get(), out->data.get(), M, N, K, b_stride_A, b_stride_B, b_stride_C);
        }
    } else {
        // Fallback to scalar kernel for non-aligned shapes (e.g. odd sequence lengths)
        dim3 threads(16, 16);
        dim3 blocks((N + 15) / 16, (M + 15) / 16, batches);
        bmm_forward_scalar_kernel<<<blocks, threads>>>(
            A->data.get(), B->data.get(), out->data.get(), M, N, K, b_stride_A, b_stride_B, b_stride_C, transB);
    }
    // cudaDeviceSynchronize();

    if (req_grad) {
        out->parents.push_back(A);
        out->parents.push_back(B);
        
        bool req_a = A->requires_grad;
        bool req_b = B->requires_grad;

        std::weak_ptr<Tensor> weak_out = out;
        out->backward_closure = [A, B, M, N, K, b_stride_A, b_stride_B, b_stride_C, batches, transB, req_a, req_b, weak_out]() {
            auto out = weak_out.lock();
            
            dim3 threadsBack(16, 16);
            if (req_a) {
                dim3 gridA((K + BN - 1) / BN, (M + BM - 1) / BM, batches);
                bmm_backward_A_kernel<<<gridA, threadsBack>>>(
                    A->grad.get(), out->grad.get(), B->data.get(), M, N, K, b_stride_A, b_stride_B, b_stride_C, transB);
            }
            if (req_b) {
                int limit1 = transB ? N : K;
                int limit2 = transB ? K : N;
                dim3 gridB((limit2 + BN - 1) / BN, (limit1 + BM - 1) / BM, batches);
                bmm_backward_B_kernel<<<gridB, threadsBack>>>(
                    B->grad.get(), A->data.get(), out->grad.get(), M, N, K, b_stride_A, b_stride_B, b_stride_C, transB);
            }
            // cudaDeviceSynchronize();
        };
    }
    return out;
}
