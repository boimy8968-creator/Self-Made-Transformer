#include "../data/data_loader.h"
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <iostream>

// Kernel to convert the raw 32-bit integer IDs to the float format expected by the engine's Tensor
__global__ void cast_int_to_float_kernel(const int32_t* __restrict__ in, float* __restrict__ out, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        out[idx] = (float)in[idx];
    }
}

// Kernel to unpack [B, S+1] int32 windows into [B, S] float inputs and [B, S] int targets
__global__ void split_inputs_targets_kernel(
    const int32_t* __restrict__ raw_seq,
    float* __restrict__ out_inputs,
    int* __restrict__ out_targets,
    int batch_size,
    int seq_len)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = batch_size * seq_len;
    if (idx < total) {
        int b = idx / seq_len;
        int s = idx % seq_len;
        int base = b * (seq_len + 1) + s;
        out_inputs[idx] = static_cast<float>(raw_seq[base]);
        out_targets[idx] = static_cast<int>(raw_seq[base + 1]);
    }
}

BinaryDataLoader::BinaryDataLoader(const std::string& filename, int max_batch_size, int max_seq_len)
    : fd(-1), mapped_data(nullptr), file_size(0), total_tokens(0), current_offset(0),
      h_stage_ints(nullptr), d_batch_ints(nullptr), stage_copy_done(nullptr),
      max_capacity(max_batch_size * max_seq_len),
      stage_capacity(static_cast<size_t>(max_batch_size) * (static_cast<size_t>(max_seq_len) + 1)),
      rng(1337) {
    
    auto fail = [&](const std::string& msg) {
        if (fd != -1) {
            close(fd);
            fd = -1;
        }
        if (stage_copy_done) {
            cudaEventDestroy(stage_copy_done);
            stage_copy_done = nullptr;
        }
        if (h_stage_ints) {
            cudaFreeHost(h_stage_ints);
            h_stage_ints = nullptr;
        }
        if (d_batch_ints) {
            cudaFree(d_batch_ints);
            d_batch_ints = nullptr;
        }
        throw std::runtime_error(msg);
    };

    // Allocate persistent GPU and pinned host staging buffers sized for S+1 windows
    cudaError_t err = cudaMalloc(&d_batch_ints, stage_capacity * sizeof(int32_t));
    if (err != cudaSuccess) {
        d_batch_ints = nullptr;
        fail("Failed to allocate GPU buffer for DataLoader.");
    }
    err = cudaMallocHost(&h_stage_ints, stage_capacity * sizeof(int32_t));
    if (err != cudaSuccess) {
        h_stage_ints = nullptr;
        fail("Failed to allocate pinned staging buffer for DataLoader.");
    }
    err = cudaEventCreateWithFlags(&stage_copy_done, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        stage_copy_done = nullptr;
        fail("Failed to create CUDA event for DataLoader.");
    }

    // 1. Open the binary dataset file via POSIX open()
    fd = open(filename.c_str(), O_RDONLY);// Read only access to the binary dataset file
    if (fd == -1) {
        fail("Failed to open binary dataset file: " + filename);
    }

    // 2. Determine file bounds via fstat()
    struct stat st;
    if (fstat(fd, &st) == -1) {
        fail("Failed to stat binary dataset file: " + filename);
    }
    if (st.st_size <= 0) {
        fail("Binary dataset file is empty: " + filename);
    }
    file_size = static_cast<size_t>(st.st_size);
    total_tokens = file_size / sizeof(int32_t);

    // 3. Map the entire view into the application's virtual address space via POSIX mmap()
    void* ptr = mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (ptr == MAP_FAILED) {
        fail("Failed to map view of file: " + filename);
    }
    mapped_data = static_cast<int32_t*>(ptr);

    // 4. Pin the virtual memory! This is the core optimization for zero-copy streaming.
    // It locks the memory pages in physical RAM, giving the CUDA DMA engine direct access.
    err = cudaHostRegister(mapped_data, file_size, cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        std::cerr << "Warning: cudaHostRegister failed (code " << err << "). Transfers will fall back to slow pageable memory." << std::endl;
    }
}

BinaryDataLoader::~BinaryDataLoader() {
    if (stage_copy_done) cudaEventDestroy(stage_copy_done);
    if (h_stage_ints) cudaFreeHost(h_stage_ints);
    if (d_batch_ints) cudaFree(d_batch_ints);
    if (mapped_data != nullptr && mapped_data != MAP_FAILED) {
        cudaHostUnregister(mapped_data); // Always unregister pinned memory
        munmap(mapped_data, file_size);
    }
    if (fd != -1) close(fd);
}

std::shared_ptr<Tensor> BinaryDataLoader::get_next_batch(int batch_size, int seq_len, cudaStream_t stream) {
    int total_elements = batch_size * seq_len;
    if (total_elements > max_capacity) {
        throw std::invalid_argument("Batch size exceeds DataLoader pre-allocated capacity.");
    }
    
    // Infinite loop over dataset
    if (current_offset + total_elements > total_tokens) {
        current_offset = 0; 
    }

    auto out = std::make_shared<Tensor>(std::vector<int>{batch_size, seq_len}, false);
    
    // 1. DMA Async Stream: The GPU hardware directly pulls the memory over the PCIe bus
    // bypassing the CPU completely because mapped_data is pinned.
    cudaMemcpyAsync(d_batch_ints, mapped_data + current_offset, total_elements * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    
    // 2. Cast Kernel: Execute asynchronously on the same stream
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    cast_int_to_float_kernel<<<blocks, threads, 0, stream>>>(d_batch_ints, out->data.get(), total_elements);
    
    current_offset += total_elements;
    return out;
}

void BinaryDataLoader::get_next_batch_pair(
    int batch_size,
    int seq_len,
    std::shared_ptr<Tensor>& out_inputs,
    int* d_out_targets,
    bool random_sample,
    cudaStream_t stream)
{
    size_t window_len = static_cast<size_t>(seq_len) + 1;
    size_t needed_stage = static_cast<size_t>(batch_size) * window_len;
    if (batch_size <= 0 || seq_len <= 0 || needed_stage > stage_capacity) {
        throw std::invalid_argument("Batch dimensions exceed DataLoader pre-allocated capacity.");
    }
    if (total_tokens < window_len) {
        throw std::runtime_error("Dataset has fewer tokens than seq_len + 1.");
    }

    // Ensure any prior DMA from h_stage_ints has completed before refilling it
    cudaEventSynchronize(stage_copy_done);

    const size_t max_start = total_tokens - window_len;
    std::uniform_int_distribution<size_t> dist(0, max_start);

    for (int b = 0; b < batch_size; ++b) {
        size_t start = 0;
        if (random_sample) {
            start = dist(rng);
        } else {
            if (current_offset > max_start) {
                current_offset = 0;
            }
            start = current_offset;
            current_offset += static_cast<size_t>(seq_len);
        }
        std::memcpy(
            h_stage_ints + static_cast<size_t>(b) * window_len,
            mapped_data + start,
            window_len * sizeof(int32_t)
        );
    }

    out_inputs = std::make_shared<Tensor>(std::vector<int>{batch_size, seq_len}, false);

    cudaMemcpyAsync(
        d_batch_ints,
        h_stage_ints,
        needed_stage * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        stream
    );
    cudaEventRecord(stage_copy_done, stream);

    int total_elements = batch_size * seq_len;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;
    split_inputs_targets_kernel<<<blocks, threads, 0, stream>>>(
        d_batch_ints,
        out_inputs->data.get(),
        d_out_targets,
        batch_size,
        seq_len
    );
}

void BinaryDataLoader::reset() {
    current_offset = 0;
}
