#pragma once
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>
#include <memory>
#include <cuda_runtime.h>
#include "../core/tensor.h"

class BinaryDataLoader {
private:
    int fd;
    int32_t* mapped_data;
    size_t file_size;
    size_t total_tokens;
    size_t current_offset;

    // Persistent pinned host staging & GPU buffers for incoming integers
    int32_t* h_stage_ints;
    int32_t* d_batch_ints;
    cudaEvent_t stage_copy_done;
    int max_capacity;
    size_t stage_capacity;
    std::mt19937_64 rng;

public:
    // Initialize the memory mapped file and pin it
    BinaryDataLoader(const std::string& filename, int max_batch_size = 1024, int max_seq_len = 1024);
    ~BinaryDataLoader();

    // Streams next batch asynchronously into VRAM
    std::shared_ptr<Tensor> get_next_batch(int batch_size, int seq_len, cudaStream_t stream = 0);

    // Streams [B, S] float inputs and [B * S] shifted int32 targets from S+1 token windows
    void get_next_batch_pair(
        int batch_size,
        int seq_len,
        std::shared_ptr<Tensor>& out_inputs,
        int* d_out_targets,
        bool random_sample = true,
        cudaStream_t stream = 0);

    void reset();
};
