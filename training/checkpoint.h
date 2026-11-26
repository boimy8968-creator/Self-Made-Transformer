#pragma once
#include <string>
#include "../layers/encoder.h"
#include "../training/optimizer.h"
#include "../data/tokenizer.h"

struct CheckpointHeader {
    int vocab_size;
    int embed_dim;
    int num_heads;
    int num_blocks;
    int max_seq_len;
    int optimizer_step;
};

CheckpointHeader inspect_checkpoint(const std::string& filepath);
void save_checkpoint(const std::string& filepath, TransformerEncoder& model, AdamW& optimizer, Tokenizer& tokenizer);
void load_checkpoint(const std::string& filepath, TransformerEncoder& model, AdamW& optimizer, Tokenizer& tokenizer);
