#include "../training/checkpoint.h"
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cuda_runtime.h>

namespace {
constexpr uint32_t CHECKPOINT_MAGIC = 0x534D5432; // "SMT2"
constexpr uint32_t CHECKPOINT_VERSION = 2;

void save_tensor(std::ofstream& out, const std::shared_ptr<Tensor>& t) {
    int32_t sz = t ? static_cast<int32_t>(t->total_size) : 0;
    out.write(reinterpret_cast<const char*>(&sz), sizeof(int32_t));
    if (!t || sz == 0) return;
    std::vector<float> host_data(sz);
    cudaMemcpy(host_data.data(), t->data.get(), static_cast<size_t>(sz) * sizeof(float), cudaMemcpyDeviceToHost);
    out.write(reinterpret_cast<const char*>(host_data.data()), static_cast<size_t>(sz) * sizeof(float));
}

void load_tensor(std::ifstream& in, const std::shared_ptr<Tensor>& t, const char* name) {
    int32_t saved_sz = 0;
    in.read(reinterpret_cast<char*>(&saved_sz), sizeof(int32_t));
    if (!in) {
        throw std::runtime_error(std::string("Truncated checkpoint while reading size for tensor: ") + name);
    }
    int32_t expected_sz = t ? static_cast<int32_t>(t->total_size) : 0;
    if (saved_sz != expected_sz) {
        throw std::runtime_error(
            std::string("Tensor size mismatch for ") + name + ": expected " +
            std::to_string(expected_sz) + ", got " + std::to_string(saved_sz));
    }
    if (!t || saved_sz == 0) return;
    std::vector<float> host_data(saved_sz);
    in.read(reinterpret_cast<char*>(host_data.data()), static_cast<size_t>(saved_sz) * sizeof(float));
    if (!in) {
        throw std::runtime_error(std::string("Truncated checkpoint while reading data for tensor: ") + name);
    }
    cudaMemcpy(t->data.get(), host_data.data(), static_cast<size_t>(saved_sz) * sizeof(float), cudaMemcpyHostToDevice);
}

CheckpointHeader read_header(std::ifstream& in, const std::string& filepath) {
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(uint32_t));
    in.read(reinterpret_cast<char*>(&version), sizeof(uint32_t));
    if (!in || magic != CHECKPOINT_MAGIC || version != CHECKPOINT_VERSION) {
        throw std::runtime_error(
            "Incompatible or legacy checkpoint format in '" + filepath +
            "' (missing SMT2 v2 header).");
    }

    int32_t meta[6] = {0, 0, 0, 0, 0, 0};
    in.read(reinterpret_cast<char*>(meta), sizeof(meta));
    if (!in) {
        throw std::runtime_error("Truncated SMT2 header in '" + filepath + "'.");
    }
    CheckpointHeader hdr{meta[0], meta[1], meta[2], meta[3], meta[4], meta[5]};
    if (hdr.vocab_size <= 0 || hdr.embed_dim <= 0 || hdr.num_heads <= 0 ||
        hdr.num_blocks <= 0 || hdr.max_seq_len <= 0 || hdr.optimizer_step < 0) {
        throw std::runtime_error("Corrupted architecture metadata in checkpoint '" + filepath + "'.");
    }
    return hdr;
}
} // namespace

CheckpointHeader inspect_checkpoint(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open file for inspecting checkpoint: " + filepath);
    }
    return read_header(in, filepath);
}

void save_checkpoint(const std::string& filepath, TransformerEncoder& model, AdamW& optimizer, Tokenizer& tokenizer) {
    std::string tmp_path = filepath + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Cannot open file for writing checkpoint: " + tmp_path);
    }

    // 0. Versioned SMT2 header + architecture metadata
    uint32_t magic = CHECKPOINT_MAGIC;
    uint32_t version = CHECKPOINT_VERSION;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(uint32_t));
    out.write(reinterpret_cast<const char*>(&version), sizeof(uint32_t));
    int32_t meta[6] = {
        static_cast<int32_t>(model.vocab_size),
        static_cast<int32_t>(model.embed_dim),
        static_cast<int32_t>(model.num_heads),
        static_cast<int32_t>(model.num_blocks),
        static_cast<int32_t>(model.max_seq_len),
        static_cast<int32_t>(optimizer.t)
    };
    out.write(reinterpret_cast<const char*>(meta), sizeof(meta));

    // 1. Tokenizer
    int32_t tok_vocab = static_cast<int32_t>(tokenizer.vocab_size);
    out.write(reinterpret_cast<const char*>(&tok_vocab), sizeof(int32_t));
    int32_t map_size = static_cast<int32_t>(tokenizer.token_to_id.size());
    out.write(reinterpret_cast<const char*>(&map_size), sizeof(int32_t));
    for (const auto& pair : tokenizer.token_to_id) {
        int32_t str_len = static_cast<int32_t>(pair.first.size());
        out.write(reinterpret_cast<const char*>(&str_len), sizeof(int32_t));
        out.write(pair.first.c_str(), str_len);
        int32_t id = static_cast<int32_t>(pair.second);
        out.write(reinterpret_cast<const char*>(&id), sizeof(int32_t));
    }

    // 2. TransformerEncoder Weights
    save_tensor(out, model.token_embed.weight);
    save_tensor(out, model.pos_embed.pe_embed.weight);
    for (auto& block : model.blocks) {
        save_tensor(out, block->mhsa.q_proj->weight);
        save_tensor(out, block->mhsa.q_proj->bias);
        save_tensor(out, block->mhsa.k_proj->weight);
        save_tensor(out, block->mhsa.k_proj->bias);
        save_tensor(out, block->mhsa.v_proj->weight);
        save_tensor(out, block->mhsa.v_proj->bias);
        save_tensor(out, block->mhsa.out_proj->weight);
        save_tensor(out, block->mhsa.out_proj->bias);

        save_tensor(out, block->ln1.weight);
        save_tensor(out, block->ln1.bias);

        save_tensor(out, block->mlp1.weight);
        save_tensor(out, block->mlp1.bias);

        save_tensor(out, block->mlp2.weight);
        save_tensor(out, block->mlp2.bias);

        save_tensor(out, block->ln2.weight);
        save_tensor(out, block->ln2.bias);
    }
    save_tensor(out, model.final_ln.weight);
    save_tensor(out, model.final_ln.bias);

    // 3. AdamW State
    int32_t opt_t = static_cast<int32_t>(optimizer.t);
    int32_t param_count = static_cast<int32_t>(optimizer.params.size());
    out.write(reinterpret_cast<const char*>(&opt_t), sizeof(int32_t));
    out.write(reinterpret_cast<const char*>(&param_count), sizeof(int32_t));
    for (size_t i = 0; i < optimizer.params.size(); ++i) {
        int32_t size = static_cast<int32_t>(optimizer.params[i]->total_size);
        out.write(reinterpret_cast<const char*>(&size), sizeof(int32_t));
        std::vector<float> m(size);
        std::vector<float> v(size);
        cudaMemcpy(m.data(), optimizer.m_buffers[i], static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(v.data(), optimizer.v_buffers[i], static_cast<size_t>(size) * sizeof(float), cudaMemcpyDeviceToHost);
        out.write(reinterpret_cast<const char*>(m.data()), static_cast<size_t>(size) * sizeof(float));
        out.write(reinterpret_cast<const char*>(v.data()), static_cast<size_t>(size) * sizeof(float));
    }

    out.flush();
    bool ok = out.good();
    out.close();
    if (!ok || std::rename(tmp_path.c_str(), filepath.c_str()) != 0) {
        std::remove(tmp_path.c_str());
        throw std::runtime_error("Failed to write or finalize checkpoint: " + filepath);
    }
}

void load_checkpoint(const std::string& filepath, TransformerEncoder& model, AdamW& optimizer, Tokenizer& tokenizer) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Cannot open file for reading checkpoint: " + filepath);
    }

    // 0. Validate header and architecture shapes before mutating model/optimizer
    CheckpointHeader hdr = read_header(in, filepath);
    if (hdr.vocab_size != model.vocab_size ||
        hdr.embed_dim != model.embed_dim ||
        hdr.num_heads != model.num_heads ||
        hdr.num_blocks != model.num_blocks ||
        hdr.max_seq_len != model.max_seq_len) {
        throw std::runtime_error(
            "Checkpoint architecture mismatch: file has [V=" + std::to_string(hdr.vocab_size) +
            ", D=" + std::to_string(hdr.embed_dim) + ", H=" + std::to_string(hdr.num_heads) +
            ", L=" + std::to_string(hdr.num_blocks) + ", S=" + std::to_string(hdr.max_seq_len) +
            "], model has [V=" + std::to_string(model.vocab_size) +
            ", D=" + std::to_string(model.embed_dim) + ", H=" + std::to_string(model.num_heads) +
            ", L=" + std::to_string(model.num_blocks) + ", S=" + std::to_string(model.max_seq_len) + "].");
    }

    // 1. Tokenizer
    int32_t ckpt_tok_vocab = 0;
    int32_t map_size = 0;
    in.read(reinterpret_cast<char*>(&ckpt_tok_vocab), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&map_size), sizeof(int32_t));
    if (!in || map_size <= 0 || map_size > 1000000) {
        throw std::runtime_error("Invalid tokenizer map_size in checkpoint: " + filepath);
    }

    std::unordered_map<std::string, int> new_tok_to_id;
    std::unordered_map<int, std::string> new_id_to_tok;
    for (int32_t i = 0; i < map_size; ++i) {
        int32_t str_len = 0;
        in.read(reinterpret_cast<char*>(&str_len), sizeof(int32_t));
        if (!in || str_len < 0 || str_len > 65536) {
            throw std::runtime_error("Invalid token string length in checkpoint: " + filepath);
        }
        std::string s(str_len, ' ');
        if (str_len > 0) {
            in.read(&s[0], str_len);
        }
        int32_t id = 0;
        in.read(reinterpret_cast<char*>(&id), sizeof(int32_t));
        if (!in) {
            throw std::runtime_error("Truncated tokenizer entry in checkpoint: " + filepath);
        }
        new_tok_to_id[s] = id;
        new_id_to_tok[id] = s;
    }
    tokenizer.vocab_size = ckpt_tok_vocab;
    tokenizer.token_to_id = std::move(new_tok_to_id);
    tokenizer.id_to_token = std::move(new_id_to_tok);

    // 2. TransformerEncoder Weights
    load_tensor(in, model.token_embed.weight, "token_embed.weight");
    load_tensor(in, model.pos_embed.pe_embed.weight, "pos_embed.weight");
    for (auto& block : model.blocks) {
        load_tensor(in, block->mhsa.q_proj->weight, "mhsa.q_proj.weight");
        load_tensor(in, block->mhsa.q_proj->bias, "mhsa.q_proj.bias");
        load_tensor(in, block->mhsa.k_proj->weight, "mhsa.k_proj.weight");
        load_tensor(in, block->mhsa.k_proj->bias, "mhsa.k_proj.bias");
        load_tensor(in, block->mhsa.v_proj->weight, "mhsa.v_proj.weight");
        load_tensor(in, block->mhsa.v_proj->bias, "mhsa.v_proj.bias");
        load_tensor(in, block->mhsa.out_proj->weight, "mhsa.out_proj.weight");
        load_tensor(in, block->mhsa.out_proj->bias, "mhsa.out_proj.bias");

        load_tensor(in, block->ln1.weight, "ln1.weight");
        load_tensor(in, block->ln1.bias, "ln1.bias");

        load_tensor(in, block->mlp1.weight, "mlp1.weight");
        load_tensor(in, block->mlp1.bias, "mlp1.bias");

        load_tensor(in, block->mlp2.weight, "mlp2.weight");
        load_tensor(in, block->mlp2.bias, "mlp2.bias");

        load_tensor(in, block->ln2.weight, "ln2.weight");
        load_tensor(in, block->ln2.bias, "ln2.bias");
    }
    load_tensor(in, model.final_ln.weight, "final_ln.weight");
    load_tensor(in, model.final_ln.bias, "final_ln.bias");

    // 3. AdamW State
    int32_t opt_t = 0;
    int32_t param_count = 0;
    in.read(reinterpret_cast<char*>(&opt_t), sizeof(int32_t));
    in.read(reinterpret_cast<char*>(&param_count), sizeof(int32_t));
    if (!in || param_count != static_cast<int32_t>(optimizer.params.size())) {
        throw std::runtime_error("Optimizer parameter count mismatch in checkpoint: " + filepath);
    }
    optimizer.t = opt_t;

    for (size_t i = 0; i < optimizer.params.size(); ++i) {
        int32_t saved_size = 0;
        in.read(reinterpret_cast<char*>(&saved_size), sizeof(int32_t));
        if (!in || saved_size != static_cast<int32_t>(optimizer.params[i]->total_size)) {
            throw std::runtime_error("Optimizer buffer size mismatch in checkpoint: " + filepath);
        }
        std::vector<float> m(saved_size);
        std::vector<float> v(saved_size);
        in.read(reinterpret_cast<char*>(m.data()), static_cast<size_t>(saved_size) * sizeof(float));
        in.read(reinterpret_cast<char*>(v.data()), static_cast<size_t>(saved_size) * sizeof(float));
        if (!in) {
            throw std::runtime_error("Truncated optimizer state in checkpoint: " + filepath);
        }
        cudaMemcpy(optimizer.m_buffers[i], m.data(), static_cast<size_t>(saved_size) * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(optimizer.v_buffers[i], v.data(), static_cast<size_t>(saved_size) * sizeof(float), cudaMemcpyHostToDevice);
    }

    in.close();
}
