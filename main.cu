#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>
#include <cuda_runtime.h>

#include "data/data_loader.h"
#include "layers/encoder.h"
#include "layers/permute.h"
#include "layers/scale.h"
#include "training/optimizer.h"
#include "training/clip_grad.h"
#include "training/checkpoint.h"
#include "data/tokenizer.h"
#include "training/loss.h"
#include "core/autograd.h"
#include "inference/inference.h"

std::vector<std::shared_ptr<Tensor>> collect_params(TransformerEncoder& model) {
    std::vector<std::shared_ptr<Tensor>> params;
    std::unordered_set<void*> seen;

    auto add_param = [&](std::shared_ptr<Tensor> p) {
        if (p && seen.find(p->data.get()) == seen.end()) {
            seen.insert(p->data.get());
            params.push_back(p);
        }
    };

    add_param(model.token_embed.weight);
    add_param(model.pos_embed.pe_embed.weight);
    for (auto& block : model.blocks) {
        add_param(block->mhsa.q_proj->weight);
        add_param(block->mhsa.q_proj->bias);
        add_param(block->mhsa.k_proj->weight);
        add_param(block->mhsa.k_proj->bias);
        add_param(block->mhsa.v_proj->weight);
        add_param(block->mhsa.v_proj->bias);
        add_param(block->mhsa.out_proj->weight);
        add_param(block->mhsa.out_proj->bias);

        add_param(block->ln1.weight);
        add_param(block->ln1.bias);

        add_param(block->mlp1.weight);
        add_param(block->mlp1.bias);

        add_param(block->mlp2.weight);
        add_param(block->mlp2.bias);

        add_param(block->ln2.weight);
        add_param(block->ln2.bias);
    }
    add_param(model.final_ln.weight);
    add_param(model.final_ln.bias);
    return params;
}

static float compute_cosine_lr(int step_idx, int total_steps, int warmup_steps, float max_lr, float min_lr) {
    if (warmup_steps > 0 && step_idx < warmup_steps) {
        return max_lr * static_cast<float>(step_idx + 1) / static_cast<float>(warmup_steps);
    }
    if (step_idx >= total_steps) {
        return min_lr;
    }
    int decay_steps = std::max(1, total_steps - warmup_steps);
    float progress = static_cast<float>(step_idx - warmup_steps) / static_cast<float>(decay_steps);
    constexpr float PI = 3.14159265358979323846f;
    return min_lr + 0.5f * (max_lr - min_lr) * (1.0f + std::cos(PI * progress));
}

static bool run_microbatch_step(
    TransformerEncoder& model,
    Linear& lm_head,
    const std::shared_ptr<Tensor>& input_ids,
    const int* d_targets,
    int B,
    int S,
    int D,
    int grad_accum_steps,
    int step,
    bool read_loss,
    float& out_loss)
{
    auto encoded = model.forward(input_ids);
    encoded = view(encoded, {B * S, D});
    auto logits = lm_head.forward(encoded);

    auto loss = cross_entropy_loss(logits, d_targets);
    if (grad_accum_steps > 1) {
        loss = scale(loss, 1.0f / static_cast<float>(grad_accum_steps));
    }

    if (read_loss) {
        float h_micro_loss = 0.0f;
        cudaMemcpy(&h_micro_loss, loss->data.get(), sizeof(float), cudaMemcpyDeviceToHost);
        if (std::isnan(h_micro_loss) || std::isinf(h_micro_loss)) {
            std::fprintf(stderr, "[FATAL] Forward NaN/Inf detected at step %d: loss = %f\n", step, h_micro_loss);
            return false;
        }
        out_loss += h_micro_loss;
    }

    backward(loss);
    loss.reset();
    logits.reset();
    encoded.reset();
    return true;
}

static bool sample_and_check_grad_norms(
    TransformerEncoder& model,
    Linear& lm_head,
    int step,
    float& lm_grad_norm,
    float& l0_q_grad_norm)
{
    lm_grad_norm = lm_head.weight->grad_norm();
    l0_q_grad_norm = model.blocks[0]->mhsa.q_proj->weight->grad_norm();
    if (std::isnan(lm_grad_norm) || std::isinf(lm_grad_norm) ||
        std::isnan(l0_q_grad_norm) || std::isinf(l0_q_grad_norm)) {
        std::fprintf(stderr, "[FATAL] Backward NaN/Inf detected at step %d: LM Head = %f, L0 Q = %f\n",
                     step, lm_grad_norm, l0_q_grad_norm);
        return false;
    }
    return true;
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " --train [--resume] [--steps N] | --overfit-test [--steps N] | --chat" << std::endl;
        return 1;
    }

    std::string mode = argv[1];
    bool resume = false;
    int cli_steps = -1;
    for (int i = 2; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--resume") {
            resume = true;
        } else if (arg == "--steps" && i + 1 < argc) {
            cli_steps = std::atoi(argv[++i]);
        } else {
            std::cerr << "Unknown argument: " << arg << std::endl;
            return 1;
        }
    }

    // Target scaled hyperparameters for RTX 4060 (8GB VRAM)
    int B = 8;
    int S = 256;
    int D = 512;
    int H = 8;
    int L = 6;
    int grad_accum_steps = 4;

    Tokenizer tokenizer;
    if (tokenizer.load_vocab("data/vocab.txt")) {
        std::cout << "Loaded vocab.txt with " << tokenizer.vocab_size << " tokens." << std::endl;
    } else {
        std::cout << "Warning: Failed to load data/vocab.txt. Vocabulary is only special tokens." << std::endl;
    }

    int V = tokenizer.vocab_size;

    if (mode == "--chat") {
        std::cout << "Initializing Chat Mode..." << std::endl;
        try {
            CheckpointHeader hdr = inspect_checkpoint("model_ckpt.bin");
            V = hdr.vocab_size;
            D = hdr.embed_dim;
            H = hdr.num_heads;
            L = hdr.num_blocks;
            S = hdr.max_seq_len;
        } catch (const std::exception& e) {
            std::cout << "Checkpoint inspect note: " << e.what() << std::endl;
        }

        TransformerEncoder model(V, D, H, L, S);
        std::shared_ptr<Linear> lm_head = std::make_shared<Linear>(D, V, false);
        lm_head->weight = model.token_embed.weight;
        auto params = collect_params(model);
        AdamW optimizer(params, 6e-4f, 0.9f, 0.95f, 1e-8f, 0.1f);

        try {
            load_checkpoint("model_ckpt.bin", model, optimizer, tokenizer);
            std::cout << "Checkpoint loaded successfully (step " << optimizer.t
                      << ", V=" << V << ", D=" << D << ", H=" << H << ", L=" << L << ", S=" << S << ")." << std::endl;
        } catch (const std::exception& e) {
            std::cout << "Warning: Could not load checkpoint (" << e.what()
                      << "). Proceeding with random initialized weights." << std::endl;
        }

        std::string prompt;
        while (true) {
            std::cout << "\nUser: ";
            if (!std::getline(std::cin, prompt)) break;
            if (prompt == "exit" || prompt == "quit") break;

            std::vector<int> encoded_prompt = tokenizer.encode(prompt, false, false);
            std::cout << "Debug [Encoded]: ";
            for (int id : encoded_prompt) std::cout << id << " ";
            std::cout << std::endl;

            std::cout << "Bot: ";
            run_autoregressive_inference(model, *lm_head, tokenizer, prompt, 32, 0.8f, 0.9f);
        }
        return 0;
    }

    if (mode != "--train" && mode != "--overfit-test") {
        std::cerr << "Invalid mode: " << mode
                  << "\nUsage: " << argv[0] << " --train [--resume] [--steps N] | --overfit-test [--steps N] | --chat"
                  << std::endl;
        return 1;
    }

    TransformerEncoder model(V, D, H, L, S);
    std::shared_ptr<Linear> lm_head = std::make_shared<Linear>(D, V, false);
    lm_head->weight = model.token_embed.weight;
    auto params = collect_params(model);

    if (mode == "--overfit-test") {
        int overfit_steps = (cli_steps > 0) ? cli_steps : 300;
        int warmup_steps = 20;
        float max_lr = 6e-4f;
        float min_lr = 6e-5f;

        std::cout << "Initializing Single-Batch Overfit Test (D=" << D << ", H=" << H
                  << ", L=" << L << ", S=" << S << ", B=" << B << ", steps=" << overfit_steps << ")..." << std::endl;

        AdamW optimizer(params, max_lr, 0.9f, 0.95f, 1e-8f, 0.0f);
        BinaryDataLoader loader("data/train_tokens.bin", B, S);

        int* d_targets = nullptr;
        cudaMallocAsync(&d_targets, static_cast<size_t>(B) * S * sizeof(int), cudaStreamPerThread);

        std::shared_ptr<Tensor> fixed_input_ids;
        loader.get_next_batch_pair(B, S, fixed_input_ids, d_targets, false, cudaStreamPerThread);
        cudaDeviceSynchronize();

        auto t_start = std::chrono::high_resolution_clock::now();
        for (int step = 1; step <= overfit_steps; ++step) {
            float lr = compute_cosine_lr(optimizer.t, overfit_steps, warmup_steps, max_lr, min_lr);
            optimizer.lr = lr;
            optimizer.zero_grad();

            const bool is_log_step = (step == 1 || step % 25 == 0 || step == overfit_steps);
            float step_loss = 0.0f;
            if (!run_microbatch_step(model, *lm_head, fixed_input_ids, d_targets, B, S, D, 1, step, is_log_step, step_loss)) {
                cudaFreeAsync(d_targets, cudaStreamPerThread);
                return 1;
            }

            float lm_grad_norm = 0.0f;
            float l0_q_grad_norm = 0.0f;
            if (is_log_step && !sample_and_check_grad_norms(model, *lm_head, step, lm_grad_norm, l0_q_grad_norm)) {
                cudaFreeAsync(d_targets, cudaStreamPerThread);
                return 1;
            }

            clip_grad_norm(params, 1.0f);
            optimizer.step();

            if (is_log_step) {
                cudaDeviceSynchronize();
                auto t_now = std::chrono::high_resolution_clock::now();
                double elapsed_ms = std::chrono::duration<double, std::milli>(t_now - t_start).count();
                std::cout << "[Overfit Step " << step << "/" << overfit_steps
                          << " | LR " << lr << "] Loss: " << step_loss
                          << " | GradNorm LM: " << lm_grad_norm << " L0_Q: " << l0_q_grad_norm
                          << " | Avg " << (elapsed_ms / step) << " ms/step" << std::endl;
            }
        }

        cudaDeviceSynchronize();
        cudaFreeAsync(d_targets, cudaStreamPerThread);
        return 0;
    }

    // --train mode
    int total_steps = (cli_steps > 0) ? cli_steps : 12000;
    int warmup_steps = std::min(500, std::max(1, total_steps / 10));
    float max_lr = 6e-4f;
    float min_lr = 3e-5f;
    int log_every = 20;
    int save_every = 500;

    AdamW optimizer(params, max_lr, 0.9f, 0.95f, 1e-8f, 0.1f);

    int start_step = 1;
    if (resume) {
        try {
            load_checkpoint("model_ckpt.bin", model, optimizer, tokenizer);
            start_step = optimizer.t + 1;
            std::cout << "Resumed training from model_ckpt.bin at step " << start_step << std::endl;
        } catch (const std::exception& e) {
            std::cerr << "Cannot resume from model_ckpt.bin: " << e.what() << std::endl;
            return 1;
        }
    }

    std::cout << "Initializing Training Mode (D=" << D << ", H=" << H << ", L=" << L
              << ", S=" << S << ", B=" << B << " x grad_accum=" << grad_accum_steps
              << " = " << (B * S * grad_accum_steps) << " tokens/step, steps=" << total_steps << ")..." << std::endl;

    BinaryDataLoader loader("data/train_tokens.bin", B, S);
    int* d_targets = nullptr;
    cudaMallocAsync(&d_targets, static_cast<size_t>(B) * S * sizeof(int), cudaStreamPerThread);

    auto log_start = std::chrono::high_resolution_clock::now();
    int steps_since_log = 0;

    for (int step = start_step; step <= total_steps; ++step) {
        float lr = compute_cosine_lr(optimizer.t, total_steps, warmup_steps, max_lr, min_lr);
        optimizer.lr = lr;
        optimizer.zero_grad();

        const bool is_log_step = (step == start_step || step % log_every == 0 || step == total_steps);
        float accum_loss = 0.0f;

        for (int accum = 0; accum < grad_accum_steps; ++accum) {
            std::shared_ptr<Tensor> input_ids;
            loader.get_next_batch_pair(B, S, input_ids, d_targets, true, cudaStreamPerThread);

            if (!run_microbatch_step(model, *lm_head, input_ids, d_targets, B, S, D,
                                     grad_accum_steps, step, is_log_step, accum_loss)) {
                cudaFreeAsync(d_targets, cudaStreamPerThread);
                return 1;
            }
            input_ids.reset();
        }

        float lm_grad_norm = 0.0f;
        float l0_q_grad_norm = 0.0f;
        if (is_log_step && !sample_and_check_grad_norms(model, *lm_head, step, lm_grad_norm, l0_q_grad_norm)) {
            cudaFreeAsync(d_targets, cudaStreamPerThread);
            return 1;
        }

        clip_grad_norm(params, 1.0f);
        optimizer.step();
        steps_since_log++;

        if (is_log_step) {
            cudaDeviceSynchronize();
            auto now = std::chrono::high_resolution_clock::now();
            double elapsed_ms = std::chrono::duration<double, std::milli>(now - log_start).count();
            std::cout << "[Step " << step << "/" << total_steps
                      << " | LR " << lr << "] Loss: " << accum_loss
                      << " | GradNorm LM: " << lm_grad_norm << " L0_Q: " << l0_q_grad_norm
                      << " | " << (elapsed_ms / steps_since_log) << " ms/step" << std::endl;
            log_start = now;
            steps_since_log = 0;
        }

        if (step % save_every == 0 || step == total_steps) {
            cudaDeviceSynchronize();
            save_checkpoint("model_ckpt.bin", model, optimizer, tokenizer);
            std::cout << "--> Checkpoint saved at step " << step << std::endl;
        }
    }

    cudaDeviceSynchronize();
    cudaFreeAsync(d_targets, cudaStreamPerThread);
    return 0;
}
