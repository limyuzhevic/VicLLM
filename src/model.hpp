// LLaMA-family transformer runtime for .vic models.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "vic.hpp"

namespace vic {

struct ModelConfig {
    std::string arch = "llama";
    int hidden_size = 0;
    int num_layers = 0;
    int num_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int intermediate_size = 0;
    int vocab_size = 0;
    int max_ctx = 2048;
    float rms_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool tie_embeddings = false;
    std::vector<std::int32_t> eos_ids;
};

ModelConfig config_from_header(const json::Value& header);

struct SampleOptions {
    int max_new_tokens = 64;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float repetition_penalty = 1.0f;
    int repetition_last_n = 64;
    std::uint64_t seed = 1234;
};

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    double tokens_per_second = 0.0;
};

class LlamaRuntime {
 public:
    LlamaRuntime(VicModel* model, int ctx);

    const ModelConfig& config() const { return cfg_; }
    int position() const { return pos_; }

    // Feeds `n` tokens through the network. Writes `n * vocab_size` logits when
    // all_positions is true, otherwise just the logits of the last token.
    void forward(const std::int32_t* ids, int n, float* logits, bool all_positions = false);

    std::vector<std::int32_t> generate(
        const std::vector<std::int32_t>& prompt, const SampleOptions& options,
        const std::function<void(std::int32_t, const std::string&)>& on_token = nullptr,
        GenerationStats* stats = nullptr);

    void reset();
    std::uint64_t scratch_bytes() const { return scratch_bytes_; }

 private:
    void rms_norm(const float* x, int n, const float* weight, float* out) const;
    void rope(float* data, int n, int heads, int head_dim, int start_pos) const;
    void attention(int layer, const float* q, int n, float* out) const;
    const std::vector<float>& norm_weight(const std::string& name);
    void ensure_kv_capacity(int needed);

    VicModel* model_ = nullptr;
    ModelConfig cfg_;
    int ctx_ = 0;
    int pos_ = 0;
    int kv_capacity_ = 0;

    std::vector<float> k_cache_;
    std::vector<float> v_cache_;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::unordered_map<std::string, std::vector<float>> norm_cache_;
    std::string lm_head_name_;

    std::vector<float> x_, h_, q_, k_, v_, attn_, proj_, gate_, up_, act_;
    std::vector<float> scores_;
    std::uint64_t scratch_bytes_ = 0;
};

}  // namespace vic
