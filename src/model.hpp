// LLaMA-family transformer runtime for .vic models.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "arch.hpp"
#include "vic.hpp"

namespace vic {

struct ModelConfig {
    // Everything the forward pass needs to know about the family. Defaults are
    // the LLaMA layout, so old .vic files keep loading unchanged.
    ArchFeatures features;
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

    int q_dim() const { return num_heads * head_dim; }        // attention projection width
    int kv_dim() const { return num_kv_heads * head_dim; }
    int moe_width() const {
        return features.moe_intermediate > 0 ? features.moe_intermediate : intermediate_size;
    }
};

ModelConfig config_from_header(const json::Value& header);

// The RoPE tables for `ctx` positions, including the scaled variants (linear,
// llama3, YaRN with its correction ramp and attention factor, dynamic NTK for
// the context actually requested). `description` says which one was used so
// `vic info` can report it instead of the caller guessing.
struct RopeTable {
    std::vector<float> cos;  // ctx * (head_dim / 2)
    std::vector<float> sin;
    std::vector<double> freq;  // head_dim / 2 inverse frequencies
    std::string description;   // "yarn x4, mscale 1.14" or "dynamic NTK base 2.6e+06"
};
RopeTable build_rope_table(const ModelConfig& cfg, int ctx);

// KV-cache storage precision. `group` only applies to 8/4-bit modes and must
// divide head_dim. bits == 32 keeps the original fp32 path.
struct KvOptions {
    int bits = 32;
    int group = 32;
};

// Quantised KV storage with a float accessor. The fp32 mode uses the same
// buffers the runtime always had; other modes store packed values plus one
// fp16 scale per group and dequantise on read.
class KvStore {
 public:
    void configure(int bits, int group, int head_dim);
    void reset(int layers, int kv_heads, int capacity);
    void ensure(int layers, int kv_heads, int capacity);
    void write_k(int layer, int head, int pos, const float* src);
    void write_v(int layer, int head, int pos, const float* src);
    void read_k(int layer, int head, int pos, float* dst) const;
    void read_v(int layer, int head, int pos, float* dst) const;
    const float* k_row(int layer, int head, int pos) const;  // fp32 mode only
    const float* v_row(int layer, int head, int pos) const;

    int bits() const { return bits_; }
    int group() const { return group_; }
    bool quantized() const { return bits_ != 32; }
    std::uint64_t bytes() const;
    std::uint64_t capacity() const { return static_cast<std::uint64_t>(capacity_); }

 private:
    void grow(int layers, int kv_heads, int capacity);
    void write_row(int layer, int head, int pos, const float* src, bool is_k);
    void read_row(int layer, int head, int pos, float* dst, bool is_k) const;

    int bits_ = 32;
    int group_ = 32;
    int head_dim_ = 0;
    int groups_ = 1;
    int layers_ = 0;
    int heads_ = 0;
    int capacity_ = 0;
    int filled_ = 0;  // rows written so far, for growth copies
    std::vector<float> k_f32_, v_f32_;
    std::vector<std::uint16_t> k_f16_, v_f16_;
    std::vector<std::int8_t> k_q8_, v_q8_;
    std::vector<std::uint8_t> k_q4_, v_q4_;
    std::vector<std::uint16_t> k_scale_, v_scale_;  // (layer*heads + head)*capacity*groups
};

struct SampleOptions {
    int max_new_tokens = 64;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    float repetition_penalty = 1.0f;
    int repetition_last_n = 64;
    std::uint64_t seed = 1234;
};

// Sliding-window scoring of a token stream. `logits` is sized by the model's
// vocabulary, not the tokenizer's: real checkpoints pad vocab_size (Qwen2.5
// pads 151665 tokens to 151936), so the two widths differ and using the
// tokenizer's shifts every row after the first.
struct PerplexityResult {
    double loss = 0.0;
    double perplexity = 0.0;
    long long scored = 0;
    long long total = 0;
};

PerplexityResult perplexity(VicModel& model, const std::vector<std::int32_t>& ids, int window,
                            const KvOptions& kv = {});

struct GenerationStats {
    int prompt_tokens = 0;
    int generated_tokens = 0;
    double prefill_seconds = 0.0;
    double decode_seconds = 0.0;
    double tokens_per_second = 0.0;
};

class LlamaRuntime {
 public:
    LlamaRuntime(VicModel* model, int ctx, const KvOptions& kv = {});

    const ModelConfig& config() const { return cfg_; }
    int position() const { return pos_; }

    // Feeds `n` tokens through the network. Writes `n * vocab_size` logits when
    // all_positions is true, otherwise just the logits of the last token.
    void forward(const std::int32_t* ids, int n, float* logits, bool all_positions = false);

    // on_token is called per generated token; returning false stops generation
    // early (used by the UI's stop button and by streaming clients).
    std::vector<std::int32_t> generate(
        const std::vector<std::int32_t>& prompt, const SampleOptions& options,
        const std::function<bool(std::int32_t, const std::string&)>& on_token = nullptr,
        GenerationStats* stats = nullptr);

    void reset();
    std::uint64_t scratch_bytes() const { return scratch_bytes_; }
    // "yarn x4, mscale 1.14" or "" - which RoPE variant the table came from.
    const std::string& rope_description() const { return rope_description_; }

    std::uint64_t kv_bytes() const { return kv_.bytes(); }
    int kv_bits() const { return kv_.bits(); }
    int kv_group() const { return kv_.group(); }
    std::uint64_t kv_capacity() const { return kv_.capacity(); }

 private:
    void rms_norm(const float* x, int n, const float* weight, float* out) const;
    void rope(float* data, int n, int heads, int head_dim, int start_pos) const;
    void attention(int layer, const float* q, int n, float* out) const;
    void moe_mlp(int layer, const float* h, int n, float* out);
    const std::vector<float>& norm_weight(const std::string& name);
    void ensure_kv_capacity(int needed);

    VicModel* model_ = nullptr;
    ModelConfig cfg_;
    int ctx_ = 0;
    int pos_ = 0;
    int kv_capacity_ = 0;
    KvStore kv_;
    std::vector<float> rope_cos_;
    std::vector<float> rope_sin_;
    std::string rope_description_;
    std::unordered_map<std::string, std::vector<float>> norm_cache_;
    std::string lm_head_name_;
    float attn_scale_ = 0.0f;  // precomputed 1/sqrt(head_dim) or the family's own scalar

    std::vector<float> x_, h_, q_, k_, v_, attn_, proj_, gate_, up_;
    std::vector<float> scores_;
    // MoE routing and expert scratch.
    std::vector<float> router_;
    std::vector<float> expert_gate_, expert_up_, expert_out_;
    std::vector<int> chosen_;
    std::uint64_t scratch_bytes_ = 0;
};

}  // namespace vic
