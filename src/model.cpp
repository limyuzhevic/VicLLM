#include "ax/ax.hpp"
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>

namespace vic {
namespace {


std::int32_t argmax(const float* v, int n) {
    int best = 0;
    for (int i = 1; i < n; ++i) {
        if (v[i] > v[best]) best = i;
    }
    return best;
}

std::vector<std::int32_t> eos_from(const json::Value& header) {
    std::vector<std::int32_t> ids;
    auto add_value = [&](const json::Value* v) {
        if (v == nullptr) return;
        if (v->is_number()) {
            ids.push_back(static_cast<std::int32_t>(v->number));
        } else if (v->is_array()) {
            for (const auto& item : v->array) {
                if (item.is_number()) ids.push_back(static_cast<std::int32_t>(item.number));
            }
        }
    };
    const json::Value* tok = header.find("tokenizer");
    if (tok != nullptr) add_value(tok->find("eos_token_ids"));
    const json::Value* cfg = header.find("config");
    if (cfg != nullptr) add_value(cfg->find("eos_token_id"));
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    return ids;
}

}  // namespace

ModelConfig config_from_header(const json::Value& header) {
    ModelConfig cfg;
    const json::Value* config = header.find("config");
    if (config == nullptr || !config->is_object()) {
        throw UnsupportedModelError(".vic header has no model config");
    }
    if (const json::Value* arch = header.find("arch"); arch != nullptr && arch->is_string()) {
        cfg.arch = arch->string;
    }
    // New files carry the derived feature set; a file without it is the
    // original LLaMA layout, which is exactly what the defaults describe.
    cfg.features = ArchFeatures{};
    if (const json::Value* features = header.find("features"); features != nullptr) {
        cfg.features = features_from_json(*features);
    } else {
        cfg.features.arch = cfg.arch;
    }
    if (cfg.features.arch.empty()) cfg.features.arch = cfg.arch;
    if (cfg.arch.empty()) cfg.arch = cfg.features.arch;
    if (!arch_supported(cfg.arch) && cfg.arch != "llama") {
        throw UnsupportedModelError("architecture '" + cfg.arch + "' is not supported by this runtime");
    }
    auto need = [&](const char* key) -> const json::Value& {
        const json::Value* v = config->find(key);
        if (v == nullptr || !v->is_number()) {
            throw UnsupportedModelError(std::string("model config is missing '") + key + "'");
        }
        return *v;
    };
    cfg.hidden_size = static_cast<int>(need("hidden_size").number);
    cfg.num_layers = static_cast<int>(need("num_hidden_layers").number);
    cfg.num_heads = static_cast<int>(need("num_attention_heads").number);
    cfg.intermediate_size = static_cast<int>(need("intermediate_size").number);
    cfg.vocab_size = static_cast<int>(need("vocab_size").number);
    const json::Value* kv = config->find("num_key_value_heads");
    cfg.num_kv_heads = (kv != nullptr && kv->is_number()) ? static_cast<int>(kv->number) : cfg.num_heads;
    if (const json::Value* eps = config->find("rms_norm_eps"); eps != nullptr && eps->is_number()) {
        cfg.rms_eps = static_cast<float>(eps->number);
    }
    if (const json::Value* theta = config->find("rope_theta"); theta != nullptr && theta->is_number()) {
        cfg.rope_theta = static_cast<float>(theta->number);
    }
    if (const json::Value* mctx = config->find("max_position_embeddings"); mctx != nullptr && mctx->is_number()) {
        cfg.max_ctx = static_cast<int>(mctx->number);
    }
    if (const json::Value* tie = config->find("tie_word_embeddings"); tie != nullptr) {
        cfg.tie_embeddings = tie->bool_or(false);
    }
    const json::Value* hd = config->find("head_dim");
    cfg.head_dim = (hd != nullptr && hd->is_number()) ? static_cast<int>(hd->number)
                                                     : cfg.hidden_size / std::max(1, cfg.num_heads);
    cfg.eos_ids = eos_from(header);
    if (cfg.features.local_layer(0) && cfg.features.sliding_window > 0) {
        // Keep the window honest: it may not exceed the context we serve.
        cfg.features.sliding_window = std::min(cfg.features.sliding_window, std::max(1, cfg.max_ctx));
    }

    if (cfg.hidden_size <= 0 || cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.intermediate_size <= 0 ||
        cfg.vocab_size <= 0) {
        throw UnsupportedModelError("model config contains non-positive sizes");
    }
    // Qwen3 and Gemma3 project heads wider than hidden_size, so the old
    // equality does not hold; what must hold is that the o_proj maps back.
    if (cfg.head_dim <= 0) throw UnsupportedModelError("head_dim must be positive");
    if (cfg.num_heads % cfg.num_kv_heads != 0) {
        throw UnsupportedModelError("num_attention_heads must be a multiple of num_key_value_heads");
    }
    return cfg;
}

// ---------------------------------------------------------------- KV store
void KvStore::configure(int bits, int group, int head_dim) {
    if (bits != 32 && bits != 16 && bits != 8 && bits != 4) throw VicError("kv bits must be 32, 16, 8 or 4");
    if (head_dim <= 0) throw VicError("kv store needs a positive head_dim");
    int g = (bits == 8 || bits == 4) ? group : head_dim;
    if (g <= 0) g = head_dim;
    if (head_dim % g != 0) throw VicError("kv group size must divide head_dim");
    bits_ = bits;
    group_ = g;
    head_dim_ = head_dim;
    groups_ = head_dim / g;
}

void KvStore::reset(int layers, int kv_heads, int capacity) {
    layers_ = layers;
    heads_ = kv_heads;
    capacity_ = capacity;
    filled_ = 0;
    const std::size_t rows = std::size_t(layers) * kv_heads;
    const std::size_t values = rows * std::size_t(capacity) * head_dim_;
    const std::size_t scales = rows * std::size_t(capacity) * groups_;
    k_f32_.assign(bits_ == 32 ? values : 0, 0.0f);
    v_f32_.assign(bits_ == 32 ? values : 0, 0.0f);
    k_f16_.assign(bits_ == 16 ? values : 0, 0);
    v_f16_.assign(bits_ == 16 ? values : 0, 0);
    k_q8_.assign(bits_ == 8 ? values : 0, 0);
    v_q8_.assign(bits_ == 8 ? values : 0, 0);
    k_q4_.assign(bits_ == 4 ? values / 2 : 0, 0);
    v_q4_.assign(bits_ == 4 ? values / 2 : 0, 0);
    if (bits_ == 8 || bits_ == 4) {
        k_scale_.assign(scales, 0);
        v_scale_.assign(scales, 0);
    } else {
        k_scale_.clear();
        v_scale_.clear();
    }
}

void KvStore::ensure(int layers, int kv_heads, int capacity) {
    if (layers <= layers_ && kv_heads <= heads_ && capacity <= capacity_) return;
    const int new_capacity = std::max(capacity, capacity_ > 0 ? capacity_ * 2 : capacity);
    const int old_capacity = capacity_;
    const int old_layers = layers_;
    const int old_heads = heads_;

    auto grow = [&](auto& buf, std::size_t new_size, std::size_t row_units) {
        if (buf.empty()) return;
        std::decay_t<decltype(buf)> next(new_size, typename std::decay_t<decltype(buf)>::value_type{});
        for (int l = 0; l < old_layers; ++l) {
            for (int h = 0; h < old_heads; ++h) {
                const std::size_t old_base = (std::size_t(l) * old_heads + h) * old_capacity * row_units;
                const std::size_t new_base = (std::size_t(l) * kv_heads + h) * new_capacity * row_units;
                std::memcpy(next.data() + new_base, buf.data() + old_base, std::size_t(filled_) * row_units *
                                                                                sizeof(next[0]));
            }
        }
        buf.swap(next);
    };

    const std::size_t rows = std::size_t(layers) * kv_heads;
    const std::size_t values = rows * std::size_t(new_capacity) * head_dim_;
    const std::size_t scale_units = rows * std::size_t(new_capacity) * groups_;
    if (bits_ == 32) {
        grow(k_f32_, values, head_dim_);
        grow(v_f32_, values, head_dim_);
    } else if (bits_ == 16) {
        grow(k_f16_, values, head_dim_);
        grow(v_f16_, values, head_dim_);
    } else if (bits_ == 8) {
        grow(k_q8_, values, head_dim_);
        grow(v_q8_, values, head_dim_);
        grow(k_scale_, scale_units, groups_);
        grow(v_scale_, scale_units, groups_);
    } else {
        grow(k_q4_, values / 2, head_dim_ / 2);
        grow(v_q4_, values / 2, head_dim_ / 2);
        grow(k_scale_, scale_units, groups_);
        grow(v_scale_, scale_units, groups_);
    }
    layers_ = layers;
    heads_ = kv_heads;
    capacity_ = new_capacity;
}

void KvStore::write_row(int layer, int head, int pos, const float* src, bool is_k) {
    const std::size_t row = (std::size_t(layer) * heads_ + head) * capacity_ + pos;
    filled_ = std::max(filled_, pos + 1);
    if (bits_ == 32) {
        float* dst = (is_k ? k_f32_ : v_f32_).data() + row * head_dim_;
        std::memcpy(dst, src, std::size_t(head_dim_) * sizeof(float));
        return;
    }
    if (bits_ == 16) {
        std::uint16_t* dst = (is_k ? k_f16_ : v_f16_).data() + row * head_dim_;
        for (int i = 0; i < head_dim_; ++i) dst[i] = float_to_half(src[i]);
        return;
    }
    std::uint16_t* scales = (is_k ? k_scale_ : v_scale_).data() + row * groups_;
    const int qmax = bits_ == 8 ? 127 : 7;
    for (int g = 0; g < groups_; ++g) {
        const float* xb = src + g * group_;
        float absmax = 0.0f;
        for (int j = 0; j < group_; ++j) absmax = std::max(absmax, std::fabs(xb[j]));
        const float s = absmax / float(qmax);
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        scales[g] = float_to_half(s);
        if (bits_ == 8) {
            std::int8_t* qb = (is_k ? k_q8_ : v_q8_).data() + row * head_dim_ + g * group_;
            for (int j = 0; j < group_; ++j) {
                long v = std::lrint(xb[j] * inv);
                v = std::max(long(-qmax), std::min(long(qmax), v));
                qb[j] = static_cast<std::int8_t>(v);
            }
        } else {
            std::uint8_t* qb = (is_k ? k_q4_ : v_q4_).data() + row * (head_dim_ / 2) + g * (group_ / 2);
            for (int j = 0; j < group_; j += 2) {
                auto quant = [&](int idx) -> std::uint8_t {
                    long v = idx < group_ ? std::lrint(xb[idx] * inv) : 0;
                    v = std::max(-7L, std::min(7L, v));
                    return static_cast<std::uint8_t>(v + 8);
                };
                qb[j / 2] = static_cast<std::uint8_t>(quant(j) | (quant(j + 1) << 4));
            }
        }
    }
}

void KvStore::read_row(int layer, int head, int pos, float* dst, bool is_k) const {
    const std::size_t row = (std::size_t(layer) * heads_ + head) * capacity_ + pos;
    if (bits_ == 32) {
        std::memcpy(dst, (is_k ? k_f32_ : v_f32_).data() + row * head_dim_, std::size_t(head_dim_) * sizeof(float));
        return;
    }
    const ax::Kernels& axk = ax::kernels();
    if (bits_ == 16) {
        axk.dequant_f16((is_k ? k_f16_ : v_f16_).data() + row * head_dim_, dst, head_dim_);
        return;
    }
    const std::uint16_t* scales = (is_k ? k_scale_ : v_scale_).data() + row * groups_;
    if (bits_ == 8) {
        axk.dequant_q8((is_k ? k_q8_ : v_q8_).data() + row * head_dim_, scales, dst, head_dim_, group_);
    } else {
        axk.dequant_q4((is_k ? k_q4_ : v_q4_).data() + row * (head_dim_ / 2), scales, dst, head_dim_, group_);
    }
}

void KvStore::write_k(int layer, int head, int pos, const float* src) { write_row(layer, head, pos, src, true); }
void KvStore::write_v(int layer, int head, int pos, const float* src) { write_row(layer, head, pos, src, false); }
void KvStore::read_k(int layer, int head, int pos, float* dst) const { read_row(layer, head, pos, dst, true); }
void KvStore::read_v(int layer, int head, int pos, float* dst) const { read_row(layer, head, pos, dst, false); }

const float* KvStore::k_row(int layer, int head, int pos) const {
    return k_f32_.data() + ((std::size_t(layer) * heads_ + head) * capacity_ + pos) * head_dim_;
}
const float* KvStore::v_row(int layer, int head, int pos) const {
    return v_f32_.data() + ((std::size_t(layer) * heads_ + head) * capacity_ + pos) * head_dim_;
}

std::uint64_t KvStore::bytes() const {
    std::uint64_t n = 0;
    n += k_f32_.size() * sizeof(float) + v_f32_.size() * sizeof(float);
    n += k_f16_.size() * sizeof(std::uint16_t) + v_f16_.size() * sizeof(std::uint16_t);
    n += k_q8_.size() * sizeof(std::int8_t) + v_q8_.size() * sizeof(std::int8_t);
    n += k_q4_.size() + v_q4_.size();
    n += (k_scale_.size() + v_scale_.size()) * sizeof(std::uint16_t);
    return n;
}


namespace {
constexpr double kPi = 3.14159265358979323846;

// YaRN (Peng et al. 2023) as Hugging Face implements it: rotations slower than
// beta_slow rotations per wavelength are divided by the factor, rotations faster
// than beta_fast keep their frequency, and a linear ramp blends the two. The
// attention factor (mscale) rescales cos/sin to keep the logits in range.
double yarn_correction_dim(double rotations, int dim, double base, double orig_ctx) {
    if (rotations <= 0.0 || base <= 1.0) return 0.0;
    return (double(dim) * std::log(orig_ctx / (rotations * 2.0 * kPi))) / (2.0 * std::log(base));
}
}  // namespace

RopeTable build_rope_table(const ModelConfig& cfg, int ctx) {
    const ArchFeatures& features = cfg.features;
    const int hd = cfg.head_dim > 0 ? cfg.head_dim : (cfg.num_heads > 0 ? cfg.hidden_size / cfg.num_heads : 0);
    const int half = hd / 2;
    RopeTable table;
    if (ctx <= 0 || half <= 0) return table;

    double base = double(cfg.rope_theta);
    const double factor = features.rope_factor > 1.0f ? double(features.rope_factor) : 1.0;
    const double orig_ctx = double(features.rope_orig_ctx > 0 ? features.rope_orig_ctx : cfg.max_ctx);
    const std::string& type = features.rope_type;

    double mscale = 1.0;
    double yarn_low = 0.0;
    double yarn_high = -1.0;
    if (type == "yarn" && factor > 1.0) {
        const double beta_fast = features.rope_beta_fast > 0.0f ? double(features.rope_beta_fast) : 32.0;
        const double beta_slow = features.rope_beta_slow > 0.0f ? double(features.rope_beta_slow) : 1.0;
        yarn_low = std::max(0.0, std::floor(yarn_correction_dim(beta_fast, hd, base, orig_ctx)));
        yarn_high = std::min(double(half - 1), std::ceil(yarn_correction_dim(beta_slow, hd, base, orig_ctx)));
        mscale = features.rope_mscale > 0.0f ? double(features.rope_mscale) : 0.1 * std::log(factor) + 1.0;
        table.description = "yarn x" + std::to_string(factor) + ", mscale " + std::to_string(mscale);
    } else if (type == "dynamic" && factor > 1.0 && double(ctx) > orig_ctx) {
        // Dynamic NTK: widen the base as the sequence grows past the window it
        // was trained on, so the table matches the length we will actually run.
        base = base * std::pow(factor * double(ctx) / orig_ctx - (factor - 1.0), double(hd) / double(hd - 2));
        table.description = "dynamic NTK, base " + std::to_string(base);
    } else if (type == "linear" && factor > 1.0) {
        table.description = "linear x" + std::to_string(factor);
    } else if (type == "llama3" && factor > 1.0) {
        table.description = "llama3 x" + std::to_string(factor);
    }

    table.freq.assign(std::size_t(half), 0.0);
    for (int i = 0; i < half; ++i) {
        double f = std::pow(base, -2.0 * i / double(hd));
        if (type == "linear" && factor > 1.0) {
            f /= factor;
        } else if (type == "llama3" && factor > 1.0) {
            const double low = features.rope_low > 0.0f ? double(features.rope_low) : 1.0;
            const double high = features.rope_high > 1.0f ? double(features.rope_high) : 4.0;
            const double wavelen = 2.0 * kPi / f;
            const double low_wavelen = orig_ctx / low;
            const double high_wavelen = orig_ctx / high;
            if (wavelen > low_wavelen) {
                f /= factor;
            } else if (wavelen >= high_wavelen) {
                const double smooth = (orig_ctx / wavelen - low) / (high - low);
                f = (1.0 - smooth) * f / factor + smooth * f;
            }
        } else if (type == "yarn" && factor > 1.0) {
            double mask = 1.0;
            if (yarn_high > yarn_low) {
                mask = std::min(1.0, std::max(0.0, (double(i) - yarn_low) / (yarn_high - yarn_low)));
            }
            f = f / factor * mask + f * (1.0 - mask);
        }
        table.freq[std::size_t(i)] = f;
    }

    table.cos.assign(std::size_t(ctx) * half, 0.0f);
    table.sin.assign(std::size_t(ctx) * half, 0.0f);
    for (int p = 0; p < ctx; ++p) {
        for (int i = 0; i < half; ++i) {
            const double angle = double(p) * table.freq[std::size_t(i)];
            table.cos[std::size_t(p) * half + i] = static_cast<float>(std::cos(angle) * mscale);
            table.sin[std::size_t(p) * half + i] = static_cast<float>(std::sin(angle) * mscale);
        }
    }
    return table;
}

LlamaRuntime::LlamaRuntime(VicModel* model, int ctx, const KvOptions& kv) : model_(model) {
    if (model == nullptr) throw VicError("LlamaRuntime needs an open .vic model");
    cfg_ = config_from_header(model->header());
    ctx_ = (ctx > 0) ? std::min(ctx, cfg_.max_ctx) : std::min(2048, cfg_.max_ctx);
    if (ctx_ <= 0) throw VicError("invalid context length");

    const int hd = cfg_.head_dim;
    kv_.configure(kv.bits, kv.group, hd);
    kv_capacity_ = std::min(ctx_, 64);
    kv_.reset(cfg_.num_layers, cfg_.num_kv_heads, kv_capacity_);

    attn_scale_ = cfg_.features.attn_scale > 0.0f ? cfg_.features.attn_scale
                                                  : 1.0f / std::sqrt(static_cast<float>(hd));

    const ArchFeatures& features = cfg_.features;
    const RopeTable rope_table = build_rope_table(cfg_, ctx_);
    rope_cos_ = rope_table.cos;
    rope_sin_ = rope_table.sin;
    rope_description_ = rope_table.description;

    std::vector<std::string> required = {"model.embed_tokens.weight"};
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        required.push_back(b + ".input_layernorm.weight");
        required.push_back(b + ".post_attention_layernorm.weight");
        required.push_back(b + ".self_attn.q_proj.weight");
        required.push_back(b + ".self_attn.k_proj.weight");
        required.push_back(b + ".self_attn.v_proj.weight");
        required.push_back(b + ".self_attn.o_proj.weight");
        if (features.sandwich_norms) {
            required.push_back(b + ".pre_feedforward_layernorm.weight");
            required.push_back(b + ".post_feedforward_layernorm.weight");
        }
        if (features.qk_norm) {
            required.push_back(b + ".self_attn.q_norm.weight");
            required.push_back(b + ".self_attn.k_norm.weight");
        }
        if (features.moe()) {
            required.push_back(b + ".mlp.router.weight");
            for (int e = 0; e < features.num_experts; ++e) {
                const std::string ex = b + ".mlp.experts." + std::to_string(e);
                required.push_back(ex + ".gate_proj.weight");
                required.push_back(ex + ".up_proj.weight");
                required.push_back(ex + ".down_proj.weight");
            }
        } else {
            required.push_back(b + ".mlp.gate_proj.weight");
            required.push_back(b + ".mlp.up_proj.weight");
            required.push_back(b + ".mlp.down_proj.weight");
        }
    }
    required.push_back("model.norm.weight");
    std::string missing;
    for (const auto& name : required) {
        if (!model_->has(name)) missing += " " + name;
    }
    if (!missing.empty()) throw UnsupportedModelError("model is missing tensors:" + missing);

    if (model_->has("lm_head.weight")) {
        lm_head_name_ = "lm_head.weight";
    } else {
        lm_head_name_ = "model.embed_tokens.weight";
        cfg_.tie_embeddings = true;
    }

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        norm_cache_[b + ".input_layernorm.weight"] = model_->tensor_f32(b + ".input_layernorm.weight");
        norm_cache_[b + ".post_attention_layernorm.weight"] =
            model_->tensor_f32(b + ".post_attention_layernorm.weight");
        if (features.sandwich_norms) {
            norm_cache_[b + ".pre_feedforward_layernorm.weight"] =
                model_->tensor_f32(b + ".pre_feedforward_layernorm.weight");
            norm_cache_[b + ".post_feedforward_layernorm.weight"] =
                model_->tensor_f32(b + ".post_feedforward_layernorm.weight");
        }
        if (features.qk_norm) {
            norm_cache_[b + ".self_attn.q_norm.weight"] = model_->tensor_f32(b + ".self_attn.q_norm.weight");
            norm_cache_[b + ".self_attn.k_norm.weight"] = model_->tensor_f32(b + ".self_attn.k_norm.weight");
        }
    }
    norm_cache_["model.norm.weight"] = model_->tensor_f32("model.norm.weight");
}

const std::vector<float>& LlamaRuntime::norm_weight(const std::string& name) {
    auto it = norm_cache_.find(name);
    if (it == norm_cache_.end()) {
        it = norm_cache_.emplace(name, model_->tensor_f32(name)).first;
    }
    return it->second;
}

void LlamaRuntime::reset() { pos_ = 0; }

// The KV cache grows on demand so a short chat does not pay for the full window.
void LlamaRuntime::ensure_kv_capacity(int needed) {
    if (needed <= kv_capacity_) return;
    int capacity = kv_capacity_;
    while (capacity < needed) capacity = std::min(ctx_, capacity * 2);
    kv_.ensure(cfg_.num_layers, cfg_.num_kv_heads, capacity);
    kv_capacity_ = capacity;
}

void LlamaRuntime::rms_norm(const float* x, int n, const float* weight, float* out) const {
    if (!cfg_.features.norm_offset) {
        ax::kernels().rmsnorm(x, n, cfg_.hidden_size, cfg_.rms_eps, weight, out);
        return;
    }
    // Gemma normalises with (1 + w); folding the offset into the weight would
    // mutate the cached vector, so the fallback is an explicit pass.
    for (int t = 0; t < n; ++t) {
        const float* row = x + std::size_t(t) * cfg_.hidden_size;
        float* dst = out + std::size_t(t) * cfg_.hidden_size;
        float sum = 0.0f;
        for (int i = 0; i < cfg_.hidden_size; ++i) sum += row[i] * row[i];
        const float inv = 1.0f / std::sqrt(sum / float(cfg_.hidden_size) + cfg_.rms_eps);
        for (int i = 0; i < cfg_.hidden_size; ++i) dst[i] = row[i] * inv * (1.0f + weight[i]);
    }
}

void LlamaRuntime::rope(float* data, int n, int heads, int head_dim, int start_pos) const {
    const int half = head_dim / 2;
    for (int t = 0; t < n; ++t) {
        const float* cs = rope_cos_.data() + std::size_t(start_pos + t) * half;
        const float* sn = rope_sin_.data() + std::size_t(start_pos + t) * half;
        for (int h = 0; h < heads; ++h) {
            float* vec = data + (std::size_t(t) * heads + h) * head_dim;
            for (int i = 0; i < half; ++i) {
                const float x1 = vec[i];
                const float x2 = vec[i + half];
                vec[i] = x1 * cs[i] - x2 * sn[i];
                vec[i + half] = x2 * cs[i] + x1 * sn[i];
            }
        }
    }
}

void LlamaRuntime::attention(int layer, const float* q, int n, float* out) const {
    const int nh = cfg_.num_heads;
    const int nkv = cfg_.num_kv_heads;
    const int hd = cfg_.head_dim;
    const int group = nh / nkv;
    const int total = pos_ + n;
    const float scale = attn_scale_;
    const bool kvq = kv_.quantized();
    const ax::Kernels& axk = ax::kernels();
    // Gemma2/3 alternate local and global layers; a local layer only sees the
    // last `window` positions. Gemma2 caps attention logits as well.
    const bool windowed = cfg_.features.sliding_window > 0 && cfg_.features.local_layer(layer);
    const int window = windowed ? cfg_.features.sliding_window : 0;
    const float cap = cfg_.features.attn_softcap;

    VIC_PARALLEL
    {
    std::vector<float> kbuf(kvq ? std::size_t(hd) : 0);
    std::vector<float> vbuf(kvq ? std::size_t(hd) : 0);
    // One score row per query head that shares the current KV head.
    std::vector<float> sc(std::size_t(group) * std::size_t(total));
    VIC_OMP_FOR
    for (int t = 0; t < n; ++t) {
        const int limit = pos_ + t + 1;
        const int begin = window > 0 ? std::max(0, limit - window) : 0;
        const int width = limit - begin;
        for (int kvh = 0; kvh < nkv; ++kvh) {
            float* s = sc.data();
            // A KV row is dequantised once per position and reused by every
            // query head in the group instead of once per head.
            for (int j = begin; j < limit; ++j) {
                const float* kj;
                if (kvq) {
                    kv_.read_k(layer, kvh, j, kbuf.data());
                    kj = kbuf.data();
                } else {
                    kj = kv_.k_row(layer, kvh, 0) + std::size_t(j) * hd;
                }
                for (int g = 0; g < group; ++g) {
                    const float* qv = q + (std::size_t(t) * nh + kvh * group + g) * hd;
                    float score = axk.dot_f32(qv, kj, hd) * scale;
                    if (cap > 0.0f) score = cap * std::tanh(score / cap);
                    s[std::size_t(g) * width + (j - begin)] = score;
                }
            }
            for (int g = 0; g < group; ++g) {
                float* sg = s + std::size_t(g) * width;
                float max_score = -std::numeric_limits<float>::infinity();
                for (int j = 0; j < width; ++j) max_score = std::max(max_score, sg[j]);
                float sum = 0.0f;
                for (int j = 0; j < width; ++j) {
                    const float e = std::exp(sg[j] - max_score);
                    sg[j] = e;
                    sum += e;
                }
                const float inv_sum = 1.0f / sum;
                for (int j = 0; j < width; ++j) sg[j] *= inv_sum;
                float* o = out + (std::size_t(t) * nh + kvh * group + g) * hd;
                std::fill(o, o + hd, 0.0f);
            }
            for (int j = begin; j < limit; ++j) {
                const float* vj;
                if (kvq) {
                    kv_.read_v(layer, kvh, j, vbuf.data());
                    vj = vbuf.data();
                } else {
                    vj = kv_.v_row(layer, kvh, 0) + std::size_t(j) * hd;
                }
                for (int g = 0; g < group; ++g) {
                    float* o = out + (std::size_t(t) * nh + kvh * group + g) * hd;
                    axk.axpy_f32(o, vj, s[std::size_t(g) * width + (j - begin)], hd);
                }
            }
        }
    }
    }
}

namespace {

bool moe_grouped_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("VIC_MOE_GROUPED");
        return !(v != nullptr && (v[0] == '0' || v[0] == 'n' || v[0] == 'N'));
    }();
    return enabled;
}

// The gated activation every MLP block uses: out = act(gate) * up, in place on
// `up`. Shared so the dense and the MoE path cannot drift apart.
void gated_activation(const ArchFeatures& f, float* gate, float* up, int count) {
    for (int i = 0; i < count; ++i) {
        const float g = gate[i];
        float a;
        switch (f.act) {
            case Act::Gelu: a = 0.5f * g * (1.0f + std::erf(g * 0.70710678f)); break;
            case Act::GeluTanh: {
                const float c = 0.7978845608f * (g + 0.044715f * g * g * g);
                a = 0.5f * g * (1.0f + std::tanh(c));
                break;
            }
            case Act::ReluSqr: a = g > 0.0f ? g * g : 0.0f; break;
            default: a = g / (1.0f + std::exp(-g)); break;
        }
        up[i] = a * up[i];
    }
}

}  // namespace

// Sparse mixture of experts: a linear router picks `experts_per_tok` experts
// per token and their gated MLPs are combined with the router weights.
void LlamaRuntime::moe_mlp(int layer, const float* h, int n, float* out) {
    const ArchFeatures& f = cfg_.features;
    const int H = cfg_.hidden_size;
    const int E = f.num_experts;
    const int k = std::min(f.experts_per_tok, E);
    const int width = cfg_.moe_width();
    const std::string base = "model.layers." + std::to_string(layer) + ".mlp.";
    router_.assign(std::size_t(n) * std::size_t(E), 0.0f);
    model_->linear(base + "router.weight", h, n, router_.data());
    std::vector<std::pair<float, int>> scores(static_cast<std::size_t>(E), {0.0f, 0});

    // Route every token once. `rank[t * k + i]` is the expert chosen at rank i,
    // which is also the order the contributions are summed in below.
    std::vector<int> rank_expert(static_cast<std::size_t>(n) * std::size_t(k), 0);
    std::vector<float> rank_weight(rank_expert.size(), 0.0f);
    std::vector<std::vector<std::pair<int, int>>> by_expert(static_cast<std::size_t>(E));
    for (int t = 0; t < n; ++t) {
        const float* r = router_.data() + std::size_t(t) * E;
        float max_logit = -std::numeric_limits<float>::infinity();
        for (int e = 0; e < E; ++e) max_logit = std::max(max_logit, r[e]);
        float sum = 0.0f;
        for (int e = 0; e < E; ++e) {
            const float p = std::exp(r[e] - max_logit);
            scores[std::size_t(e)] = {p, e};
            sum += p;
        }
        for (int e = 0; e < E; ++e) scores[std::size_t(e)].first /= sum;
        std::partial_sort(scores.begin(), scores.begin() + k, scores.end(),
                          [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                              return a.first > b.first;
                          });
        float weight_sum = 0.0f;
        for (int i = 0; i < k; ++i) weight_sum += scores[std::size_t(i)].first;
        for (int i = 0; i < k; ++i) {
            float weight = scores[std::size_t(i)].first;
            if (f.moe_norm_topk && weight_sum > 0.0f) weight /= weight_sum;
            const std::size_t slot = std::size_t(t) * k + i;
            rank_expert[slot] = scores[std::size_t(i)].second;
            rank_weight[slot] = weight;
            by_expert[std::size_t(rank_expert[slot])].push_back({t, i});
        }
    }

    // Decode (one token) is a handful of GEMVs; batching it would only add
    // gather/scatter traffic. VIC_MOE_GROUPED=0 keeps the per-token path for
    // every prefill, which is what the grouped path is measured against.
    if (n == 1 || !moe_grouped_enabled()) {
        expert_gate_.resize(std::size_t(width));
        expert_up_.resize(std::size_t(width));
        expert_out_.resize(std::size_t(H));
        for (int t = 0; t < n; ++t) {
            const float* ht = h + std::size_t(t) * H;
            float* dst = out + std::size_t(t) * H;
            std::fill(dst, dst + H, 0.0f);
            for (int i = 0; i < k; ++i) {
                const int expert = rank_expert[std::size_t(t) * k + i];
                const std::string ex = base + "experts." + std::to_string(expert) + ".";
                model_->linear(ex + "gate_proj.weight", ht, 1, expert_gate_.data());
                model_->linear(ex + "up_proj.weight", ht, 1, expert_up_.data());
                gated_activation(f, expert_gate_.data(), expert_up_.data(), width);
                model_->linear(ex + "down_proj.weight", expert_up_.data(), 1, expert_out_.data());
                const float weight = rank_weight[std::size_t(t) * k + i];
                for (int j = 0; j < H; ++j) dst[j] += weight * expert_out_[std::size_t(j)];
            }
        }
        return;
    }

    // Prefill: group the tokens that share an expert and run one GEMM per
    // expert, so its weights are unpacked and streamed once instead of once per
    // token. Each (token, rank) pair is written exactly once, so the partials
    // summed below reproduce the per-token accumulation order.
    std::vector<float> partial(static_cast<std::size_t>(n) * std::size_t(k) * std::size_t(H), 0.0f);
    std::vector<float> gathered;
    std::vector<float> e_gate, e_up, e_down;
    for (int e = 0; e < E; ++e) {
        const auto& members = by_expert[std::size_t(e)];
        if (members.empty()) continue;
        const int m = static_cast<int>(members.size());
        gathered.resize(std::size_t(m) * std::size_t(H));
        for (int i = 0; i < m; ++i) {
            const float* src = h + std::size_t(members[std::size_t(i)].first) * H;
            std::copy(src, src + H, gathered.begin() + std::ptrdiff_t(std::size_t(i) * H));
        }
        const std::string ex = base + "experts." + std::to_string(e) + ".";
        e_gate.assign(std::size_t(m) * std::size_t(width), 0.0f);
        e_up.assign(e_gate.size(), 0.0f);
        model_->linear(ex + "gate_proj.weight", gathered.data(), m, e_gate.data());
        model_->linear(ex + "up_proj.weight", gathered.data(), m, e_up.data());
        for (int i = 0; i < m; ++i) {
            gated_activation(f, e_gate.data() + std::size_t(i) * width, e_up.data() + std::size_t(i) * width,
                             width);
        }
        e_down.assign(std::size_t(m) * std::size_t(H), 0.0f);
        model_->linear(ex + "down_proj.weight", e_up.data(), m, e_down.data());
        for (int i = 0; i < m; ++i) {
            const int t = members[std::size_t(i)].first;
            const int rank = members[std::size_t(i)].second;
            const float weight = rank_weight[std::size_t(t) * k + rank];
            const float* src = e_down.data() + std::size_t(i) * H;
            float* dst = partial.data() + (std::size_t(t) * k + rank) * H;
            for (int j = 0; j < H; ++j) dst[j] = weight * src[j];
        }
    }
    for (int t = 0; t < n; ++t) {
        float* dst = out + std::size_t(t) * H;
        std::fill(dst, dst + H, 0.0f);
        for (int i = 0; i < k; ++i) {
            const float* src = partial.data() + (std::size_t(t) * k + i) * H;
            for (int j = 0; j < H; ++j) dst[j] += src[j];
        }
    }
}

void LlamaRuntime::forward(const std::int32_t* ids, int n, float* logits, bool all_positions) {
    if (n <= 0) return;
    if (pos_ + n > ctx_) {
        throw VicError("context length exceeded: " + std::to_string(pos_ + n) + " > " + std::to_string(ctx_));
    }
    const ArchFeatures& f = cfg_.features;
    const int H = cfg_.hidden_size;
    const int nh = cfg_.num_heads;
    const int nkv = cfg_.num_kv_heads;
    const int hd = cfg_.head_dim;
    const int ff = cfg_.intermediate_size;
    const int q_dim = cfg_.q_dim();
    const int kv_dim = cfg_.kv_dim();
    const bool moe = f.moe();
    const int mlp_width = moe ? cfg_.moe_width() : ff;

    ensure_kv_capacity(pos_ + n);
    const std::size_t nsz = static_cast<std::size_t>(n);
    x_.resize(nsz * H);
    h_.resize(nsz * H);
    q_.resize(nsz * q_dim);
    k_.resize(nsz * kv_dim);
    v_.resize(nsz * kv_dim);
    attn_.resize(nsz * q_dim);
    proj_.resize(nsz * std::max(std::max(q_dim, H), mlp_width));
    gate_.resize(nsz * mlp_width);
    up_.resize(nsz * mlp_width);
    scratch_bytes_ = (x_.size() + h_.size() + q_.size() + k_.size() + v_.size() + attn_.size() + proj_.size() +
                      gate_.size() + up_.size()) *
                         sizeof(float) +
                     kv_.bytes() + rope_cos_.size() * sizeof(float) * 2 +
                     router_.size() * sizeof(float) + (expert_gate_.size() + expert_up_.size() + expert_out_.size()) *
                                                         sizeof(float);

    model_->embedding_rows("model.embed_tokens.weight", ids, n, x_.data());
    if (f.embed_scale != 0.0f) {
        for (std::size_t i = 0; i < nsz * H; ++i) x_[i] *= f.embed_scale;
    }

    const auto add_bias = [&](const std::string& name, float* dst, int rows, int width) {
        if (!model_->has(name)) return;
        const std::vector<float>& b = norm_weight(name);
        for (int t = 0; t < rows; ++t) {
            float* row = dst + std::size_t(t) * width;
            for (int i = 0; i < width; ++i) row[i] += b[std::size_t(i)];
        }
    };
    // Per-head RMSNorm (Qwen3, Gemma3) runs before RoPE, on each head vector.
    const auto head_norm = [&](float* data, int rows, int heads, const std::string& name) {
        const std::vector<float>& w = norm_weight(name);
        const float offset = f.norm_offset ? 1.0f : 0.0f;
        for (int t = 0; t < rows; ++t) {
            for (int h = 0; h < heads; ++h) {
                float* head = data + (std::size_t(t) * heads + h) * hd;
                float sum = 0.0f;
                for (int i = 0; i < hd; ++i) sum += head[i] * head[i];
                const float inv = 1.0f / std::sqrt(sum / float(hd) + cfg_.rms_eps);
                for (int i = 0; i < hd; ++i) head[i] = head[i] * inv * (offset + w[std::size_t(i)]);
            }
        }
    };
    const auto apply_act = [&](int count) { gated_activation(f, gate_.data(), up_.data(), count); };

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        const auto& attn_norm = norm_weight(b + ".input_layernorm.weight");
        rms_norm(x_.data(), n, attn_norm.data(), h_.data());

        model_->linear(b + ".self_attn.q_proj.weight", h_.data(), n, q_.data());
        model_->linear(b + ".self_attn.k_proj.weight", h_.data(), n, k_.data());
        model_->linear(b + ".self_attn.v_proj.weight", h_.data(), n, v_.data());
        if (f.bias_attn) {
            add_bias(b + ".self_attn.q_proj.bias", q_.data(), n, q_dim);
            add_bias(b + ".self_attn.k_proj.bias", k_.data(), n, kv_dim);
            add_bias(b + ".self_attn.v_proj.bias", v_.data(), n, kv_dim);
        }
        if (f.qk_norm) {
            head_norm(q_.data(), n, nh, b + ".self_attn.q_norm.weight");
            head_norm(k_.data(), n, nkv, b + ".self_attn.k_norm.weight");
        }

        rope(q_.data(), n, nh, hd, pos_);
        rope(k_.data(), n, nkv, hd, pos_);

        for (int t = 0; t < n; ++t) {
            for (int kh = 0; kh < nkv; ++kh) {
                const std::size_t src = (std::size_t(t) * nkv + kh) * hd;
                kv_.write_k(l, kh, pos_ + t, k_.data() + src);
                kv_.write_v(l, kh, pos_ + t, v_.data() + src);
            }
        }

        attention(l, q_.data(), n, attn_.data());
        model_->linear(b + ".self_attn.o_proj.weight", attn_.data(), n, proj_.data());
        if (f.bias_o) add_bias(b + ".self_attn.o_proj.bias", proj_.data(), n, H);
        if (f.sandwich_norms) {
            // Gemma normalises each sublayer output before the residual add.
            rms_norm(proj_.data(), n, norm_weight(b + ".post_attention_layernorm.weight").data(), proj_.data());
        }
        for (std::size_t i = 0; i < nsz * H; ++i) x_[i] += proj_[i];

        const std::string ff_norm =
            f.sandwich_norms ? b + ".pre_feedforward_layernorm.weight" : b + ".post_attention_layernorm.weight";
        rms_norm(x_.data(), n, norm_weight(ff_norm).data(), h_.data());
        if (moe) {
            moe_mlp(l, h_.data(), n, proj_.data());
        } else {
            model_->linear(b + ".mlp.gate_proj.weight", h_.data(), n, gate_.data());
            model_->linear(b + ".mlp.up_proj.weight", h_.data(), n, up_.data());
            if (f.bias_mlp) {
                add_bias(b + ".mlp.gate_proj.bias", gate_.data(), n, ff);
                add_bias(b + ".mlp.up_proj.bias", up_.data(), n, ff);
            }
            apply_act(n * ff);
            model_->linear(b + ".mlp.down_proj.weight", up_.data(), n, proj_.data());
            if (f.bias_mlp) add_bias(b + ".mlp.down_proj.bias", proj_.data(), n, H);
        }
        if (f.sandwich_norms) {
            rms_norm(proj_.data(), n, norm_weight(b + ".post_feedforward_layernorm.weight").data(), proj_.data());
        }
        for (std::size_t i = 0; i < nsz * H; ++i) x_[i] += proj_[i];
    }

    const auto& final_norm = norm_weight("model.norm.weight");
    rms_norm(x_.data(), n, final_norm.data(), h_.data());

    const int rows = all_positions ? n : 1;
    const float* src = all_positions ? h_.data() : h_.data() + std::size_t(n - 1) * H;
    model_->linear(lm_head_name_, src, rows, logits);
    if (f.final_softcap > 0.0f) {
        const float cap = f.final_softcap;
        for (std::size_t i = 0; i < std::size_t(rows) * std::size_t(cfg_.vocab_size); ++i) {
            logits[i] = cap * std::tanh(logits[i] / cap);
        }
    }

    pos_ += n;
}

PerplexityResult perplexity(VicModel& model, const std::vector<std::int32_t>& ids, int window,
                            const KvOptions& kv) {
    PerplexityResult out;
    out.total = static_cast<long long>(ids.size());
    if (ids.size() < 2) return out;
    LlamaRuntime runtime(&model, window, kv);
    const int vocab = runtime.config().vocab_size;
    for (std::int32_t id : ids) {
        if (id < 0 || id >= vocab) throw VicError("token id " + std::to_string(id) + " is outside the model's " +
                                                  std::to_string(vocab) + "-token vocabulary");
    }
    std::vector<float> logits(static_cast<std::size_t>(window) * static_cast<std::size_t>(vocab));
    double nll = 0.0;
    for (std::size_t start = 0; start + 1 < ids.size(); start += static_cast<std::size_t>(window)) {
        const std::size_t end = std::min(ids.size(), start + static_cast<std::size_t>(window));
        const int n = static_cast<int>(end - start);
        runtime.reset();
        runtime.forward(ids.data() + start, n, logits.data(), true);
        for (int i = 0; i + 1 < n; ++i) {
            const float* row = logits.data() + static_cast<std::size_t>(i) * static_cast<std::size_t>(vocab);
            const std::int32_t target = ids[start + static_cast<std::size_t>(i) + 1];
            double max = row[0];
            for (int v = 1; v < vocab; ++v) max = std::max(max, double(row[v]));
            double sum = 0.0;
            for (int v = 0; v < vocab; ++v) sum += std::exp(double(row[v]) - max);
            nll += (max + std::log(sum)) - double(row[target]);
            ++out.scored;
        }
    }
    if (out.scored > 0) {
        out.loss = nll / double(out.scored);
        out.perplexity = std::exp(out.loss);
    }
    return out;
}

namespace {

std::int32_t sample_from_logits(float* logits, int vocab, const SampleOptions& opt,
                                const std::vector<std::int32_t>& history, std::mt19937_64& rng) {
    if (opt.repetition_penalty != 1.0f && !history.empty()) {
        const int take = std::min<int>(opt.repetition_last_n, static_cast<int>(history.size()));
        std::set<std::int32_t> recent(history.end() - take, history.end());
        for (std::int32_t id : recent) {
            if (id < 0 || id >= vocab) continue;
            float& v = logits[id];
            v = (v > 0.0f) ? v / opt.repetition_penalty : v * opt.repetition_penalty;
        }
    }
    if (opt.temperature <= 0.0f) return argmax(logits, vocab);

    for (int i = 0; i < vocab; ++i) logits[i] /= opt.temperature;

    std::vector<std::int32_t> candidates(vocab);
    std::iota(candidates.begin(), candidates.end(), 0);
    int keep = vocab;
    if (opt.top_k > 0 && opt.top_k < vocab) {
        std::partial_sort(candidates.begin(), candidates.begin() + opt.top_k, candidates.end(),
                          [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
        keep = opt.top_k;
    } else {
        std::sort(candidates.begin(), candidates.end(),
                  [&](std::int32_t a, std::int32_t b) { return logits[a] > logits[b]; });
    }

    double max_logit = logits[candidates[0]];
    double sum = 0.0;
    std::vector<double> probs(static_cast<std::size_t>(keep));
    for (int i = 0; i < keep; ++i) {
        const double p = std::exp(double(logits[candidates[i]]) - max_logit);
        probs[std::size_t(i)] = p;
        sum += p;
    }
    int cutoff = keep;
    if (opt.top_p > 0.0f && opt.top_p < 1.0f) {
        double cumulative = 0.0;
        for (int i = 0; i < keep; ++i) {
            cumulative += probs[std::size_t(i)] / sum;
            if (cumulative >= opt.top_p) {
                cutoff = i + 1;
                break;
            }
        }
    }
    double kept_sum = 0.0;
    for (int i = 0; i < cutoff; ++i) kept_sum += probs[std::size_t(i)];
    std::uniform_real_distribution<double> dist(0.0, kept_sum);
    double r = dist(rng);
    double acc = 0.0;
    for (int i = 0; i < cutoff; ++i) {
        acc += probs[std::size_t(i)];
        if (r <= acc) return candidates[std::size_t(i)];
    }
    return candidates[std::size_t(cutoff - 1)];
}

}  // namespace

std::vector<std::int32_t> LlamaRuntime::generate(
    const std::vector<std::int32_t>& prompt, const SampleOptions& options,
    const std::function<bool(std::int32_t, const std::string&)>& on_token, GenerationStats* stats) {
    if (prompt.empty()) throw VicError("prompt must contain at least one token");
    if (static_cast<int>(prompt.size()) >= ctx_) throw VicError("prompt does not fit in the context window");

    reset();
    std::vector<float> logits(static_cast<std::size_t>(cfg_.vocab_size));
    std::mt19937_64 rng(options.seed);
    std::vector<std::int32_t> generated;
    std::vector<std::int32_t> history = prompt;

    const auto t0 = std::chrono::steady_clock::now();
    forward(prompt.data(), static_cast<int>(prompt.size()), logits.data());
    const auto t1 = std::chrono::steady_clock::now();

    const int budget = std::min<int>(options.max_new_tokens, ctx_ - static_cast<int>(prompt.size()));
    for (int step = 0; step < budget; ++step) {
        const std::int32_t next = sample_from_logits(logits.data(), cfg_.vocab_size, options, history, rng);
        generated.push_back(next);
        history.push_back(next);
        if (on_token != nullptr && !on_token(next, std::string())) break;
        if (std::find(cfg_.eos_ids.begin(), cfg_.eos_ids.end(), next) != cfg_.eos_ids.end()) break;
        if (pos_ + 1 > ctx_) break;
        forward(&next, 1, logits.data());
    }
    const auto t2 = std::chrono::steady_clock::now();

    if (stats != nullptr) {
        stats->prompt_tokens = static_cast<int>(prompt.size());
        stats->generated_tokens = static_cast<int>(generated.size());
        stats->prefill_seconds = std::chrono::duration<double>(t1 - t0).count();
        stats->decode_seconds = std::chrono::duration<double>(t2 - t1).count();
        stats->tokens_per_second =
            stats->decode_seconds > 0 ? double(generated.size()) / stats->decode_seconds : 0.0;
    }
    return generated;
}

}  // namespace vic
