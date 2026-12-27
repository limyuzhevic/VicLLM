#include "ax/ax.hpp"
#include "model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <set>

namespace vic {
namespace {

float silu(float x) { return x / (1.0f + std::exp(-x)); }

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
    if (cfg.arch != "llama") {
        throw UnsupportedModelError("architecture '" + cfg.arch + "' is not supported by VicLLM v1 (only 'llama')");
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

    if (cfg.hidden_size <= 0 || cfg.num_layers <= 0 || cfg.num_heads <= 0 || cfg.intermediate_size <= 0 ||
        cfg.vocab_size <= 0) {
        throw UnsupportedModelError("model config contains non-positive sizes");
    }
    if (cfg.head_dim * cfg.num_heads != cfg.hidden_size) {
        throw UnsupportedModelError("head_dim * num_attention_heads must equal hidden_size");
    }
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
    if (bits_ == 16) {
        const std::uint16_t* src = (is_k ? k_f16_ : v_f16_).data() + row * head_dim_;
        for (int i = 0; i < head_dim_; ++i) dst[i] = half_to_float(src[i]);
        return;
    }
    const std::uint16_t* scales = (is_k ? k_scale_ : v_scale_).data() + row * groups_;
    if (bits_ == 8) {
        const std::int8_t* qb = (is_k ? k_q8_ : v_q8_).data() + row * head_dim_;
        for (int g = 0; g < groups_; ++g) {
            const float s = half_to_float(scales[g]);
            for (int j = 0; j < group_; ++j) dst[g * group_ + j] = float(qb[g * group_ + j]) * s;
        }
    } else {
        const std::uint8_t* qb = (is_k ? k_q4_ : v_q4_).data() + row * (head_dim_ / 2);
        for (int g = 0; g < groups_; ++g) {
            const float s = half_to_float(scales[g]);
            for (int j = 0; j < group_; j += 2) {
                const std::uint8_t byte = qb[g * (group_ / 2) + j / 2];
                dst[g * group_ + j] = float(int(byte & 0x0F) - 8) * s;
                dst[g * group_ + j + 1] = float(int(byte >> 4) - 8) * s;
            }
        }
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

LlamaRuntime::LlamaRuntime(VicModel* model, int ctx, const KvOptions& kv) : model_(model) {
    if (model == nullptr) throw VicError("LlamaRuntime needs an open .vic model");
    cfg_ = config_from_header(model->header());
    ctx_ = (ctx > 0) ? std::min(ctx, cfg_.max_ctx) : std::min(2048, cfg_.max_ctx);
    if (ctx_ <= 0) throw VicError("invalid context length");

    const int hd = cfg_.head_dim;
    kv_.configure(kv.bits, kv.group, hd);
    kv_capacity_ = std::min(ctx_, 64);
    kv_.reset(cfg_.num_layers, cfg_.num_kv_heads, kv_capacity_);

    const int half = hd / 2;
    rope_cos_.resize(std::size_t(ctx_) * half);
    rope_sin_.resize(std::size_t(ctx_) * half);
    for (int p = 0; p < ctx_; ++p) {
        for (int i = 0; i < half; ++i) {
            const double freq = std::pow(double(cfg_.rope_theta), -2.0 * i / double(hd));
            const double angle = double(p) * freq;
            rope_cos_[std::size_t(p) * half + i] = static_cast<float>(std::cos(angle));
            rope_sin_[std::size_t(p) * half + i] = static_cast<float>(std::sin(angle));
        }
    }

    std::vector<std::string> required = {"model.embed_tokens.weight"};
    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        required.push_back(b + ".input_layernorm.weight");
        required.push_back(b + ".post_attention_layernorm.weight");
        required.push_back(b + ".self_attn.q_proj.weight");
        required.push_back(b + ".self_attn.k_proj.weight");
        required.push_back(b + ".self_attn.v_proj.weight");
        required.push_back(b + ".self_attn.o_proj.weight");
        required.push_back(b + ".mlp.gate_proj.weight");
        required.push_back(b + ".mlp.up_proj.weight");
        required.push_back(b + ".mlp.down_proj.weight");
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
    ax::kernels().rmsnorm(x, n, cfg_.hidden_size, cfg_.rms_eps, weight, out);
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
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(hd));

    const bool kvq = kv_.quantized();
    VIC_PARALLEL
    {
    std::vector<float> scores(static_cast<std::size_t>(total));
    // Dequantisation scratch for quantised KV rows: [k row | v row].
    std::vector<float> kvbuf(kvq ? std::size_t(2 * hd) : 0);
    VIC_OMP_FOR
    for (int t = 0; t < n; ++t) {
        float* orow = out + std::size_t(t) * nh * hd;
        for (int h = 0; h < nh; ++h) {
            const float* qv = q + (std::size_t(t) * nh + h) * hd;
            const int kvh = h / group;
            const float* kbase = kvq ? nullptr
                                     : kv_.k_row(layer, kvh, 0);
            const float* vbase = kvq ? nullptr
                                     : kv_.v_row(layer, kvh, 0);
            const int limit = pos_ + t + 1;

            float max_score = -std::numeric_limits<float>::infinity();
            for (int j = 0; j < limit; ++j) {
                const float* kj = kbase ? kbase + std::size_t(j) * hd : nullptr;
                if (kvq) {
                    kv_.read_k(layer, kvh, j, kvbuf.data());
                    kj = kvbuf.data();
                }
                float acc = 0.0f;
                for (int d = 0; d < hd; ++d) acc += qv[d] * kj[d];
                scores[std::size_t(j)] = acc * inv_sqrt;
                max_score = std::max(max_score, scores[std::size_t(j)]);
            }
            float sum = 0.0f;
            for (int j = 0; j < limit; ++j) {
                const float e = std::exp(scores[std::size_t(j)] - max_score);
                scores[std::size_t(j)] = e;
                sum += e;
            }
            const float inv_sum = 1.0f / sum;
            float* o = orow + std::size_t(h) * hd;
            for (int d = 0; d < hd; ++d) o[d] = 0.0f;
            for (int j = 0; j < limit; ++j) {
                const float p = scores[std::size_t(j)] * inv_sum;
                const float* vj = vbase ? vbase + std::size_t(j) * hd : nullptr;
                if (kvq) {
                    kv_.read_v(layer, kvh, j, kvbuf.data() + hd);
                    vj = kvbuf.data() + hd;
                }
                for (int d = 0; d < hd; ++d) o[d] += p * vj[d];
            }
        }
    }
    }
}

void LlamaRuntime::forward(const std::int32_t* ids, int n, float* logits, bool all_positions) {
    if (n <= 0) return;
    if (pos_ + n > ctx_) {
        throw VicError("context length exceeded: " + std::to_string(pos_ + n) + " > " + std::to_string(ctx_));
    }
    const int H = cfg_.hidden_size;
    const int nh = cfg_.num_heads;
    const int nkv = cfg_.num_kv_heads;
    const int hd = cfg_.head_dim;
    const int ff = cfg_.intermediate_size;
    const int q_dim = nh * hd;
    const int kv_dim = nkv * hd;

    ensure_kv_capacity(pos_ + n);
    const std::size_t nsz = static_cast<std::size_t>(n);
    x_.resize(nsz * H);
    h_.resize(nsz * H);
    q_.resize(nsz * q_dim);
    k_.resize(nsz * kv_dim);
    v_.resize(nsz * kv_dim);
    attn_.resize(nsz * H);
    proj_.resize(nsz * std::max(q_dim, H));
    gate_.resize(nsz * ff);
    up_.resize(nsz * ff);
    act_.resize(nsz * ff);
    scratch_bytes_ = (x_.size() + h_.size() + q_.size() + k_.size() + v_.size() + attn_.size() + proj_.size() +
                      gate_.size() + up_.size() + act_.size()) *
                         sizeof(float) +
                     kv_.bytes() + rope_cos_.size() * sizeof(float) * 2;

    model_->embedding_rows("model.embed_tokens.weight", ids, n, x_.data());

    for (int l = 0; l < cfg_.num_layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        const auto& attn_norm = norm_weight(b + ".input_layernorm.weight");
        rms_norm(x_.data(), n, attn_norm.data(), h_.data());

        model_->linear(b + ".self_attn.q_proj.weight", h_.data(), n, q_.data());
        model_->linear(b + ".self_attn.k_proj.weight", h_.data(), n, k_.data());
        model_->linear(b + ".self_attn.v_proj.weight", h_.data(), n, v_.data());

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
        for (std::size_t i = 0; i < nsz * H; ++i) x_[i] += proj_[i];

        const auto& post_norm = norm_weight(b + ".post_attention_layernorm.weight");
        rms_norm(x_.data(), n, post_norm.data(), h_.data());
        model_->linear(b + ".mlp.gate_proj.weight", h_.data(), n, gate_.data());
        model_->linear(b + ".mlp.up_proj.weight", h_.data(), n, up_.data());
        for (std::size_t i = 0; i < nsz * ff; ++i) act_[i] = silu(gate_[i]) * up_[i];
        model_->linear(b + ".mlp.down_proj.weight", act_.data(), n, proj_.data());
        for (std::size_t i = 0; i < nsz * H; ++i) x_[i] += proj_[i];
    }

    const auto& final_norm = norm_weight("model.norm.weight");
    rms_norm(x_.data(), n, final_norm.data(), h_.data());

    const int rows = all_positions ? n : 1;
    const float* src = all_positions ? h_.data() : h_.data() + std::size_t(n - 1) * H;
    model_->linear(lm_head_name_, src, rows, logits);

    pos_ += n;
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
    const std::function<void(std::int32_t, const std::string&)>& on_token, GenerationStats* stats) {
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
        if (on_token != nullptr) on_token(next, std::string());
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
