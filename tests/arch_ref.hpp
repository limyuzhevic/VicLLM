// Reference implementations and synthetic checkpoints for the architecture
// tests.
//
// The reference forward pass below is written from the published model
// definitions, in double precision, reading the *checkpoint* tensor names (not
// the canonical ones the runtime uses). It shares no code with the runtime
// beyond the feature flags, so a wrong tensor mapping, a wrong norm offset or a
// wrong activation shows up as a logit mismatch.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "arch.hpp"
#include "json.hpp"

namespace victest {

namespace json = vic::json;
using vic::Act;
using vic::ArchFeatures;
using vic::arch_from_config;

using TensorMap = std::map<std::string, std::vector<float>>;

struct Dims {
    int H = 8;    // hidden_size
    int L = 2;    // layers
    int NH = 2;   // query heads
    int NKV = 1;  // kv heads
    int HD = 4;   // head_dim
    int FF = 12;  // intermediate_size
    int V = 24;   // vocab
    int E = 0;    // experts
};

struct ArchCase {
    std::string model_type;
    json::Value config;
    TensorMap tensors;
    std::map<std::string, std::vector<int>> shapes;
    Dims dims;
};

inline float next_rand(std::uint64_t& state) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return static_cast<float>((state >> 33) & 0xFFFF) / 32768.0f - 1.0f;
}

inline std::vector<float> rnd(std::size_t n, std::uint64_t& s, float scale = 0.08f) {
    std::vector<float> out(n);
    for (auto& v : out) v = next_rand(s) * scale;
    return out;
}

inline std::vector<float> ones(std::size_t n, float value) { return std::vector<float>(n, value); }

// Builds a checkpoint in the layout Hugging Face ships for `model_type`.
inline ArchCase make_case(const std::string& model_type, Dims d, std::uint64_t seed) {
    ArchCase c;
    c.model_type = model_type;
    c.dims = d;
    std::uint64_t s = seed;

    json::Value cfg = json::Value::object_of();
    cfg.set("model_type", json::Value::string_of(model_type));
    cfg.set("hidden_size", json::Value::number_of(d.H));
    cfg.set("num_hidden_layers", json::Value::number_of(d.L));
    cfg.set("num_attention_heads", json::Value::number_of(d.NH));
    cfg.set("num_key_value_heads", json::Value::number_of(d.NKV));
    cfg.set("head_dim", json::Value::number_of(d.HD));
    cfg.set("intermediate_size", json::Value::number_of(d.FF));
    cfg.set("vocab_size", json::Value::number_of(d.V));
    cfg.set("rms_norm_eps", json::Value::number_of(1e-5));
    cfg.set("rope_theta", json::Value::number_of(10000.0));
    cfg.set("max_position_embeddings", json::Value::number_of(64));
    cfg.set("tie_word_embeddings", json::Value::boolean_of(true));
    cfg.set("hidden_act", json::Value::string_of("silu"));
    cfg.set("attention_bias", json::Value::boolean_of(false));

    const bool is_gemma = model_type.rfind("gemma", 0) == 0;
    const bool is_qwen2 = model_type == "qwen2" || model_type == "qwen2_moe";
    const bool is_qwen3 = model_type == "qwen3" || model_type == "qwen3_moe";
    const bool is_moe = model_type == "mixtral" || model_type == "qwen2_moe" || model_type == "qwen3_moe";
    const bool fused_qkv = model_type == "phi3";

    if (model_type == "llama") {
        cfg.set("rope_scaling", json::Value::object_of());
        json::Value scaling = json::Value::object_of();
        scaling.set("rope_type", json::Value::string_of("llama3"));
        scaling.set("factor", json::Value::number_of(4.0));
        scaling.set("low_freq_factor", json::Value::number_of(1.0));
        scaling.set("high_freq_factor", json::Value::number_of(4.0));
        scaling.set("original_max_position_embeddings", json::Value::number_of(8));
        cfg.set("rope_scaling", scaling);
    }
    if (is_gemma) {
        cfg.set("hidden_act", json::Value::string_of("gelu_pytorch_tanh"));
        cfg.set("query_pre_attn_scalar", json::Value::number_of(double(d.HD)));
        if (model_type == "gemma2") {
            cfg.set("attn_logit_softcapping", json::Value::number_of(50.0));
            cfg.set("final_logit_softcapping", json::Value::number_of(30.0));
            cfg.set("sliding_window", json::Value::number_of(2));
        }
        if (model_type == "gemma3_text") {
            cfg.set("sliding_window", json::Value::number_of(2));
        }
    }
    if (is_qwen2) cfg.set("attention_bias", json::Value::boolean_of(true));
    if (is_moe) {
        cfg.set("num_experts", json::Value::number_of(d.E));
        cfg.set("num_experts_per_tok", json::Value::number_of(2));
        cfg.set("moe_intermediate_size", json::Value::number_of(d.FF));
        cfg.set("norm_topk_prob", json::Value::boolean_of(model_type == "qwen3_moe"));
        if (model_type == "mixtral") cfg.set("num_local_experts", json::Value::number_of(d.E));
    }
    c.config = cfg;

    const int q_dim = d.NH * d.HD;
    const int kv_dim = d.NKV * d.HD;
    TensorMap& t = c.tensors;
    auto put = [&](const std::string& name, int rows, int cols, float scale = 0.08f) {
        t[name] = rnd(std::size_t(rows) * std::size_t(cols), s, scale);
        c.shapes[name] = {rows, cols};
    };
    auto put1 = [&](const std::string& name, int n, float value = 1.0f) {
        t[name] = ones(std::size_t(n), value);
        c.shapes[name] = {n};
    };
    put("model.embed_tokens.weight", d.V, d.H);
    put1("model.norm.weight", d.H);

    const bool sandwich = is_gemma;
    const bool qk_norm = is_qwen3 || model_type == "gemma3_text";
    const bool bias_attn = is_qwen2;
    const bool moe = is_moe;
    const bool mixtral = model_type == "mixtral";

    for (int l = 0; l < d.L; ++l) {
        const std::string b = "model.layers." + std::to_string(l) + ".";
        put1(b + "input_layernorm.weight", d.H);
        put1(b + "post_attention_layernorm.weight", d.H);
        if (sandwich) {
            put1(b + "pre_feedforward_layernorm.weight", d.H);
            put1(b + "post_feedforward_layernorm.weight", d.H);
        }
        if (fused_qkv) {
            put(b + "self_attn.qkv_proj.weight", q_dim + 2 * kv_dim, d.H, 0.25f);
        } else {
            put(b + "self_attn.q_proj.weight", q_dim, d.H, 0.25f);
            put(b + "self_attn.k_proj.weight", kv_dim, d.H, 0.25f);
            put(b + "self_attn.v_proj.weight", kv_dim, d.H, 0.25f);
        }
        if (bias_attn) {
            put1(b + "self_attn.q_proj.bias", q_dim, 0.1f);
            put1(b + "self_attn.k_proj.bias", kv_dim, 0.1f);
            put1(b + "self_attn.v_proj.bias", kv_dim, 0.1f);
        }
        if (qk_norm) {
            put1(b + "self_attn.q_norm.weight", d.HD);
            put1(b + "self_attn.k_norm.weight", d.HD);
        }
        put(b + "self_attn.o_proj.weight", d.H, q_dim, 0.25f);
        if (moe) {
            const std::string mb = mixtral ? b + "block_sparse_moe." : b + "mlp.";
            put(mb + "gate.weight", d.E, d.H, 0.5f);
            for (int e = 0; e < d.E; ++e) {
                const std::string ex = mixtral ? mb + "experts." + std::to_string(e) + "."
                                               : mb + "experts." + std::to_string(e) + ".";
                if (mixtral) {
                    put(ex + "w1.weight", d.FF, d.H, 0.25f);
                    put(ex + "w3.weight", d.FF, d.H, 0.25f);
                    put(ex + "w2.weight", d.H, d.FF, 0.25f);
                } else {
                    put(ex + "gate_proj.weight", d.FF, d.H, 0.25f);
                    put(ex + "up_proj.weight", d.FF, d.H, 0.25f);
                    put(ex + "down_proj.weight", d.H, d.FF, 0.25f);
                }
            }
        } else if (model_type == "phi3") {
            put(b + "mlp.gate_up_proj.weight", 2 * d.FF, d.H, 0.25f);
            put(b + "mlp.down_proj.weight", d.H, d.FF, 0.25f);
        } else {
            put(b + "mlp.gate_proj.weight", d.FF, d.H, 0.25f);
            put(b + "mlp.up_proj.weight", d.FF, d.H, 0.25f);
            put(b + "mlp.down_proj.weight", d.H, d.FF, 0.25f);
        }
    }
    // Tied embeddings: no lm_head in the checkpoint at all.
    return c;
}

// ------------------------------------------------------------ reference math

namespace ref {

inline const std::vector<float>& at(const TensorMap& t, const std::string& name) {
    auto it = t.find(name);
    if (it == t.end()) throw std::runtime_error("reference: missing tensor " + name);
    return it->second;
}

using Vec = std::vector<double>;

inline Vec matvec(const std::vector<float>& w, int rows, int cols, const Vec& x) {
    Vec y(std::size_t(rows), 0.0);
    for (int r = 0; r < rows; ++r) {
        double acc = 0.0;
        for (int i = 0; i < cols; ++i) acc += double(w[std::size_t(r) * cols + i]) * x[std::size_t(i)];
        y[std::size_t(r)] = acc;
    }
    return y;
}

// Row slice of a packed matrix: rows [first, first+count).
inline std::vector<float> rows(const std::vector<float>& w, int first, int count, int cols) {
    return std::vector<float>(w.begin() + std::ptrdiff_t(first) * cols,
                              w.begin() + std::ptrdiff_t(first + count) * cols);
}

inline Vec rmsnorm(const Vec& x, const std::vector<float>& w, double eps, bool offset) {
    double sum = 0.0;
    for (double v : x) sum += v * v;
    const double inv = 1.0 / std::sqrt(sum / double(x.size()) + eps);
    Vec out(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double scale = offset ? 1.0 + double(w[i]) : double(w[i]);
        out[i] = x[i] * inv * scale;
    }
    return out;
}

inline double activate(double g, Act act) {
    switch (act) {
        case Act::Gelu: return 0.5 * g * (1.0 + std::erf(g * 0.7071067811865476));
        case Act::GeluTanh: {
            const double c = 0.7978845608028654 * (g + 0.044715 * g * g * g);
            return 0.5 * g * (1.0 + std::tanh(c));
        }
        case Act::ReluSqr: return g > 0.0 ? g * g : 0.0;
        default: return g / (1.0 + std::exp(-g));
    }
}

inline void rope(std::vector<double>& vec, int heads, int head_dim, int pos, const Vec& freq) {
    const int half = head_dim / 2;
    for (int h = 0; h < heads; ++h) {
        double* v = vec.data() + std::size_t(h) * head_dim;
        for (int i = 0; i < half; ++i) {
            const double angle = double(pos) * freq[std::size_t(i)];
            const double c = std::cos(angle), s = std::sin(angle);
            const double a = v[i], b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = b * c + a * s;
        }
    }
}

inline Vec frequencies(int head_dim, double theta, const ArchFeatures& f) {
    const int half = head_dim / 2;
    Vec out(static_cast<std::size_t>(half), 0.0);
    for (int i = 0; i < half; ++i) {
        double freq = std::pow(theta, -2.0 * i / double(head_dim));
        if (f.rope_type == "linear" && f.rope_factor > 1.0f) {
            freq /= double(f.rope_factor);
        } else if (f.rope_type == "llama3" && f.rope_factor > 1.0f) {
            const double orig = double(f.rope_orig_ctx);
            const double low = double(f.rope_low), high = double(f.rope_high);
            const double wavelen = 2.0 * 3.14159265358979323846 / freq;
            if (wavelen > orig / low) {
                freq /= double(f.rope_factor);
            } else if (wavelen >= orig / high) {
                const double smooth = (orig / wavelen - low) / (high - low);
                freq = (1.0 - smooth) * freq / double(f.rope_factor) + smooth * freq;
            }
        }
        out[std::size_t(i)] = freq;
    }
    return out;
}

}  // namespace ref

// Runs the whole stack the way the family defines it and returns logits.
// `all_positions` mirrors the runtime: either every row or only the last.
inline std::vector<double> ref_logits(const ArchCase& c, const std::vector<int>& ids, bool all_positions) {
    const Dims d = c.dims;
    const TensorMap& t = c.tensors;
    ArchFeatures f;
    std::string err;
    if (!arch_from_config(c.config, &f, &err)) throw std::runtime_error("reference: " + err);

    const int H = d.H, HD = d.HD, NH = d.NH, NKV = d.NKV, FF = d.FF, V = d.V;
    const int q_dim = NH * HD, kv_dim = NKV * HD;
    const int n = int(ids.size());
    const double eps = 1e-5;
    const double scale = f.attn_scale > 0.0f ? double(f.attn_scale) : 1.0 / std::sqrt(double(HD));
    const bool mixtral = c.model_type == "mixtral";
    const bool phi3 = c.model_type == "phi3";

    // embeddings, with Gemma's normaliser
    std::vector<ref::Vec> x(static_cast<std::size_t>(n), ref::Vec{});
    for (int i = 0; i < n; ++i) {
        const float* row = ref::at(t, "model.embed_tokens.weight").data() + std::size_t(ids[std::size_t(i)]) * H;
        ref::Vec e(row, row + H);
        if (f.embed_scale != 0.0f) {
            for (auto& v : e) v *= double(f.embed_scale);
        }
        x[std::size_t(i)] = e;
    }

    const ref::Vec freq = ref::frequencies(HD, c.config.find("rope_theta")->number, f);

    for (int l = 0; l < d.L; ++l) {
        const std::string b = "model.layers." + std::to_string(l) + ".";
        const bool local = f.sliding_window > 0 && f.local_layer(l);
        std::vector<ref::Vec> k_cache, v_cache;
        std::vector<ref::Vec> out(static_cast<std::size_t>(n), ref::Vec{});

        std::vector<float> qkv_w;
        if (phi3) qkv_w = ref::at(t, b + "self_attn.qkv_proj.weight");

        for (int i = 0; i < n; ++i) {
            const ref::Vec h = ref::rmsnorm(x[std::size_t(i)], ref::at(t, b + "input_layernorm.weight"), eps,
                                            f.norm_offset);
            ref::Vec q, k, v;
            if (phi3) {
                const auto wq = ref::rows(qkv_w, 0, q_dim, H);
                const auto wk = ref::rows(qkv_w, q_dim, kv_dim, H);
                const auto wv = ref::rows(qkv_w, q_dim + kv_dim, kv_dim, H);
                q = ref::matvec(wq, q_dim, H, h);
                k = ref::matvec(wk, kv_dim, H, h);
                v = ref::matvec(wv, kv_dim, H, h);
            } else {
                q = ref::matvec(ref::at(t, b + "self_attn.q_proj.weight"), q_dim, H, h);
                k = ref::matvec(ref::at(t, b + "self_attn.k_proj.weight"), kv_dim, H, h);
                v = ref::matvec(ref::at(t, b + "self_attn.v_proj.weight"), kv_dim, H, h);
            }
            if (f.bias_attn && !phi3) {
                const auto bq = ref::at(t, b + "self_attn.q_proj.bias");
                const auto bk = ref::at(t, b + "self_attn.k_proj.bias");
                const auto bv = ref::at(t, b + "self_attn.v_proj.bias");
                for (int j = 0; j < q_dim; ++j) q[std::size_t(j)] += bq[std::size_t(j)];
                for (int j = 0; j < kv_dim; ++j) {
                    k[std::size_t(j)] += bk[std::size_t(j)];
                    v[std::size_t(j)] += bv[std::size_t(j)];
                }
            }
            if (f.qk_norm) {
                for (int hd = 0; hd < NH; ++hd) {
                    ref::Vec head(q.begin() + hd * HD, q.begin() + (hd + 1) * HD);
                    head = ref::rmsnorm(head, ref::at(t, b + "self_attn.q_norm.weight"), eps, f.norm_offset);
                    std::copy(head.begin(), head.end(), q.begin() + hd * HD);
                }
                for (int hd = 0; hd < NKV; ++hd) {
                    ref::Vec head(k.begin() + hd * HD, k.begin() + (hd + 1) * HD);
                    head = ref::rmsnorm(head, ref::at(t, b + "self_attn.k_norm.weight"), eps, f.norm_offset);
                    std::copy(head.begin(), head.end(), k.begin() + hd * HD);
                }
            }
            ref::rope(q, NH, HD, i, freq);
            ref::rope(k, NKV, HD, i, freq);
            k_cache.push_back(k);
            v_cache.push_back(v);

            ref::Vec attn(std::size_t(q_dim), 0.0);
            const int begin = local ? std::max(0, i + 1 - f.sliding_window) : 0;
            for (int head = 0; head < NH; ++head) {
                const int kvh = head / (NH / NKV);
                std::vector<double> scores(std::size_t(i + 1 - begin));
                double max_score = -1e300;
                for (int j = begin; j <= i; ++j) {
                    double acc = 0.0;
                    for (int e = 0; e < HD; ++e) {
                        acc += q[std::size_t(head) * HD + e] * k_cache[std::size_t(j)][std::size_t(kvh) * HD + e];
                    }
                    acc *= scale;
                    if (f.attn_softcap > 0.0f) {
                        acc = double(f.attn_softcap) * std::tanh(acc / double(f.attn_softcap));
                    }
                    scores[std::size_t(j - begin)] = acc;
                    max_score = std::max(max_score, acc);
                }
                double sum = 0.0;
                for (auto& s : scores) {
                    s = std::exp(s - max_score);
                    sum += s;
                }
                for (int j = begin; j <= i; ++j) {
                    const double p = scores[std::size_t(j - begin)] / sum;
                    for (int e = 0; e < HD; ++e) {
                        attn[std::size_t(head) * HD + e] += p * v_cache[std::size_t(j)][std::size_t(kvh) * HD + e];
                    }
                }
            }
            ref::Vec proj = ref::matvec(ref::at(t, b + "self_attn.o_proj.weight"), H, q_dim, attn);
            if (f.sandwich_norms) {
                proj = ref::rmsnorm(proj, ref::at(t, b + "post_attention_layernorm.weight"), eps, f.norm_offset);
            }
            ref::Vec x1(H);
            for (int j = 0; j < H; ++j) x1[std::size_t(j)] = x[std::size_t(i)][std::size_t(j)] + proj[std::size_t(j)];

            const std::string ff_norm =
                f.sandwich_norms ? b + "pre_feedforward_layernorm.weight" : b + "post_attention_layernorm.weight";
            const ref::Vec h2 = ref::rmsnorm(x1, ref::at(t, ff_norm), eps, f.norm_offset);

            ref::Vec mlp(std::size_t(H), 0.0);
            if (f.moe()) {
                const std::string mb = mixtral ? b + "block_sparse_moe." : b + "mlp.";
                const ref::Vec logits = ref::matvec(ref::at(t, mb + "gate.weight"), d.E, H, h2);
                double max_logit = -1e300;
                for (double v : logits) max_logit = std::max(max_logit, v);
                std::vector<double> probs(logits.size());
                double sum = 0.0;
                for (std::size_t e = 0; e < logits.size(); ++e) {
                    probs[e] = std::exp(logits[e] - max_logit);
                    sum += probs[e];
                }
                for (auto& p : probs) p /= sum;
                std::vector<int> order(probs.size());
                for (std::size_t e = 0; e < order.size(); ++e) order[e] = int(e);
                std::partial_sort(order.begin(), order.begin() + f.experts_per_tok, order.end(),
                                  [&](int a, int b2) { return probs[std::size_t(a)] > probs[std::size_t(b2)]; });
                double weight_sum = 0.0;
                for (int i2 = 0; i2 < f.experts_per_tok; ++i2) weight_sum += probs[std::size_t(order[std::size_t(i2)])];
                for (int i2 = 0; i2 < f.experts_per_tok; ++i2) {
                    const int e = order[std::size_t(i2)];
                    double weight = probs[std::size_t(e)];
                    if (f.moe_norm_topk) weight /= weight_sum;
                    const std::string ex = mixtral ? mb + "experts." + std::to_string(e) + "."
                                                   : mb + "experts." + std::to_string(e) + ".";
                    const std::vector<float> gw = ref::at(t, ex + (mixtral ? "w1.weight" : "gate_proj.weight"));
                    const std::vector<float> uw = ref::at(t, ex + (mixtral ? "w3.weight" : "up_proj.weight"));
                    const std::vector<float> dw = ref::at(t, ex + (mixtral ? "w2.weight" : "down_proj.weight"));
                    const ref::Vec gate = ref::matvec(gw, FF, H, h2);
                    const ref::Vec up = ref::matvec(uw, FF, H, h2);
                    ref::Vec act(static_cast<std::size_t>(FF), 0.0);
                    for (int j = 0; j < FF; ++j) {
                        act[std::size_t(j)] = ref::activate(gate[std::size_t(j)], f.act) * up[std::size_t(j)];
                    }
                    const ref::Vec down = ref::matvec(dw, H, FF, act);
                    for (int j = 0; j < H; ++j) mlp[std::size_t(j)] += weight * down[std::size_t(j)];
                }
            } else {
                std::vector<float> gw, uw;
                if (phi3) {
                    const auto packed = ref::at(t, b + "mlp.gate_up_proj.weight");
                    gw = ref::rows(packed, 0, FF, H);
                    uw = ref::rows(packed, FF, FF, H);
                } else {
                    gw = ref::at(t, b + "mlp.gate_proj.weight");
                    uw = ref::at(t, b + "mlp.up_proj.weight");
                }
                const ref::Vec gate = ref::matvec(gw, FF, H, h2);
                const ref::Vec up = ref::matvec(uw, FF, H, h2);
                ref::Vec act(static_cast<std::size_t>(FF), 0.0);
                for (int j = 0; j < FF; ++j) {
                    act[std::size_t(j)] = ref::activate(gate[std::size_t(j)], f.act) * up[std::size_t(j)];
                }
                mlp = ref::matvec(ref::at(t, b + "mlp.down_proj.weight"), H, FF, act);
            }
            if (f.sandwich_norms) {
                mlp = ref::rmsnorm(mlp, ref::at(t, b + "post_feedforward_layernorm.weight"), eps, f.norm_offset);
            }
            ref::Vec x2(H);
            for (int j = 0; j < H; ++j) x2[std::size_t(j)] = x1[std::size_t(j)] + mlp[std::size_t(j)];
            out[std::size_t(i)] = x2;
        }
        x = out;
    }

    // final norm + lm_head (tied to the embeddings)
    std::vector<double> logits;
    const std::vector<float> head = ref::at(t, "model.embed_tokens.weight");
    for (int i = 0; i < n; ++i) {
        if (!all_positions && i != n - 1) continue;
        const ref::Vec h = ref::rmsnorm(x[std::size_t(i)], ref::at(t, "model.norm.weight"), eps, f.norm_offset);
        const ref::Vec row = ref::matvec(head, V, H, h);
        for (double v : row) {
            double value = v;
            if (f.final_softcap > 0.0f) {
                value = double(f.final_softcap) * std::tanh(value / double(f.final_softcap));
            }
            logits.push_back(value);
        }
    }
    return logits;
}

}  // namespace victest
