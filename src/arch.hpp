// Architecture knowledge, shared by the converter and the runtime.
//
// A Hugging Face checkpoint describes itself with config.json fields whose
// meaning drifts from family to family: Gemma scales embeddings and shifts its
// norm weights by one, Qwen2 carries attention biases that Qwen3 dropped,
// Gemma2 sandwiches every block between four norms and caps its logits, Phi-3
// fuses q/k/v into one matrix, Mixtral routes to experts. This header turns
// that variety into one set of feature flags, derives it once at conversion
// time, and stores it in the .vic header so the runtime has no vendor
// knowledge of its own.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

enum class Act { Silu, Gelu, GeluTanh, ReluSqr };

inline const char* act_name(Act act) {
    switch (act) {
        case Act::Gelu: return "gelu";
        case Act::GeluTanh: return "gelu_tanh";
        case Act::ReluSqr: return "relu2";
        default: return "silu";
    }
}

inline bool act_from_name(const std::string& name, Act* out) {
    if (name == "silu" || name == "swish") *out = Act::Silu;
    else if (name == "gelu") *out = Act::Gelu;
    else if (name == "gelu_pytorch_tanh" || name == "gelu_tanh" || name == "gelu_new") *out = Act::GeluTanh;
    else if (name == "relu2" || name == "relu_squared") *out = Act::ReluSqr;
    else return false;
    return true;
}

struct ArchFeatures {
    std::string arch = "llama";  // the HF model_type, kept for display
    Act act = Act::Silu;

    bool norm_offset = false;      // Gemma: x * (1 + w) instead of x * w
    float embed_scale = 0.0f;      // 0 = none, else multiply the embedding rows
    bool bias_attn = false;        // q/k/v projection biases
    bool bias_o = false;           // attention output bias
    bool bias_mlp = false;         // gate/up/down biases
    bool qk_norm = false;          // RMSNorm per head on q and k (Qwen3, Gemma3)
    bool sandwich_norms = false;   // normalise attention/mlp output before the add (Gemma*)
    float attn_softcap = 0.0f;     // Gemma2: cap attention logits
    float final_softcap = 0.0f;    // Gemma2: cap the logits
    float attn_scale = 0.0f;       // 0 = 1/sqrt(head_dim); Gemma2/3 use 1/sqrt(query_pre_attn_scalar)

    std::string rope_type = "none";  // none | linear | llama3 | yarn | dynamic
    float rope_factor = 1.0f;
    float rope_low = 1.0f;   // llama3 low_freq_factor
    float rope_high = 1.0f;  // llama3 high_freq_factor
    int rope_orig_ctx = 0;   // original_max_position_embeddings
    float rope_beta_fast = 32.0f;  // yarn: rotations kept at full frequency
    float rope_beta_slow = 1.0f;   // yarn: rotations that get divided by factor
    float rope_mscale = 0.0f;      // yarn attention factor; 0 = 0.1*ln(factor)+1

    bool fused_qkv = false;     // Phi-3: one qkv_proj matrix
    bool fused_gate_up = false; // Phi-3: one gate_up_proj matrix

    int num_experts = 0;       // > 0 selects the MoE block
    int experts_per_tok = 0;   // top-k routing
    int moe_intermediate = 0;  // expert width (Mixtral reuses intermediate_size)
    bool moe_norm_topk = false;

    int sliding_window = 0;   // 0 = full causal attention everywhere
    int window_pattern = 0;   // every Nth layer is global (Gemma2: 2, Gemma3: 6)

    bool moe() const { return num_experts > 0; }
    // Layer `i` attends locally when a window is configured and the pattern
    // says so, which is how Gemma2 alternates and Gemma3 runs 5:1.
    bool local_layer(int layer) const {
        if (sliding_window <= 0 || window_pattern <= 1) return sliding_window > 0;
        return (layer + 1) % window_pattern != 0;
    }
};

inline json::Value features_to_json(const ArchFeatures& f) {
    json::Value out = json::Value::object_of();
    out.set("arch", json::Value::string_of(f.arch));
    out.set("act", json::Value::string_of(act_name(f.act)));
    out.set("norm_offset", json::Value::boolean_of(f.norm_offset));
    if (f.embed_scale != 0.0f) out.set("embed_scale", json::Value::number_of(f.embed_scale));
    out.set("bias_attn", json::Value::boolean_of(f.bias_attn));
    out.set("bias_o", json::Value::boolean_of(f.bias_o));
    out.set("bias_mlp", json::Value::boolean_of(f.bias_mlp));
    out.set("qk_norm", json::Value::boolean_of(f.qk_norm));
    out.set("sandwich_norms", json::Value::boolean_of(f.sandwich_norms));
    if (f.attn_softcap != 0.0f) out.set("attn_softcap", json::Value::number_of(f.attn_softcap));
    if (f.final_softcap != 0.0f) out.set("final_softcap", json::Value::number_of(f.final_softcap));
    if (f.attn_scale != 0.0f) out.set("attn_scale", json::Value::number_of(f.attn_scale));
    if (f.rope_type != "none") {
        out.set("rope_type", json::Value::string_of(f.rope_type));
        out.set("rope_factor", json::Value::number_of(f.rope_factor));
        if (f.rope_type == "llama3" || f.rope_type == "yarn" || f.rope_type == "dynamic") {
            out.set("rope_orig_ctx", json::Value::number_of(f.rope_orig_ctx));
        }
        if (f.rope_type == "llama3") {
            out.set("rope_low", json::Value::number_of(f.rope_low));
            out.set("rope_high", json::Value::number_of(f.rope_high));
        }
        if (f.rope_type == "yarn") {
            out.set("rope_beta_fast", json::Value::number_of(f.rope_beta_fast));
            out.set("rope_beta_slow", json::Value::number_of(f.rope_beta_slow));
            out.set("rope_mscale", json::Value::number_of(f.rope_mscale));
        }
    }
    if (f.fused_qkv) out.set("fused_qkv", json::Value::boolean_of(true));
    if (f.fused_gate_up) out.set("fused_gate_up", json::Value::boolean_of(true));
    if (f.moe()) {
        out.set("num_experts", json::Value::number_of(f.num_experts));
        out.set("experts_per_tok", json::Value::number_of(f.experts_per_tok));
        out.set("moe_intermediate", json::Value::number_of(f.moe_intermediate));
        out.set("moe_norm_topk", json::Value::boolean_of(f.moe_norm_topk));
    }
    if (f.sliding_window > 0) {
        out.set("sliding_window", json::Value::number_of(f.sliding_window));
        out.set("window_pattern", json::Value::number_of(f.window_pattern));
    }
    return out;
}

inline ArchFeatures features_from_json(const json::Value& in) {
    ArchFeatures f;
    if (!in.is_object()) return f;
    if (const json::Value* v = in.find("arch"); v != nullptr) f.arch = v->str_or("llama");
    if (const json::Value* v = in.find("act"); v != nullptr) act_from_name(v->str_or("silu"), &f.act);
    if (const json::Value* v = in.find("norm_offset"); v != nullptr) f.norm_offset = v->bool_or(false);
    if (const json::Value* v = in.find("embed_scale"); v != nullptr) f.embed_scale = float(v->num_or(0));
    if (const json::Value* v = in.find("bias_attn"); v != nullptr) f.bias_attn = v->bool_or(false);
    if (const json::Value* v = in.find("bias_o"); v != nullptr) f.bias_o = v->bool_or(false);
    if (const json::Value* v = in.find("bias_mlp"); v != nullptr) f.bias_mlp = v->bool_or(false);
    if (const json::Value* v = in.find("qk_norm"); v != nullptr) f.qk_norm = v->bool_or(false);
    if (const json::Value* v = in.find("sandwich_norms"); v != nullptr) f.sandwich_norms = v->bool_or(false);
    if (const json::Value* v = in.find("attn_softcap"); v != nullptr) f.attn_softcap = float(v->num_or(0));
    if (const json::Value* v = in.find("final_softcap"); v != nullptr) f.final_softcap = float(v->num_or(0));
    if (const json::Value* v = in.find("attn_scale"); v != nullptr) f.attn_scale = float(v->num_or(0));
    if (const json::Value* v = in.find("rope_type"); v != nullptr) f.rope_type = v->str_or("none");
    if (const json::Value* v = in.find("rope_factor"); v != nullptr) f.rope_factor = float(v->num_or(1));
    if (const json::Value* v = in.find("rope_low"); v != nullptr) f.rope_low = float(v->num_or(1));
    if (const json::Value* v = in.find("rope_high"); v != nullptr) f.rope_high = float(v->num_or(1));
    if (const json::Value* v = in.find("rope_orig_ctx"); v != nullptr) f.rope_orig_ctx = int(v->int_or(0));
    if (const json::Value* v = in.find("rope_beta_fast"); v != nullptr) f.rope_beta_fast = float(v->num_or(32));
    if (const json::Value* v = in.find("rope_beta_slow"); v != nullptr) f.rope_beta_slow = float(v->num_or(1));
    if (const json::Value* v = in.find("rope_mscale"); v != nullptr) f.rope_mscale = float(v->num_or(0));
    if (const json::Value* v = in.find("fused_qkv"); v != nullptr) f.fused_qkv = v->bool_or(false);
    if (const json::Value* v = in.find("fused_gate_up"); v != nullptr) f.fused_gate_up = v->bool_or(false);
    if (const json::Value* v = in.find("num_experts"); v != nullptr) f.num_experts = int(v->int_or(0));
    if (const json::Value* v = in.find("experts_per_tok"); v != nullptr) f.experts_per_tok = int(v->int_or(0));
    if (const json::Value* v = in.find("moe_intermediate"); v != nullptr) f.moe_intermediate = int(v->int_or(0));
    if (const json::Value* v = in.find("moe_norm_topk"); v != nullptr) f.moe_norm_topk = v->bool_or(false);
    if (const json::Value* v = in.find("sliding_window"); v != nullptr) f.sliding_window = int(v->int_or(0));
    if (const json::Value* v = in.find("window_pattern"); v != nullptr) f.window_pattern = int(v->int_or(0));
    return f;
}

// ---------------------------------------------------------------- detection

// Architectures whose *tensor layout and math* this runtime implements. The
// list is the set of decoder stacks that reduce to: RMSNorm -> RoPE attention
// -> gated MLP (optionally MoE), i.e. the LLaMA lineage plus Gemma, Qwen and
// Phi-3. Encoder stacks, ALiBi, learned positions, MLA and LayerNorm-first
// models are refused by name instead of silently producing nonsense.
inline bool arch_supported(const std::string& model_type) {
    static const char* kSupported[] = {
        "llama",  "mistral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe",
        "gemma",  "gemma2",  "gemma3",  "gemma3_text", "phi3", "smollm", "yi", "internlm2",
        "deepseek_v2_lite_plain",
    };
    for (const char* name : kSupported) {
        if (model_type == name) return true;
    }
    return false;
}

inline const char* arch_rejection_reason(const std::string& model_type) {
    if (model_type == "gpt2" || model_type == "gpt_neo" || model_type == "opt" || model_type == "bloom") {
        return "uses learned/LayerNorm blocks rather than RMSNorm + RoPE";
    }
    if (model_type == "falcon" || model_type == "mpt") return "uses ALiBi attention";
    if (model_type == "deepseek_v2" || model_type == "deepseek_v3") return "uses multi-head latent attention (MLA)";
    if (model_type == "mamba" || model_type == "jamba") return "is a state-space model";
    if (model_type == "bert" || model_type == "t5" || model_type == "encoder_decoder") return "is an encoder";
    return "is not a supported decoder architecture";
}

namespace detail {

inline float num_or(const json::Value& object, const char* key, float fallback) {
    const json::Value* v = object.find(key);
    return (v != nullptr && v->is_number()) ? static_cast<float>(v->number) : fallback;
}

inline int int_or(const json::Value& object, const char* key, int fallback) {
    const json::Value* v = object.find(key);
    return (v != nullptr && v->is_number()) ? static_cast<int>(v->number) : fallback;
}

inline bool bool_or(const json::Value& object, const char* key, bool fallback) {
    const json::Value* v = object.find(key);
    return (v != nullptr) ? v->bool_or(fallback) : fallback;
}

// Returns false with a reason for scaling types whose frequencies this runtime
// does not reproduce; a wrong RoPE table is silently wrong output.
inline bool read_rope_scaling(const json::Value& config, ArchFeatures* f, std::string* error) {
    const json::Value* scaling = config.find("rope_scaling");
    if (scaling == nullptr || !scaling->is_object()) return true;
    std::string type = scaling->find("rope_type") != nullptr ? scaling->find("rope_type")->str_or("")
                                                            : scaling->find("type")->str_or("");
    if (type.empty()) return true;
    if (type == "llama3") {
        f->rope_type = "llama3";
        f->rope_factor = num_or(*scaling, "factor", 8.0f);
        f->rope_low = num_or(*scaling, "low_freq_factor", 1.0f);
        f->rope_high = num_or(*scaling, "high_freq_factor", 4.0f);
        f->rope_orig_ctx = int_or(*scaling, "original_max_position_embeddings",
                                  int_or(config, "max_position_embeddings", 8192));
    } else if (type == "linear") {
        f->rope_type = "linear";
        f->rope_factor = num_or(*scaling, "factor", 1.0f);
    } else if (type == "yarn") {
        f->rope_type = "yarn";
        f->rope_factor = num_or(*scaling, "factor", 1.0f);
        f->rope_beta_fast = num_or(*scaling, "beta_fast", 32.0f);
        f->rope_beta_slow = num_or(*scaling, "beta_slow", 1.0f);
        f->rope_mscale = num_or(*scaling, "mscale", num_or(*scaling, "attention_factor", 0.0f));
        f->rope_orig_ctx = int_or(*scaling, "original_max_position_embeddings",
                                  int_or(config, "max_position_embeddings", 4096));
    } else if (type == "dynamic") {
        // Dynamic NTK: the base grows with the sequence length, so the table is
        // built for the context this runtime will actually reach.
        f->rope_type = "dynamic";
        f->rope_factor = num_or(*scaling, "factor", 1.0f);
        f->rope_orig_ctx = int_or(*scaling, "original_max_position_embeddings",
                                  int_or(config, "max_position_embeddings", 4096));
    } else {
        if (error != nullptr) {
            *error = "rope_scaling type '" + type + "' is not implemented (none, linear, llama3, yarn, dynamic are)";
        }
        return false;
    }
    return true;
}

}  // namespace detail

// Derives the feature set from a Hugging Face config.json. Returns false with
// a human-readable reason for families this runtime cannot execute.
inline bool arch_from_config(const json::Value& config, ArchFeatures* out, std::string* error) {
    if (!config.is_object()) {
        if (error != nullptr) *error = "config.json is not an object";
        return false;
    }
    std::string type = config.find("model_type") != nullptr ? config.find("model_type")->str_or("") : "";
    if (type.empty()) {
        if (const json::Value* archs = config.find("architectures");
            archs != nullptr && archs->is_array() && !archs->array.empty()) {
            const std::string first = archs->array[0].str_or("");
            // "Qwen2ForCausalLM" -> "qwen2"; the model_type field is the
            // authority when present, this is only the fallback.
            std::string lower;
            for (const char ch : first) {
                if (std::isupper(static_cast<unsigned char>(ch))) lower.push_back(char(std::tolower(ch)));
                else break;
            }
            if (!lower.empty()) type = lower;
        }
    }
    if (type == "gemma3") type = "gemma3_text";

    if (!arch_supported(type)) {
        if (error != nullptr) {
            *error = "model_type '" + (type.empty() ? std::string("<missing>") : type) + "' " +
                     arch_rejection_reason(type);
        }
        return false;
    }

    ArchFeatures f;
    f.arch = type;
    const std::string act = config.find("hidden_act") != nullptr
                                ? config.find("hidden_act")->str_or("silu")
                                : (config.find("hidden_activation") != nullptr
                                       ? config.find("hidden_activation")->str_or("silu")
                                       : "silu");
    if (!act_from_name(act, &f.act)) {
        if (error != nullptr) *error = "hidden_act '" + act + "' is not implemented";
        return false;
    }
    if (!detail::read_rope_scaling(config, &f, error)) return false;

    const bool is_gemma = type == "gemma" || type == "gemma2" || type == "gemma3_text";
    const bool is_qwen2 = type == "qwen2" || type == "qwen2_moe";
    const bool is_qwen3 = type == "qwen3" || type == "qwen3_moe";
    const bool is_moe = type == "mixtral" || type == "qwen2_moe" || type == "qwen3_moe";

    if (is_gemma) {
        // Gemma normalises with (1 + w), scales embeddings by sqrt(hidden),
        // sandwiches both sublayers between norms, and always uses GeGLU.
        f.norm_offset = true;
        f.embed_scale = std::sqrt(detail::num_or(config, "hidden_size", 0.0f));
        f.sandwich_norms = true;
        f.act = Act::GeluTanh;
        f.bias_attn = detail::bool_or(config, "attention_bias", false);
        f.bias_o = f.bias_attn;
        f.bias_mlp = false;
        f.qk_norm = type == "gemma3_text";
        f.attn_softcap = detail::num_or(config, "attn_logit_softcapping", 0.0f);
        f.final_softcap = detail::num_or(config, "final_logit_softcapping", 0.0f);
        const float pre_attn = detail::num_or(config, "query_pre_attn_scalar", 0.0f);
        if (pre_attn > 0.0f) f.attn_scale = 1.0f / std::sqrt(pre_attn);
        f.sliding_window = detail::int_or(config, "sliding_window", 0);
        f.window_pattern = f.sliding_window > 0 ? (type == "gemma3_text" ? 6 : 2) : 0;
    } else if (is_qwen2) {
        // Qwen2 hard-codes q/k/v biases even though the key is usually absent;
        // Qwen3 dropped them and added per-head q/k norms instead.
        f.bias_attn = detail::bool_or(config, "attention_bias", true);
    } else if (is_qwen3) {
        f.bias_attn = detail::bool_or(config, "attention_bias", false);
        f.qk_norm = true;
    } else if (type == "phi3") {
        f.fused_qkv = true;
        f.fused_gate_up = true;
        f.sliding_window = detail::int_or(config, "sliding_window", 0);
    }

    if (is_moe) {
        f.num_experts = detail::int_or(config, "num_local_experts",
                                       detail::int_or(config, "num_experts", 0));
        f.experts_per_tok = detail::int_or(config, "num_experts_per_tok", 2);
        f.moe_norm_topk = detail::bool_or(config, "norm_topk_prob", false);
        f.moe_intermediate = detail::int_or(config, "moe_intermediate_size",
                                           detail::int_or(config, "intermediate_size", 0));
        if (f.num_experts <= 0 || f.experts_per_tok <= 0) {
            if (error != nullptr) *error = "MoE config is missing num_experts/num_experts_per_tok";
            return false;
        }
    }
    if (out != nullptr) *out = f;
    return true;
}

// ---------------------------------------------------------- canonical names

namespace detail {

inline bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

inline std::string replace_suffix(const std::string& s, const std::string& from, const std::string& to) {
    return s.substr(0, s.size() - from.size()) + to;
}

}  // namespace detail

// Maps a checkpoint tensor name onto the one name the runtime looks up. Names
// starting with "model.layers.N." are canonicalised; everything else that the
// runtime needs is returned unchanged. Returns false for tensors that are not
// used (rotary tables, dropout masks, optimiser state...).
inline bool canonical_tensor_name(const std::string& in, const ArchFeatures& f, std::string* out) {
    std::string name = in;
    // Gemma3 multimodal checkpoints nest the text tower under language_model.
    for (const char* prefix : {"model.language_model.", "language_model.", "model.text_model.", "text_model."}) {
        if (name.rfind(prefix, 0) == 0) {
            name = "model." + name.substr(std::string(prefix).size());
            break;
        }
    }
    if (name == "model.embed_tokens.weight" || name == "model.norm.weight" || name == "lm_head.weight") {
        if (out != nullptr) *out = name;
        return true;
    }
    const std::string prefix = "model.layers.";
    if (name.rfind(prefix, 0) != 0) return false;
    const std::size_t dot = name.find('.', prefix.size());
    if (dot == std::string::npos) return false;
    const std::string layer_prefix = name.substr(0, dot + 1);  // model.layers.N.
    const std::string rest = name.substr(dot + 1);

    static const char* kDirect[] = {
        "input_layernorm.weight",          "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight", "post_feedforward_layernorm.weight",
        "self_attn.q_proj.weight",         "self_attn.q_proj.bias",
        "self_attn.k_proj.weight",         "self_attn.k_proj.bias",
        "self_attn.v_proj.weight",         "self_attn.v_proj.bias",
        "self_attn.o_proj.weight",         "self_attn.o_proj.bias",
        "self_attn.q_norm.weight",         "self_attn.k_norm.weight",
        "mlp.gate_proj.weight",            "mlp.gate_proj.bias",
        "mlp.up_proj.weight",              "mlp.up_proj.bias",
        "mlp.down_proj.weight",            "mlp.down_proj.bias",
    };
    for (const char* candidate : kDirect) {
        if (rest == candidate) {
            if (out != nullptr) *out = layer_prefix + rest;
            return true;
        }
    }
    // Phi-3 packs q/k/v and gate/up into single matrices; the converter
    // splits them, so they are reported under their own name here.
    if (rest == "self_attn.qkv_proj.weight" || rest == "mlp.gate_up_proj.weight") {
        if (out != nullptr) *out = layer_prefix + rest;
        return true;
    }
    // Router: Mixtral calls it block_sparse_moe.gate, Qwen-MoE mlp.gate.
    if (rest == "mlp.gate.weight" || rest == "block_sparse_moe.gate.weight") {
        if (out != nullptr) *out = layer_prefix + "mlp.router.weight";
        return true;
    }
    // Mixtral experts: w1 gate, w3 up, w2 down.
    const std::string sparse = "block_sparse_moe.experts.";
    if (rest.rfind(sparse, 0) == 0) {
        const std::string tail = rest.substr(sparse.size());
        const std::size_t dot2 = tail.find('.');
        if (dot2 == std::string::npos) return false;
        const std::string index = tail.substr(0, dot2);
        const std::string weight = tail.substr(dot2 + 1);
        const char* target = nullptr;
        if (weight == "w1.weight") target = "gate_proj.weight";
        else if (weight == "w3.weight") target = "up_proj.weight";
        else if (weight == "w2.weight") target = "down_proj.weight";
        if (target == nullptr) return false;
        if (out != nullptr) *out = layer_prefix + "mlp.experts." + index + "." + target;
        return true;
    }
    const std::string experts = "mlp.experts.";
    if (rest.rfind(experts, 0) == 0) {
        const std::string tail = rest.substr(experts.size());
        const std::size_t dot2 = tail.find('.');
        if (dot2 == std::string::npos) return false;
        const std::string weight = tail.substr(dot2 + 1);
        if (weight == "gate_proj.weight" || weight == "up_proj.weight" || weight == "down_proj.weight") {
            if (out != nullptr) *out = layer_prefix + rest;
            return true;
        }
        return false;
    }
    (void)f;
    return false;
}

// Number of bytes an fp32 blob must have; used by the converter's split path.
inline std::size_t tensor_elems(const std::vector<std::uint32_t>& shape) {
    std::size_t n = 1;
    for (const auto dim : shape) n *= dim;
    return n;
}

}  // namespace vic
