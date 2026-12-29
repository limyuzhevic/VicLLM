#include "convert.hpp"

#include <fcntl.h>
#include <sys/stat.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>

#include "arch.hpp"
#include "plat.hpp"
#include "tokenizer.hpp"
#include "vic.hpp"

namespace vic {
namespace {

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw VicError("cannot read '" + path + "': " + std::strerror(errno));
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::string read_optional(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return {};
    std::stringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

class SafeTensors {
 public:
    struct Tensor {
        std::string name;
        std::string dtype;
        std::vector<std::uint32_t> shape;
        std::uint64_t begin = 0;
        std::uint64_t end = 0;
    };

    explicit SafeTensors(const std::string& path) : path_(path) {
        fd_ = plat::open_read(path.c_str());
        if (fd_ < 0) throw VicError("cannot open '" + path + "': " + std::strerror(errno));
        std::uint64_t file_bytes = 0;
        if (!plat::fd_size(fd_, &file_bytes)) throw VicError("cannot stat '" + path + "'");
        size_ = static_cast<std::size_t>(file_bytes);
        if (size_ < 8) throw VicError("'" + path + "' is not a safetensors file");
        plat::Mapping mapping;
        if (!plat::map_read_only(fd_, size_, &mapping)) throw VicError("cannot map '" + path + "'");
        map_ = mapping.data;
        map_handle_ = mapping.handle;
        std::uint64_t header_len = 0;
        std::memcpy(&header_len, map_, 8);
        if (header_len == 0 || 8 + header_len > size_) throw VicError("'" + path + "' has a bad safetensors header");
        const std::string header_text(reinterpret_cast<const char*>(map_ + 8), header_len);
        json::Value header = json::parse(header_text);
        data_begin_ = 8 + header_len;
        for (const auto& kv : header.object) {
            if (kv.first == "__metadata__") continue;
            const json::Value& v = kv.second;
            if (!v.is_object()) continue;
            Tensor t;
            t.name = kv.first;
            if (const json::Value* dtype = v.find("dtype"); dtype != nullptr && dtype->is_string()) {
                t.dtype = dtype->string;
            }
            if (const json::Value* shape = v.find("shape"); shape != nullptr && shape->is_array()) {
                for (const auto& d : shape->array) t.shape.push_back(static_cast<std::uint32_t>(d.number));
            }
            if (const json::Value* offs = v.find("data_offsets"); offs != nullptr && offs->is_array() &&
                offs->array.size() == 2) {
                t.begin = static_cast<std::uint64_t>(offs->array[0].number);
                t.end = static_cast<std::uint64_t>(offs->array[1].number);
            }
            if (data_begin_ + t.end > size_ || t.end < t.begin) {
                throw VicError("tensor '" + t.name + "' is out of bounds in '" + path + "'");
            }
            tensors_.push_back(std::move(t));
        }
    }

    ~SafeTensors() {
        if (map_ != nullptr) {
            plat::Mapping mapping{map_, size_, map_handle_};
            plat::unmap(mapping);
        }
        plat::close_fd(fd_);
    }
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    const std::vector<Tensor>& tensors() const { return tensors_; }

    std::vector<float> get_f32(const Tensor& t) const {
        const std::uint8_t* p = map_ + data_begin_ + t.begin;
        const std::size_t nbytes = static_cast<std::size_t>(t.end - t.begin);
        std::size_t n = 1;
        for (auto d : t.shape) n *= d;
        std::vector<float> out(n);
        if (t.dtype == "F32") {
            if (nbytes != n * 4) throw VicError("bad F32 size for " + t.name);
            std::memcpy(out.data(), p, n * 4);
        } else if (t.dtype == "F16") {
            if (nbytes != n * 2) throw VicError("bad F16 size for " + t.name);
            const auto* src = reinterpret_cast<const std::uint16_t*>(p);
            for (std::size_t i = 0; i < n; ++i) out[i] = half_to_float(src[i]);
        } else if (t.dtype == "BF16") {
            if (nbytes != n * 2) throw VicError("bad BF16 size for " + t.name);
            const auto* src = reinterpret_cast<const std::uint16_t*>(p);
            for (std::size_t i = 0; i < n; ++i) {
                const std::uint32_t bits = std::uint32_t(src[i]) << 16;
                std::memcpy(&out[i], &bits, 4);
            }
        } else if (t.dtype == "F64") {
            if (nbytes != n * 8) throw VicError("bad F64 size for " + t.name);
            const auto* src = reinterpret_cast<const double*>(p);
            for (std::size_t i = 0; i < n; ++i) out[i] = static_cast<float>(src[i]);
        } else {
            throw UnsupportedModelError("unsupported safetensors dtype '" + t.dtype + "' for tensor " + t.name);
        }
        return out;
    }

 private:
    std::string path_;
    int fd_ = -1;
    const std::uint8_t* map_ = nullptr;
    void* map_handle_ = nullptr;
    std::size_t size_ = 0;
    std::uint64_t data_begin_ = 0;
    std::vector<Tensor> tensors_;
};

std::array<std::uint32_t, 4> shape_array(const std::vector<std::uint32_t>& shape);

int head_dim_of(const json::Value& config) {
    if (const json::Value* hd = config.find("head_dim"); hd != nullptr && hd->is_number()) {
        return static_cast<int>(hd->number);
    }
    const int hidden = config.find("hidden_size") != nullptr ? static_cast<int>(config.find("hidden_size")->number) : 0;
    const int heads = config.find("num_attention_heads") != nullptr
                          ? static_cast<int>(config.find("num_attention_heads")->number)
                          : 1;
    return hidden / std::max(1, heads);
}

int kv_heads_of(const json::Value& config) {
    if (const json::Value* kv = config.find("num_key_value_heads"); kv != nullptr && kv->is_number()) {
        return static_cast<int>(kv->number);
    }
    return config.find("num_attention_heads") != nullptr
               ? static_cast<int>(config.find("num_attention_heads")->number)
               : 1;
}

std::string matrix_scheme(int cols, const ConvertOptions& options) {
    if (options.group == 0 || cols % options.group != 0) return "f16";
    return options.quant;
}

// One packed matrix -> one matrix per target name, sliced on the row axis.
void emit_slices(const std::string& fused, const std::string& suffix, const std::vector<float>& data,
                 const std::vector<int>& row_counts, const std::vector<std::string>& targets, int cols,
                 VicWriter* writer, std::map<std::string, std::size_t>* counts, const ConvertOptions& options) {
    const std::string base = fused.substr(0, fused.size() - suffix.size());
    std::size_t offset = 0;
    const std::string scheme = matrix_scheme(cols, options);
    for (std::size_t i = 0; i < targets.size(); ++i) {
        const int rows = row_counts[i];
        const std::string name = base + targets[i] + ".weight";
        writer->add(quantize_tensor(name, data.data() + offset * std::size_t(cols),
                                    shape_array({std::uint32_t(rows), std::uint32_t(cols)}), 2, scheme,
                                    options.group));
        offset += std::size_t(rows);
        ++(*counts)[scheme];
    }
}

std::array<std::uint32_t, 4> shape_array(const std::vector<std::uint32_t>& shape) {
    if (shape.size() > 4) throw UnsupportedModelError("tensors with more than 4 dimensions are not supported");
    std::array<std::uint32_t, 4> out{1, 1, 1, 1};
    for (std::size_t i = 0; i < shape.size(); ++i) out[i] = (i < shape.size()) ? shape[i] : 1;
    return out;
}

void collect_eos(const json::Value* source, std::vector<std::int32_t>& out) {
    if (source == nullptr) return;
    if (source->is_number()) {
        out.push_back(static_cast<std::int32_t>(source->number));
    } else if (source->is_array()) {
        for (const auto& v : source->array) {
            if (v.is_number()) out.push_back(static_cast<std::int32_t>(v.number));
        }
    }
}

std::string default_model_name(const std::string& dir) {
    std::filesystem::path p(dir);
    std::string name = p.filename().string();
    if (name.empty()) name = p.parent_path().filename().string();
    return name.empty() ? "vic-model" : name;
}

}  // namespace

ConvertStats convert_hf_model(const std::string& model_dir, const std::string& out_path,
                              const ConvertOptions& options) {
    const std::filesystem::path dir(model_dir);
    const std::string config_path = (dir / "config.json").string();
    const std::string tokenizer_path = (dir / "tokenizer.json").string();
    if (!std::filesystem::exists(config_path)) {
        throw VicError("no config.json in '" + model_dir + "' (point vic convert at a Hugging Face model folder)");
    }
    if (!std::filesystem::exists(tokenizer_path)) {
        throw VicError("no tokenizer.json in '" + model_dir + "'; VicLLM needs a BPE tokenizer to embed");
    }

    json::Value config = json::parse(read_file(config_path));
    json::Value tokenizer_json = json::parse(read_file(tokenizer_path));
    Tokenizer tokenizer = Tokenizer::from_json(tokenizer_json);

    std::vector<std::int32_t> eos;
    const std::string gen_raw = read_optional((dir / "generation_config.json").string());
    if (!gen_raw.empty()) {
        try {
            json::Value gen = json::parse(gen_raw);
            collect_eos(gen.find("eos_token_id"), eos);
        } catch (const std::exception&) {
            // A malformed generation_config.json is not fatal; config.json still applies.
        }
    }
    if (eos.empty()) collect_eos(config.find("eos_token_id"), eos);
    tokenizer.set_eos_ids(eos);

    json::Value tokenizer_header = tokenizer.to_header_value();
    const std::string tok_config_raw = read_optional((dir / "tokenizer_config.json").string());
    if (!tok_config_raw.empty()) {
        try {
            json::Value tok_config = json::parse(tok_config_raw);
            if (const json::Value* tmpl = tok_config.find("chat_template"); tmpl != nullptr) {
                if (tmpl->is_string()) {
                    tokenizer_header.set("chat_template", json::Value::string_of(tmpl->string));
                } else if (tmpl->is_array()) {
                    for (const auto& item : tmpl->array) {
                        if (item.is_object()) {
                            if (const json::Value* name = item.find("name");
                                name != nullptr && name->is_string() && name->string == "default") {
                                if (const json::Value* t = item.find("template"); t != nullptr && t->is_string()) {
                                    tokenizer_header.set("chat_template", json::Value::string_of(t->string));
                                }
                            }
                        }
                    }
                }
            }
        } catch (const std::exception&) {
            // tokenizer_config.json is optional; ignore malformed content.
        }
    }

    ArchFeatures features;
    std::string arch_error;
    if (!arch_from_config(config, &features, &arch_error)) {
        throw VicError("cannot convert '" + model_dir + "': " + arch_error);
    }
    if (options.verbose) std::cerr << "vic: arch " << features.arch << " (" << act_name(features.act) << ")\n";

    json::Value header = json::Value::object_of();
    header.set("name", json::Value::string_of(options.name.empty() ? default_model_name(model_dir)
                                                                   : options.name));
    header.set("arch", json::Value::string_of(features.arch));
    header.set("features", features_to_json(features));
    header.set("config", config);
    header.set("tokenizer", tokenizer_header);
    json::Value quant = json::Value::object_of();
    quant.set("scheme", json::Value::string_of(options.quant));
    quant.set("group", json::Value::number_of(double(options.group)));
    quant.set("policy", json::Value::string_of("matrices=" + options.quant + ",embeddings=" + options.embed_quant +
                                                ",1d=" + options.norm_quant));
    header.set("quant", quant);
    json::Value source = json::Value::object_of();
    source.set("format", json::Value::string_of("safetensors"));
    header.set("source", source);

    const std::string* sign_key = options.sign_key.empty() ? nullptr : &options.sign_key;
    VicWriter writer(out_path, header, sign_key);

    std::vector<std::string> shards;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        if (entry.path().extension() == ".safetensors") shards.push_back(entry.path().string());
    }
    std::sort(shards.begin(), shards.end());
    if (shards.empty()) throw VicError("no *.safetensors files in '" + model_dir + "'");
    if (options.verbose) std::cerr << "vic: reading " << shards.size() << " shard(s)\n";

    std::size_t total_tensors = 0;
    if (options.on_progress) {
        for (const auto& shard : shards) total_tensors += SafeTensors(shard).tensors().size();
    }
    std::size_t done_tensors = 0;

    std::map<std::string, std::size_t> scheme_counts;
    std::size_t skipped = 0;
    for (const auto& shard : shards) {
        SafeTensors st(shard);
        if (options.verbose) std::cerr << "vic: " << std::filesystem::path(shard).filename().string() << ": "
                                       << st.tensors().size() << " tensors\n";
        for (const auto& t : st.tensors()) {
            std::string name;
            if (!canonical_tensor_name(t.name, features, &name)) {
                ++skipped;
                continue;
            }
            std::vector<float> data = st.get_f32(t);
            // Phi-3 packs q|k|v and gate|up into one matrix per layer; the
            // runtime wants them apart, so split on the row axis here.
            if (name.find(".self_attn.qkv_proj.weight") != std::string::npos) {
                const int hd = head_dim_of(config);
                emit_slices(name, ".self_attn.qkv_proj.weight", data,
                            {int(config.find("num_attention_heads")->number) * hd, kv_heads_of(config) * hd,
                             kv_heads_of(config) * hd},
                            {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"}, int(t.shape[1]),
                            &writer, &scheme_counts, options);
                ++done_tensors;
                continue;
            }
            if (name.find(".mlp.gate_up_proj.weight") != std::string::npos) {
                const int ff = int(t.shape[0]) / 2;
                emit_slices(name, ".mlp.gate_up_proj.weight", data, {ff, ff}, {".mlp.gate_proj", ".mlp.up_proj"},
                            int(t.shape[1]), &writer, &scheme_counts, options);
                ++done_tensors;
                continue;
            }

            std::string scheme = options.norm_quant;
            if (t.shape.size() == 2) {
                const bool embed = name.find("embed_tokens") != std::string::npos ||
                                   name.find("lm_head") != std::string::npos;
                scheme = embed ? options.embed_quant : options.quant;
                // Only the grouped integer schemes care about the group size.
                const bool grouped = scheme == "q4" || scheme == "q8";
                if (grouped && (options.group == 0 || t.shape[1] % options.group != 0)) scheme = "f16";
            } else if (t.shape.size() > 2) {
                scheme = "f16";
            }
            const auto shape = shape_array(t.shape);
            const std::uint8_t ndim = static_cast<std::uint8_t>(t.shape.size());
            writer.add(quantize_tensor(name, data.data(), shape, ndim, scheme, options.group));
            ++scheme_counts[scheme];
            ++done_tensors;
            if (options.on_progress) options.on_progress(done_tensors, total_tensors, name);
        }
    }

    const WriteResult result = writer.finish();
    if (options.verbose) {
        std::cerr << "vic: wrote " << out_path << " (" << human_bytes(result.file_size) << ", "
                  << result.tensor_count << " tensors, " << skipped << " skipped)\n";
    }
    ConvertStats stats;
    stats.tensor_count = result.tensor_count;
    stats.params = result.param_count;
    stats.file_bytes = result.file_size;
    stats.fp16_bytes = result.param_count * 2;
    for (const auto& kv : scheme_counts) stats.per_scheme.emplace_back(kv.first, kv.second);
    return stats;
}

ConvertStats write_random_demo(const std::string& out_path, int hidden, int layers, int heads, int kv_heads, int ffn,
                               int vocab, std::uint64_t seed, const std::string& scheme, int experts,
                               int experts_per_tok) {
    if (hidden % heads != 0) throw VicError("demo hidden size must be divisible by heads");
    if (heads % kv_heads != 0) throw VicError("demo heads must be divisible by kv heads");
    const int hd = hidden / heads;

    const bool moe = experts > 0;
    json::Value config = json::Value::object_of();
    config.set("model_type", json::Value::string_of(moe ? "mixtral" : "llama"));
    config.set("hidden_size", json::Value::number_of(hidden));
    config.set("num_hidden_layers", json::Value::number_of(layers));
    config.set("num_attention_heads", json::Value::number_of(heads));
    config.set("num_key_value_heads", json::Value::number_of(kv_heads));
    config.set("intermediate_size", json::Value::number_of(ffn));
    config.set("vocab_size", json::Value::number_of(vocab));
    config.set("rms_norm_eps", json::Value::number_of(1e-5));
    config.set("rope_theta", json::Value::number_of(10000.0));
    config.set("max_position_embeddings", json::Value::number_of(2048));
    config.set("tie_word_embeddings", json::Value::boolean_of(true));
    if (moe) {
        config.set("num_local_experts", json::Value::number_of(experts));
        config.set("num_experts_per_tok", json::Value::number_of(experts_per_tok));
        config.set("moe_intermediate_size", json::Value::number_of(ffn));
        config.set("norm_topk_prob", json::Value::boolean_of(true));
    }

    json::Value header = json::Value::object_of();
    header.set("name", json::Value::string_of("victest-demo"));
    header.set("arch", json::Value::string_of(moe ? "mixtral" : "llama"));
    ArchFeatures features;
    if (!arch_from_config(config, &features, nullptr)) throw VicError("demo config was rejected");
    header.set("features", features_to_json(features));
    header.set("config", config);
    header.set("tokenizer", Tokenizer::bytes().to_header_value());
    json::Value quant = json::Value::object_of();
    quant.set("scheme", json::Value::string_of(scheme));
    quant.set("group", json::Value::number_of(32));
    quant.set("policy", json::Value::string_of("matrices=" + scheme + ",embeddings=" + scheme + ",1d=f16"));
    header.set("quant", quant);
    json::Value demo = json::Value::object_of();
    demo.set("kind", json::Value::string_of("random-weights"));
    demo.set("seed", json::Value::number_of(double(seed)));
    header.set("demo", demo);

    VicWriter writer(out_path, header, nullptr);
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> normal(0.0f, 0.02f);

    auto add_random = [&](const std::string& name, std::vector<std::uint32_t> shape, const std::string& scheme) {
        std::size_t n = 1;
        for (auto d : shape) n *= d;
        std::vector<float> w(n);
        for (auto& v : w) v = normal(rng);
        writer.add(quantize_tensor(name, w.data(), shape_array(shape), static_cast<std::uint8_t>(shape.size()),
                                   scheme, 32));
    };
    auto add_ones = [&](const std::string& name, std::uint32_t cols) {
        std::vector<float> w(cols, 1.0f);
        writer.add(quantize_tensor(name, w.data(), shape_array({cols}), 1, "f16", 32));
    };

    add_random("model.embed_tokens.weight", {std::uint32_t(vocab), std::uint32_t(hidden)}, scheme);
    for (int l = 0; l < layers; ++l) {
        const std::string b = "model.layers." + std::to_string(l);
        add_ones(b + ".input_layernorm.weight", std::uint32_t(hidden));
        add_ones(b + ".post_attention_layernorm.weight", std::uint32_t(hidden));
        add_random(b + ".self_attn.q_proj.weight", {std::uint32_t(hidden), std::uint32_t(hidden)}, scheme);
        add_random(b + ".self_attn.k_proj.weight",
                   {std::uint32_t(kv_heads * hd), std::uint32_t(hidden)}, scheme);
        add_random(b + ".self_attn.v_proj.weight",
                   {std::uint32_t(kv_heads * hd), std::uint32_t(hidden)}, scheme);
        add_random(b + ".self_attn.o_proj.weight", {std::uint32_t(hidden), std::uint32_t(hidden)}, scheme);
        if (moe) {
            add_random(b + ".mlp.router.weight", {std::uint32_t(experts), std::uint32_t(hidden)}, scheme);
            for (int e = 0; e < experts; ++e) {
                const std::string ex = b + ".mlp.experts." + std::to_string(e);
                add_random(ex + ".gate_proj.weight", {std::uint32_t(ffn), std::uint32_t(hidden)}, scheme);
                add_random(ex + ".up_proj.weight", {std::uint32_t(ffn), std::uint32_t(hidden)}, scheme);
                add_random(ex + ".down_proj.weight", {std::uint32_t(hidden), std::uint32_t(ffn)}, scheme);
            }
        } else {
            add_random(b + ".mlp.gate_proj.weight", {std::uint32_t(ffn), std::uint32_t(hidden)}, scheme);
            add_random(b + ".mlp.up_proj.weight", {std::uint32_t(ffn), std::uint32_t(hidden)}, scheme);
            add_random(b + ".mlp.down_proj.weight", {std::uint32_t(hidden), std::uint32_t(ffn)}, scheme);
        }
    }
    add_ones("model.norm.weight", std::uint32_t(hidden));

    const WriteResult result = writer.finish();
    ConvertStats stats;
    stats.tensor_count = result.tensor_count;
    stats.params = result.param_count;
    stats.file_bytes = result.file_size;
    stats.fp16_bytes = result.param_count * 2;
    return stats;
}

}  // namespace vic
