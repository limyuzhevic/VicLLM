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
#include <iomanip>
#include <map>
#include <random>
#include <sstream>

#include "arch.hpp"
#include "gguf.hpp"
#include "plat.hpp"
#include "tokenizer.hpp"
#include "tensors.hpp"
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

// Roughly what a .vic scheme costs per weight, so a GGUF that is already
// smaller than the target can be called out before a 100 MiB file becomes 240.
double scheme_bits(const std::string& scheme) {
    if (scheme == "q4") return 4.5;
    if (scheme == "q8") return 8.5;
    if (scheme == "f16" || scheme == "bf16") return 16.0;
    if (scheme == "f32") return 32.0;
    return 0.0;
}

// Names the scheme a llama.cpp file was quantised with (Q4_K_M and friends) and
// how many bits per weight it actually costs, by weight of element count.
void describe_gguf_quant(const GgufFile& file, std::string* label, double* bits) {
    std::map<std::uint32_t, std::uint64_t> elems;
    std::uint64_t total_elems = 0;
    std::uint64_t total_bytes = 0;
    for (const GgufTensor& t : file.tensors()) {
        elems[t.type] += t.elems();
        total_elems += t.elems();
        total_bytes += t.nbytes();
    }
    if (total_elems == 0) return;
    std::uint32_t dominant = 0;
    std::uint64_t best = 0;
    for (const auto& kv : elems) {
        if (kv.second > best) {
            best = kv.second;
            dominant = kv.first;
        }
    }
    *label = ggml_type_name(dominant);
    if (best * 10 < total_elems * 9) *label = "mixed (mostly " + *label + ")";
    *bits = 8.0 * static_cast<double>(total_bytes) / static_cast<double>(total_elems);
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

class SafetensorsSource : public TensorSource {
 public:
    explicit SafetensorsSource(const std::vector<std::string>& shards) {
        for (const std::string& shard : shards) {
            auto st = std::make_unique<SafeTensors>(shard);
            for (std::size_t i = 0; i < st->tensors().size(); ++i) {
                SourceTensor t;
                t.name = st->tensors()[i].name;
                t.shape = st->tensors()[i].shape;
                tensors_.push_back(std::move(t));
                where_.emplace_back(shards_.size(), i);
            }
            shards_.push_back(std::move(st));
        }
    }

    const std::vector<SourceTensor>& tensors() const override { return tensors_; }
    std::string format() const override { return "safetensors"; }

    std::vector<float> get_f32(std::size_t index) const override {
        const auto& w = where_.at(index);
        const SafeTensors& st = *shards_.at(w.first);
        return st.get_f32(st.tensors().at(w.second));
    }

 private:
    std::vector<std::unique_ptr<SafeTensors>> shards_;
    std::vector<std::pair<std::size_t, std::size_t>> where_;
    std::vector<SourceTensor> tensors_;
};

// GGUF tensors are already quantised; the names are the llama.cpp ones.
class GgufSource : public TensorSource {
 public:
    explicit GgufSource(std::unique_ptr<GgufFile> file) : file_(std::move(file)) {
        for (std::size_t i = 0; i < file_->tensors().size(); ++i) {
            const GgufTensor& t = file_->tensors()[i];
            // Expert tensors are packed per layer (ffn_gate_exps); splitting
            // them is a separate job, and half a MoE model is worse than none.
            if (t.name.find("_exps") != std::string::npos) {
                throw UnsupportedModelError("this GGUF file is a mixture-of-experts model, which the converter does not "
                                            "split yet; use a dense model or the original safetensors");
            }
            SourceTensor s;
            s.name = gguf_canonical_name(t.name);
            if (s.name.empty()) continue;
            s.shape = t.shape;
            tensors_.push_back(std::move(s));
            index_.push_back(i);
        }
    }

    const std::vector<SourceTensor>& tensors() const override { return tensors_; }
    std::string format() const override { return "gguf"; }

    std::vector<float> get_f32(std::size_t index) const override {
        return file_->get_f32(file_->tensors().at(index_.at(index)));
    }

    const GgufFile& file() const { return *file_; }

 private:
    std::unique_ptr<GgufFile> file_;
    std::vector<std::size_t> index_;
    std::vector<SourceTensor> tensors_;
};

namespace {

// A tokenizer.json plus its chat template and EOS ids, or null when the folder
// has no tokenizer.json (a GGUF file usually carries its own vocabulary).
json::Value build_tokenizer_header(const std::string& dir, const json::Value& config, Tokenizer* tokenizer) {
    const std::filesystem::path base(dir);
    const std::string tokenizer_path = (base / "tokenizer.json").string();
    if (!std::filesystem::exists(tokenizer_path)) return json::Value::null();
    *tokenizer = Tokenizer::from_json(json::parse(read_file(tokenizer_path)));

    std::vector<std::int32_t> eos;
    const std::string gen_raw = read_optional((base / "generation_config.json").string());
    if (!gen_raw.empty()) {
        try {
            json::Value gen = json::parse(gen_raw);
            collect_eos(gen.find("eos_token_id"), eos);
        } catch (const std::exception&) {
            // A malformed generation_config.json is not fatal; config.json still applies.
        }
    }
    if (eos.empty()) collect_eos(config.find("eos_token_id"), eos);
    tokenizer->set_eos_ids(eos);

    json::Value header = tokenizer->to_header_value();
    const std::string tok_config_raw = read_optional((base / "tokenizer_config.json").string());
    if (!tok_config_raw.empty()) {
        try {
            json::Value tok_config = json::parse(tok_config_raw);
            if (const json::Value* tmpl = tok_config.find("chat_template"); tmpl != nullptr) {
                if (tmpl->is_string()) {
                    header.set("chat_template", json::Value::string_of(tmpl->string));
                } else if (tmpl->is_array()) {
                    for (const auto& item : tmpl->array) {
                        if (!item.is_object()) continue;
                        const json::Value* name = item.find("name");
                        if (name == nullptr || !name->is_string() || name->string != "default") continue;
                        if (const json::Value* t = item.find("template"); t != nullptr && t->is_string()) {
                            header.set("chat_template", json::Value::string_of(t->string));
                        }
                    }
                }
            }
        } catch (const std::exception&) {
            // tokenizer_config.json is optional; ignore malformed content.
        }
    }
    return header;
}

json::Value load_config(const std::string& dir) {
    const std::string config_path = (std::filesystem::path(dir) / "config.json").string();
    if (!std::filesystem::exists(config_path)) return json::Value::object_of();
    return json::parse(read_file(config_path));
}

}  // namespace

ConvertStats convert_source(const TensorSource& source, const json::Value& config,
                            const json::Value& tokenizer_header, const std::string& name_hint,
                            const std::string& out_path, const ConvertOptions& options) {
    ArchFeatures features;
    std::string arch_error;
    if (!arch_from_config(config, &features, &arch_error)) {
        throw VicError("cannot convert: " + arch_error);
    }
    if (options.verbose) std::cerr << "vic: arch " << features.arch << " (" << act_name(features.act) << ")\n";

    json::Value header = json::Value::object_of();
    header.set("name", json::Value::string_of(options.name.empty() ? name_hint : options.name));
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
    json::Value src = json::Value::object_of();
    src.set("format", json::Value::string_of(source.format()));
    header.set("source", src);

    const std::string* sign_key = options.sign_key.empty() ? nullptr : &options.sign_key;
    VicWriter writer(out_path, header, sign_key);

    const std::size_t total_tensors = source.tensors().size();
    std::size_t done_tensors = 0;
    std::map<std::string, std::size_t> scheme_counts;
    std::size_t skipped = 0;
    for (std::size_t index = 0; index < total_tensors; ++index) {
        const SourceTensor& t = source.tensors()[index];
        std::string name;
        if (!canonical_tensor_name(t.name, features, &name)) {
            ++skipped;
            continue;
        }
        std::vector<float> data = source.get_f32(index);
        // Phi-3 packs q|k|v and gate|up into one matrix per layer; the runtime
        // wants them apart, so split on the row axis here.
        if (name.find(".self_attn.qkv_proj.weight") != std::string::npos) {
            const int hd = head_dim_of(config);
            emit_slices(name, ".self_attn.qkv_proj.weight", data,
                        {int(config.find("num_attention_heads")->number) * hd, kv_heads_of(config) * hd,
                         kv_heads_of(config) * hd},
                        {".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj"}, int(t.shape[1]), &writer,
                        &scheme_counts, options);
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
            const bool embed =
                name.find("embed_tokens") != std::string::npos || name.find("lm_head") != std::string::npos;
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

ConvertStats convert_hf_model(const std::string& model_dir, const std::string& out_path,
                              const ConvertOptions& options) {
    const std::filesystem::path dir(model_dir);
    if (!std::filesystem::is_directory(dir)) {
        throw VicError("'" + model_dir + "' is not a directory (point vic convert at a model folder)");
    }
    const json::Value config = load_config(model_dir);
    if (config.object.empty()) {
        throw VicError("no config.json in '" + model_dir + "' (point vic convert at a Hugging Face model folder)");
    }

    Tokenizer tokenizer = Tokenizer::bytes();
    const json::Value tokenizer_header = build_tokenizer_header(model_dir, config, &tokenizer);
    if (tokenizer_header.is_null()) {
        throw VicError("no tokenizer.json in '" + model_dir + "'; VicLLM needs a BPE tokenizer to embed");
    }

    std::vector<std::string> shards;
    std::vector<std::string> torch_files;
    for (const auto& entry : std::filesystem::directory_iterator(dir)) {
        const std::string ext = entry.path().extension().string();
        if (ext == ".safetensors") shards.push_back(entry.path().string());
        else if (ext == ".bin" || ext == ".pt" || ext == ".pth") torch_files.push_back(entry.path().string());
    }
    std::sort(shards.begin(), shards.end());
    std::sort(torch_files.begin(), torch_files.end());

    std::unique_ptr<TensorSource> source;
    if (!shards.empty()) {
        if (options.verbose) std::cerr << "vic: reading " << shards.size() << " safetensors shard(s)\n";
        source = std::make_unique<SafetensorsSource>(shards);
    } else if (!torch_files.empty()) {
        if (options.verbose) std::cerr << "vic: reading " << torch_files.size() << " PyTorch file(s)\n";
        source = open_torch_source(torch_files);
    } else {
        throw VicError("no *.safetensors or *.bin/*.pt weights in '" + model_dir + "'");
    }
    return convert_source(*source, config, tokenizer_header, default_model_name(model_dir), out_path, options);
}

ConvertStats convert_gguf(const std::string& gguf_path, const std::string& out_path, const ConvertOptions& options) {
    const std::filesystem::path file(gguf_path);
    auto gguf = std::make_unique<GgufFile>(gguf_path);
    if (options.verbose) {
        std::cerr << "vic: gguf " << gguf->tensors().size() << " tensors, arch "
                  << gguf->meta_string("general.architecture") << "\n";
    }

    // A config.json next to the file wins: it is what the uploader meant.
    json::Value config = load_config(file.parent_path().string());
    if (config.object.empty()) {
        config = gguf_config(gguf->metadata());
        if (config.object.empty()) {
            throw UnsupportedModelError("'" + gguf_path +
                                        "' does not say what architecture it is (general.architecture is missing)");
        }
        if (options.verbose) {
            std::cerr << "vic: architecture from metadata: " << gguf->meta_string("general.architecture") << "\n";
        }
    }

    Tokenizer tokenizer = Tokenizer::bytes();
    json::Value tokenizer_header = build_tokenizer_header(file.parent_path().string(), config, &tokenizer);
    if (tokenizer_header.is_null()) {
        // GGUF usually carries its own vocabulary, so no sibling file is needed.
        tokenizer = Tokenizer::from_json(gguf_tokenizer_json(gguf->metadata()));
        std::vector<std::int32_t> eos;
        const json::Value* eos_meta = gguf->meta("tokenizer.ggml.eos_token_id");
        if (eos_meta != nullptr && eos_meta->is_number()) {
            eos.push_back(static_cast<std::int32_t>(eos_meta->num_or(-1)));
        }
        if (eos.empty()) collect_eos(config.find("eos_token_id"), eos);
        tokenizer.set_eos_ids(eos);
        tokenizer_header = tokenizer.to_header_value();
        const std::string tmpl = gguf->meta_string("tokenizer.chat_template");
        if (!tmpl.empty()) tokenizer_header.set("chat_template", json::Value::string_of(tmpl));
    }

    // The .vic format stores q8/q4/f16, so a K-quantised source is re-encoded
    // and the file grows. Say so instead of letting the size jump silently.
    std::string source_quant;
    double source_bits = 0.0;
    describe_gguf_quant(*gguf, &source_quant, &source_bits);
    const std::string target_scheme = options.quant;
    const double target_bits = scheme_bits(target_scheme);
    if (source_bits > 0.0 && target_bits > source_bits + 0.5) {
        std::cerr << "vic: this GGUF is " << source_quant << " at " << std::fixed << std::setprecision(2)
                  << source_bits << " bits/weight. .vic has no K-quant storage, so the weights are written as "
                  << target_scheme << " and the file grows by about " << std::setprecision(1)
                  << target_bits / source_bits << "x; pass --quant q4 for the smallest .vic.\n";
    }

    std::string name = file.stem().string();
    GgufSource source(std::move(gguf));
    return convert_source(source, config, tokenizer_header, name, out_path, options);
}

ConvertStats convert_checkpoint(const std::string& path, const std::string& out_path, const ConvertOptions& options) {
    const std::filesystem::path p(path);
    std::string ext = p.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".gguf") return convert_gguf(path, out_path, options);
    if (ext == ".safetensors" || ext == ".bin" || ext == ".pt" || ext == ".pth") {
        // A single weight file still belongs to the folder that holds the config
        // and the tokenizer.
        if (std::filesystem::exists(p.parent_path() / "config.json")) {
            return convert_hf_model(p.parent_path().string(), out_path, options);
        }
        throw VicError("'" + path +
                       "' has no config.json next to it, so its architecture and tokenizer are unknown; point vic "
                       "convert at the model folder");
    }
    return convert_hf_model(path, out_path, options);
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
