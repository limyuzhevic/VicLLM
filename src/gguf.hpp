// GGUF: the llama.cpp single-file container.
//
// A GGUF file carries its own metadata (architecture, dimensions, tokenizer,
// chat template) and its weights in whichever ggml quantisation the uploader
// picked. This reader turns both into what the converter already understands:
// an HF-style config.json, a tokenizer.json, and float tensors.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

// ggml tensor types. Only the ones a conversion can honestly dequantise are
// accepted; the rest are named so the error can say what to do instead.
enum class GgmlType : std::uint32_t {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    BF16 = 30,
};

const char* ggml_type_name(std::uint32_t type);
bool ggml_type_supported(std::uint32_t type);
// Elements per quantisation block (1 for the plain float types).
std::uint32_t ggml_block_size(std::uint32_t type);
// Bytes one block of this type occupies on disk.
std::uint64_t ggml_block_bytes(std::uint32_t type);

struct GgufTensor {
    std::string name;
    std::vector<std::uint32_t> shape;  // HF order: [rows, cols, ...]
    std::uint32_t type = 0;
    std::uint64_t offset = 0;  // from the start of the data section

    std::uint64_t elems() const;
    std::uint64_t nbytes() const;
};

class GgufFile {
 public:
    explicit GgufFile(const std::string& path);
    ~GgufFile();
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<GgufTensor>& tensors() const { return tensors_; }
    const json::Value& metadata() const { return metadata_; }

    // Metadata helpers: "" / 0 / false when the key is absent.
    std::string meta_string(const std::string& key) const;
    double meta_number(const std::string& key, double fallback = 0.0) const;
    std::uint64_t meta_uint(const std::string& key, std::uint64_t fallback = 0) const;
    const json::Value* meta(const std::string& key) const;

    // Dequantised values in HF order: the q/k row permutation llama.cpp's
    // converter applies is undone here.
    std::vector<float> get_f32(const GgufTensor& t) const;

    std::uint32_t version() const { return version_; }

 private:
    void unpermute_qk(const GgufTensor& t, std::vector<float>& data) const;

    std::string path_;
    int fd_ = -1;
    const std::uint8_t* map_ = nullptr;
    void* map_handle_ = nullptr;
    std::size_t size_ = 0;
    std::uint64_t data_begin_ = 0;
    std::uint32_t version_ = 0;
    json::Value metadata_ = json::Value::object_of();
    std::vector<GgufTensor> tensors_;
};

// Dequantise `n` values of a ggml block stream into floats. Throws
// UnsupportedModelError for a type this build cannot read.
void ggml_dequantize(std::uint32_t type, const std::uint8_t* src, std::size_t n, float* out);

// GGUF names are the llama.cpp ones (blk.0.attn_q.weight); the runtime wants
// the HF ones (model.layers.0.self_attn.q_proj.weight). Returns "" for tensors
// that are not used (rope tables, token types).
std::string gguf_canonical_name(const std::string& name);

// config.json equivalent derived from the metadata, or an empty object when
// the architecture is not one this build knows.
json::Value gguf_config(const json::Value& metadata);

// tokenizer.json equivalent for the gpt2-style (BPE) tokenizers GGUF stores.
// Throws UnsupportedModelError for sentencepiece vocabularies, which need the
// merges only a real tokenizer.json has.
json::Value gguf_tokenizer_json(const json::Value& metadata);

}  // namespace vic
