// Self-contained tokenizers for .vic models.
//
// Two modes:
//  * bytes: every byte is a token (id == byte value). Always available.
//  * bpe:   Hugging Face `tokenizer.json` (GPT-2 byte-level BPE, as used by
//           Llama-3/SmolLM/Qwen style models) embedded inside the .vic header.
#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

#include "json.hpp"

namespace vic {

class Tokenizer {
 public:
    static Tokenizer bytes();
    static Tokenizer from_json(const json::Value& tokenizer_json);
    // Reads header["tokenizer"]; falls back to bytes for older files.
    static Tokenizer from_header(const json::Value& header);

    std::vector<std::int32_t> encode(const std::string& text) const;
    std::string decode(const std::vector<std::int32_t>& ids) const;
    std::string decode_token(std::int32_t id) const;

    std::uint32_t vocab_size() const { return static_cast<std::uint32_t>(id_to_token_.size()); }
    const std::string& kind() const { return kind_; }
    const std::vector<std::int32_t>& eos_ids() const { return eos_ids_; }
    void set_eos_ids(std::vector<std::int32_t> ids) { eos_ids_ = std::move(ids); }
    bool is_special(std::int32_t id) const;

    json::Value to_header_value() const;

 private:
    enum class Mode { Bytes, Bpe };

    std::vector<std::string> pretokenize(const std::string& text) const;
    std::vector<std::int32_t> bpe_piece(const std::string& raw_piece) const;
    std::string byte_level_encode(const std::string& raw) const;

    Mode mode_ = Mode::Bytes;
    std::string kind_ = "bytes";
    bool use_regex_ = true;
    bool digits_split_ = false;

    std::unordered_map<std::string, std::int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int> merges_;

    struct AddedToken {
        std::string content;
        std::int32_t id = 0;
        bool special = false;
    };
    std::vector<AddedToken> added_;
    std::vector<std::int32_t> eos_ids_;

    json::Value raw_;
};

}  // namespace vic
