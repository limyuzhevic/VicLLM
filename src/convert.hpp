// Conversion helpers: Hugging Face safetensors -> .vic, plus a synthetic demo model.
#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

struct ConvertOptions {
    std::string quant = "q8";         // matrix scheme (q4 or q8)
    std::string embed_quant = "q8";   // embedding / lm_head scheme
    std::string norm_quant = "f16";   // 1-D tensors (norms)
    std::uint16_t group = 32;
    std::string name;
    std::string sign_key;
    bool verbose = true;
    // Called once per tensor as it is quantised; used by the UI's progress bar.
    std::function<void(std::size_t done, std::size_t total, const std::string& tensor)> on_progress;
};

struct ConvertStats {
    std::size_t tensor_count = 0;
    std::uint64_t params = 0;
    std::uint64_t file_bytes = 0;
    std::uint64_t fp16_bytes = 0;
    std::vector<std::pair<std::string, std::size_t>> per_scheme;
};

ConvertStats convert_hf_model(const std::string& model_dir, const std::string& out_path,
                              const ConvertOptions& options = {});

// Any checkpoint this build understands: a Hugging Face folder (safetensors or
// PyTorch .bin/.pt), a single .gguf file, or a lone weight file beside a
// config.json. Picks the reader from the extension and the folder contents.
ConvertStats convert_checkpoint(const std::string& path, const std::string& out_path,
                                const ConvertOptions& options = {});

ConvertStats write_random_demo(const std::string& out_path, int hidden = 128, int layers = 4,
                               int heads = 4, int kv_heads = 2, int ffn = 352, int vocab = 256,
                               std::uint64_t seed = 1, const std::string& scheme = "q4",
                               int experts = 0, int experts_per_tok = 2);

}  // namespace vic
