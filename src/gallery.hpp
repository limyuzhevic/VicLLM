// A curated model gallery: real Hugging Face repos that this runtime can
// convert and run. Nothing here is baked in or pre-cached: the studio downloads
// the files on demand and converts them locally.
#pragma once

#include <functional>
#include <string>
#include <vector>

namespace vic {

struct GalleryModel {
    std::string id;       // short handle used by the API
    std::string name;     // "SmolLM2 135M Instruct"
    std::string emoji;    // "🐣"
    std::string params;   // "135M"
    std::string repo;     // "HuggingFaceTB/SmolLM2-135M-Instruct"
    std::string arch;     // expected model_type, checked against config.json
    std::string license;  // "Apache-2.0"
    double size_mb = 0;   // rough download size
    bool gated = false;   // needs a Hugging Face token and an accepted licence
    std::string notes;    // one line, honest about what it is good for
    std::vector<std::string> tags;
};

std::vector<GalleryModel> gallery_models();
const GalleryModel* gallery_find(const std::string& id);

// Where the files come from. Honours VIC_HF_BASE so the tests can point at a
// local stub; the default is the real hub.
std::string gallery_base();

// Downloads one gallery entry into `dir`: config, tokenizer and the weight
// shards. Returns false with `error` set, and never leaves a partial file
// behind under a final name.
bool gallery_download(const GalleryModel& model, const std::string& dir,
                      const std::function<void(int percent, const std::string& what)>& on_progress,
                      std::string* error);

}  // namespace vic
