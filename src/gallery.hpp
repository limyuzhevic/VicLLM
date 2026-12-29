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
    // Filled in for entries that came from a live hub search.
    long long downloads = 0;
    long long likes = 0;
    bool runnable = true;      // the runtime knows this architecture
    std::string source = "curated";  // "curated" or "hub"
};

std::vector<GalleryModel> gallery_models();
const GalleryModel* gallery_find(const std::string& id);

// Where the files come from. Honours VIC_HF_BASE so the tests can point at a
// local stub; the default is the real hub.
std::string gallery_base();

// The hub's JSON API (search). Honours VIC_HF_API_BASE for the tests.
std::string gallery_api_base();

// Live search over the hub: "text-generation" models, most downloaded first.
// Returns an empty list and sets `error` when the hub cannot be reached, so the
// curated catalogue always remains usable offline.
std::vector<GalleryModel> gallery_search(const std::string& query, int limit, std::string* error);

// The parser behind gallery_search, exposed so the tests can feed it canned
// hub JSON without a network.
std::vector<GalleryModel> gallery_parse_search(const std::string& json_text);

// Downloads one gallery entry into `dir`: config, tokenizer and the weight
// shards. Returns false with `error` set, and never leaves a partial file
// behind under a final name.
bool gallery_download(const GalleryModel& model, const std::string& dir,
                      const std::function<void(int percent, const std::string& what)>& on_progress,
                      std::string* error);

}  // namespace vic
