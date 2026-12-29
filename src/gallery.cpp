#include "gallery.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>


#include "arch.hpp"
#include "plat.hpp"
#include "json.hpp"

namespace vic {
namespace {

namespace fs = std::filesystem;

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string find_curl() {
    for (const std::string& candidate : plat::curl_candidates()) {
        if (plat::is_executable(candidate.c_str())) return candidate;
    }
    return std::string();
}

// curl, argv form, no shell. `fail_on_http` turns a 404 into an error instead of
// a body, which is how the optional files are probed.
struct CurlResult {
    int status = 1;
    std::string error;
};

CurlResult run_curl(const std::string& url, const std::string& dest, long long max_bytes, int timeout_seconds,
                    const std::string& auth = std::string()) {
    CurlResult result;
    const std::string curl = find_curl();
    if (curl.empty()) {
        result.error = "downloading needs curl installed";
        return result;
    }
    const std::string max_size = std::to_string(max_bytes);
    const std::string bearer = "Authorization: Bearer " + auth;
    const std::string max_time = std::to_string(timeout_seconds);
    const std::string tmp = dest + ".part";
    std::vector<std::string> argv = {curl,          "-sS",  "-L", "--fail", "--retry", "2", "--max-time", max_time,
                                     "--max-filesize", max_size, "-H", "User-Agent: vic-studio/1.0"};
    if (!auth.empty()) {
        argv.push_back("-H");
        argv.push_back(bearer);
    }
    argv.push_back("-o");
    argv.push_back(tmp);
    argv.push_back(url);
    const plat::ProcResult proc = plat::run_process(argv, false);
    result.status = proc.status;
    if (result.status != 0) {
        std::error_code ec;
        fs::remove(tmp, ec);
        // curl exit 22 is "HTTP page not retrieved" (a 404 among friends)
        result.error = result.status == 22 ? "not found" : "curl exit " + std::to_string(result.status);
        return result;
    }
    std::error_code ec;
    if (!plat::replace_file(tmp, dest)) ec = std::make_error_code(std::errc::io_error);
    if (ec) {
        fs::remove(tmp, ec);
        result.error = "cannot write " + dest;
        return result;
    }
    result.status = 0;
    return result;
}

bool exists(const std::string& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec) && fs::file_size(path, ec) > 0;
}

// The shard list for a checkpoint, from the index file when the repo has one.
std::vector<std::string> weight_files(const std::string& dir) {
    std::vector<std::string> files;
    const std::string index = dir + "/model.safetensors.index.json";
    if (exists(index)) {
        try {
            const json::Value root = json::parse(read_text(index));
            const json::Value* map = root.find("weight_map");
            if (map != nullptr && map->is_object()) {
                for (const auto& kv : map->object) {
                    const std::string name = kv.second.str_or("");
                    if (name.empty()) continue;
                    if (std::find(files.begin(), files.end(), name) != files.end()) continue;
                    files.push_back(name);
                }
            }
        } catch (const std::exception&) {
            files.clear();
        }
        std::sort(files.begin(), files.end());
    }
    if (files.empty()) files.push_back("model.safetensors");
    return files;
}

}  // namespace

std::string gallery_base() {
    const char* configured = std::getenv("VIC_HF_BASE");
    std::string base = configured != nullptr && *configured != '\0' ? configured : "https://huggingface.co";
    while (!base.empty() && base.back() == '/') base.pop_back();
    return base;
}

std::string gallery_api_base() {
    const char* configured = std::getenv("VIC_HF_API_BASE");
    std::string base = configured != nullptr && *configured != '\0' ? configured : "https://huggingface.co/api";
    while (!base.empty() && base.back() == '/') base.pop_back();
    return base;
}

namespace {

std::uint64_t fnv1a(const std::string& text) {
    std::uint64_t hash = 1469598103934665603ull;
    for (unsigned char c : text) {
        hash ^= c;
        hash *= 1099511628211ull;
    }
    return hash;
}

std::string url_encode(const std::string& text) {
    static const char* hex = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : text) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
            c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 0x0F]);
        }
    }
    return out;
}

// "meta-llama/Llama-3.2-1B-Instruct" -> "Llama 3.2 1B Instruct"
std::string pretty_name(const std::string& repo) {
    std::string tail = repo.substr(repo.rfind('/') == std::string::npos ? 0 : repo.rfind('/') + 1);
    for (char& c : tail) {
        if (c == '-' || c == '_') c = ' ';
    }
    return tail;
}

}  // namespace

std::vector<GalleryModel> gallery_parse_search(const std::string& json_text) {
    std::vector<GalleryModel> out;
    if (json_text.empty()) return out;
    json::Value root;
    try {
        root = json::parse(json_text);
    } catch (const std::exception&) {
        return out;
    }
    if (!root.is_array()) return out;
    for (const json::Value& item : root.array) {
        const json::Value* id = item.find("id");
        const json::Value* model_id = item.find("modelId");
        const std::string repo = id != nullptr && id->is_string() ? id->str()
                                : (model_id != nullptr && model_id->is_string() ? model_id->str() : std::string());
        if (repo.find('/') == std::string::npos) continue;
        GalleryModel g;
        g.repo = repo;
        g.name = pretty_name(repo);
        g.source = "hub";
        g.id = "hub-" + std::to_string(fnv1a(repo) % 100000000ull);
        if (const json::Value* v = item.find("downloads"); v != nullptr) g.downloads = static_cast<long long>(v->num_or(0));
        if (const json::Value* v = item.find("likes"); v != nullptr) g.likes = static_cast<long long>(v->num_or(0));
        if (const json::Value* v = item.find("gated"); v != nullptr) g.gated = v->bool_or(false);
        std::string arch;
        if (const json::Value* v = item.find("tags"); v != nullptr && v->is_array()) {
            for (const json::Value& tag : v->array) {
                if (!tag.is_string()) continue;
                const std::string text = tag.str();
                if (text.rfind("license:", 0) == 0 && g.license.empty()) g.license = text.substr(8);
                if (arch.empty() && arch_supported(text)) arch = text;
                if (text == "text-generation" || text == "safetensors" || text.rfind("license:", 0) == 0) continue;
                if (g.tags.size() < 6) g.tags.push_back(text);
            }
        }
        g.arch = arch;
        g.runnable = !arch.empty();
        g.notes = g.runnable ? "converts to .vic on this machine" : "architecture not supported yet";
        out.push_back(std::move(g));
    }
    return out;
}

std::vector<GalleryModel> gallery_search(const std::string& query, int limit, std::string* error) {
    if (limit <= 0) limit = 30;
    if (limit > 100) limit = 100;
    std::string url = gallery_api_base() + "/models?filter=text-generation&sort=downloads&direction=-1&limit=" +
                      std::to_string(limit);
    if (!query.empty()) url += "&search=" + url_encode(query);
    static int counter = 0;
    const std::string tmp = (fs::temp_directory_path() / ("vic-hub-search-" + std::to_string(++counter) + ".json")).string();
    const char* token_env = std::getenv("HF_TOKEN");
    const CurlResult result = run_curl(url, tmp, 8 << 20, 20, token_env != nullptr ? token_env : std::string());
    if (result.status != 0) {
        if (error != nullptr) *error = "cannot reach the Hugging Face API: " + result.error;
        return {};
    }
    const std::string text = read_text(tmp);
    std::error_code ec;
    fs::remove(tmp, ec);
    std::vector<GalleryModel> out = gallery_parse_search(text);
    if (out.empty() && error != nullptr) *error = "the hub returned no usable models for that search";
    return out;
}

std::vector<GalleryModel> gallery_models() {
    // Only stacks the converter really handles (see arch.hpp) and only repos
    // that are small enough to be a sensible first download.
    return {
        {"smollm2-135m", "SmolLM2 135M Instruct", "🐣", "135M", "HuggingFaceTB/SmolLM2-135M-Instruct", "llama",
         "Apache-2.0", 271, false, "Tiny and quick: good for testing the whole pipeline, not for real work.",
         {"fastest", "starter"}},
        {"smollm2-360m", "SmolLM2 360M Instruct", "🐤", "360M", "HuggingFaceTB/SmolLM2-360M-Instruct", "llama",
         "Apache-2.0", 725, false, "Still small, noticeably more coherent than the 135M.",
         {"small", "chat"}},
        {"qwen2.5-0.5b", "Qwen2.5 0.5B Instruct", "🌱", "0.5B", "Qwen/Qwen2.5-0.5B-Instruct", "qwen2", "Apache-2.0",
         1030, false, "Follows instructions and handles tool-ish formats better than its size suggests.",
         {"tools", "chat"}},
        {"tinyllama-1.1b", "TinyLlama 1.1B Chat", "🌿", "1.1B", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "llama",
         "Apache-2.0", 2200, false, "A classic small chat model; slow but usable on a laptop CPU.", {"chat", "classic"}},
        {"qwen2.5-1.5b", "Qwen2.5 1.5B Instruct", "🌳", "1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "qwen2", "Apache-2.0",
         3090, false, "The sweet spot for a 16 GB laptop: real answers, a few tokens per second.",
         {"recommended", "chat"}},
        {"qwen2.5-coder-1.5b", "Qwen2.5 Coder 1.5B", "🛠️", "1.5B", "Qwen/Qwen2.5-Coder-1.5B-Instruct", "qwen2",
         "Apache-2.0", 3090, false, "Tuned for code: the best small model here at writing shell and C++.",
         {"code"}},
        {"qwen3-4b", "Qwen3 4B", "🌲", "4B", "Qwen/Qwen3-4B", "qwen3", "Apache-2.0", 8000, false,
         "Bigger and slower, with a thinking mode the chat template hides by default.", {"chat", "bigger"}},
        {"gemma-2-2b", "Gemma 2 2B Instruct", "💎", "2B", "google/gemma-2-2b-it", "gemma2", "Gemma", 5200, true,
         "Gated: accept the licence on the hub and set HF_TOKEN before importing.", {"chat"}},
        {"phi-3.5-mini", "Phi-3.5 mini Instruct", "🍃", "3.8B", "microsoft/Phi-3.5-mini-instruct", "phi3", "MIT",
         7600, false, "Strong reasoning for its size; uses a long context window.", {"reasoning"}},
        {"mistral-7b-v0.3", "Mistral 7B Instruct v0.3", "🌊", "7B", "mistralai/Mistral-7B-Instruct-v0.3", "mistral",
         "Apache-2.0", 14500, false, "A full-size model: needs a machine with a lot of RAM.", {"7b", "bigger"}},
        {"mixtral-8x7b", "Mixtral 8x7B Instruct", "🧩", "8x7B", "mistralai/Mixtral-8x7B-Instruct-v0.1", "mixtral",
         "Apache-2.0", 93000, false, "Mixture of experts: only the router's picks run per token.", {"moe", "huge"}},
    };
}

const GalleryModel* gallery_find(const std::string& id) {
    static const std::vector<GalleryModel> kModels = gallery_models();
    for (const GalleryModel& model : kModels) {
        if (model.id == id) return &model;
    }
    return nullptr;
}

bool gallery_download(const GalleryModel& model, const std::string& dir,
                      const std::function<void(int percent, const std::string& what)>& on_progress,
                      std::string* error) {
    const auto report = [&](int percent, const std::string& what) {
        if (on_progress != nullptr) on_progress(percent, what);
    };
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir, ec)) {
        if (error != nullptr) *error = "cannot create " + dir;
        return false;
    }
    // A gated repo needs a token, and the hub wants it on every request.
    const char* token_env = std::getenv("HF_TOKEN");
    const std::string token = token_env != nullptr ? token_env : "";
    const std::string base = gallery_base() + "/" + model.repo + "/resolve/main/";

    // config.json first: it decides whether the rest is even worth downloading.
    report(2, "config.json");
    const std::string config_path = dir + "/config.json";
    CurlResult result = run_curl(base + "config.json", config_path, 1 << 20, 60, token);
    if (result.status != 0) {
        if (error != nullptr) {
            *error = "cannot download config.json from " + model.repo + ": " + result.error;
            if (model.gated) *error += " (this model is gated: accept the licence and set HF_TOKEN)";
        }
        return false;
    }
    try {
        const json::Value config = json::parse(read_text(config_path));
        const std::string type = config.find("model_type") != nullptr ? config.find("model_type")->str_or("") : "";
        if (!arch_supported(type)) {
            if (error != nullptr) {
                *error = "this build cannot run '" + type + "': " + arch_rejection_reason(type);
            }
            return false;
        }
        if (!model.arch.empty() && type != model.arch) {
            // Not fatal, but worth surfacing: the gallery entry is out of date.
            report(4, "config.json says " + type + ", the gallery expected " + model.arch);
        }
    } catch (const std::exception& e) {
        if (error != nullptr) *error = std::string("config.json is not valid JSON: ") + e.what();
        return false;
    }

    // A tokenizer. Either the fast one or the sentencepiece model will do.
    report(8, "tokenizer");
    bool have_tokenizer = false;
    for (const char* name : {"tokenizer.json", "tokenizer.model", "vocab.json"}) {
        const std::string path = dir + "/" + name;
        if (exists(path)) {
            have_tokenizer = true;
            continue;  // already on disk from an earlier attempt
        }
        result = run_curl(base + name, path, 64 << 20, 120, token);
        if (result.status == 0) {
            have_tokenizer = true;
            if (std::strcmp(name, "vocab.json") == 0) {
                // vocab.json alone is useless without its merges
                if (!exists(dir + "/merges.txt")) run_curl(base + "merges.txt", dir + "/merges.txt", 64 << 20, 60, token);
            }
            break;
        }
    }
    if (!have_tokenizer) {
        if (error != nullptr) *error = "no tokenizer found in " + model.repo;
        return false;
    }

    // Weights: the index file lists the shards; small repos have one file.
    const std::string index_path = dir + "/model.safetensors.index.json";
    if (!exists(index_path)) {
        run_curl(base + "model.safetensors.index.json", index_path, 4 << 20, 60, token);
        if (!exists(index_path)) {
            std::error_code ignored;
            fs::remove(index_path, ignored);
        }
    }
    const std::vector<std::string> shards = weight_files(dir);
    for (std::size_t i = 0; i < shards.size(); ++i) {
        const std::string& name = shards[i];
        const int percent = 10 + static_cast<int>(85.0 * double(i) / double(shards.size()));
        report(percent, name + " (" + std::to_string(i + 1) + "/" + std::to_string(shards.size()) + ")");
        const std::string path = dir + "/" + name;
        if (exists(path)) continue;  // resume: a finished shard is not fetched twice
        result = run_curl(base + name, path, 128ll << 30, 3600, token);
        if (result.status != 0) {
            if (error != nullptr) *error = "cannot download " + name + ": " + result.error;
            return false;
        }
    }

    // Optional, but the sampler likes knowing the stop tokens.
    if (!exists(dir + "/generation_config.json")) {
        run_curl(base + "generation_config.json", dir + "/generation_config.json", 1 << 20, 30, token);
    }
    report(100, "downloaded " + std::to_string(shards.size()) + " weight file(s)");
    return true;
}

}  // namespace vic
