#include "studio.hpp"

#include "box/box.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#ifndef _WIN32
#include <signal.h>
#endif

#include "ax/ax.hpp"
#include "plat.hpp"
#include "convert.hpp"
#include "gguf.hpp"
#include "http.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include "ui_assets.hpp"
#include "vic.hpp"

namespace fs = std::filesystem;

namespace vic {
namespace {

std::string now_iso() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tm{};
#ifdef _WIN32
    gmtime_s(&tm, &t);
#else
    gmtime_r(&t, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

std::string home_dir() {
    if (const char* env = std::getenv("VIC_STUDIO_HOME"); env != nullptr && *env != '\0') return env;
#ifdef _WIN32
    const char* base = std::getenv("USERPROFILE");
#else
    const char* base = std::getenv("HOME");
#endif
    return std::string(base != nullptr ? base : ".") + "/.vic/studio";
}

std::string fnv_hex(const std::string& s) {
    std::uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    char buf[24];
    std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(h));
    return buf;
}

json::Value read_json_file(const std::string& path, bool* ok) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        if (ok != nullptr) *ok = false;
        return json::Value();
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    try {
        const json::Value v = json::parse(ss.str());
        if (ok != nullptr) *ok = true;
        return v;
    } catch (const std::exception&) {
        if (ok != nullptr) *ok = false;
        return json::Value();
    }
}

void write_json_file(const std::string& path, const json::Value& value) {
    const fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw VicError("cannot write '" + path + "'");
        out << json::dump(value, 2) << "\n";
    }
    if (!plat::replace_file(tmp, path)) throw VicError("cannot replace '" + path + "'");
}

void send_json(http::Response& res, int status, const json::Value& body) {
    const std::string text = json::dump(body);
    if (res.open(status, "application/json", static_cast<long long>(text.size()))) res.write(text);
}

void send_error(http::Response& res, int status, const std::string& message) {
    json::Value body = json::Value::object_of();
    body.set("error", json::Value::string_of(message));
    send_json(res, status, body);
}

json::Value must_parse(const std::string& body) {
    if (body.empty()) return json::Value::object_of();
    return json::parse(body);
}

// Length of the longest prefix that ends on a UTF-8 boundary. BPE splits
// multi-byte characters across tokens, so streaming must not emit half of one.
std::size_t utf8_prefix(const std::string& s) {
    for (std::size_t back = 0; back < 4 && back < s.size(); ++back) {
        const unsigned char c = static_cast<unsigned char>(s[s.size() - 1 - back]);
        if ((c & 0xC0) == 0x80) continue;  // continuation byte, keep looking
        std::size_t need = 1;
        if ((c & 0x80) == 0x00) need = 1;
        else if ((c & 0xE0) == 0xC0) need = 2;
        else if ((c & 0xF0) == 0xE0) need = 3;
        else if ((c & 0xF8) == 0xF0) need = 4;
        return (back + 1 >= need) ? s.size() : s.size() - back - 1;
    }
    return s.size();
}

// Byte-level tokenizers can emit sequences that are not valid UTF-8 (a lone
// 0xE0, a truncated three-byte character). JSON and SSE have to carry valid
// UTF-8, so each offending byte becomes U+FFFD.
std::string utf8_sanitize(const std::string& s) {
    static const char kReplacement[] = "\xEF\xBF\xBD";
    std::string out;
    out.reserve(s.size());
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::size_t need = 0;
        if (c < 0x80) need = 1;
        else if (c >= 0xC2 && c <= 0xDF) need = 2;
        else if (c >= 0xE0 && c <= 0xEF) need = 3;
        else if (c >= 0xF0 && c <= 0xF4) need = 4;
        bool ok = need != 0 && i + need <= s.size();
        for (std::size_t k = 1; ok && k < need; ++k) {
            const unsigned char next = static_cast<unsigned char>(s[i + k]);
            if ((next & 0xC0) != 0x80) ok = false;
            else if (k == 1 && c == 0xE0 && next < 0xA0) ok = false;   // overlong
            else if (k == 1 && c == 0xED && next > 0x9F) ok = false;   // surrogate
            else if (k == 1 && c == 0xF0 && next < 0x90) ok = false;   // overlong
            else if (k == 1 && c == 0xF4 && next > 0x8F) ok = false;   // > U+10FFFF
        }
        if (!ok) {
            out += kReplacement;
            ++i;
            continue;
        }
        // C0 controls carry no text: a byte-level model emits them, and they
        // render as boxes or worse. Keep the whitespace the UI understands.
        if (need == 1 && (c < 0x20) && c != '\n' && c != '\t' && c != '\r') {
            ++i;
            continue;
        }
        if (need == 1 && c == 0x7F) {
            ++i;
            continue;
        }
        out.append(s, i, need);
        i += need;
    }
    return out;
}

json::Value message_json(const ChatMessage& m) {
    json::Value v = json::Value::object_of();
    v.set("role", json::Value::string_of(m.role));
    v.set("content", json::Value::string_of(m.content));
    return v;
}

json::Value chat_meta_json(const ChatRecord& c) {
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(c.id));
    v.set("title", json::Value::string_of(c.title));
    v.set("updated", json::Value::string_of(c.updated));
    v.set("messages", json::Value::number_of(double(c.messages.size())));
    return v;
}

json::Value chat_json(const ChatRecord& c) {
    json::Value v = chat_meta_json(c);
    json::Value arr = json::Value::array_of();
    for (const ChatMessage& m : c.messages) arr.array.push_back(message_json(m));
    v.set("history", std::move(arr));
    return v;
}

json::Value model_json(const ModelEntry& m) {
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(m.id));
    v.set("name", json::Value::string_of(m.name));
    v.set("path", json::Value::string_of(m.path));
    v.set("kind", json::Value::string_of(m.kind));
    v.set("dtype", json::Value::string_of(m.dtype));
    v.set("detail", json::Value::string_of(m.detail));
    v.set("bytes", json::Value::number_of(double(m.bytes)));
    v.set("bytes_human", json::Value::string_of(human_bytes(m.bytes)));
    v.set("params", json::Value::number_of(double(m.params)));
    v.set("added", json::Value::string_of(m.added));
    v.set("ready", json::Value::boolean_of(m.kind == "vic"));
    return v;
}

json::Value job_json(const JobState& j) {
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(j.id));
    v.set("kind", json::Value::string_of(j.kind));
    v.set("model", json::Value::string_of(j.model));
    v.set("label", json::Value::string_of(j.label));
    v.set("state", json::Value::string_of(j.state));
    v.set("percent", json::Value::number_of(double(j.percent)));
    v.set("message", json::Value::string_of(j.message));
    return v;
}

}  // namespace

// ---------------------------------------------------------------- ChatStore

ChatStore::ChatStore(std::string dir) : dir_(std::move(dir)) {
    std::error_code ec;
    fs::create_directories(dir_, ec);
}

bool ChatStore::valid_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-' ||
                        c == '_';
        if (!ok) return false;
    }
    return true;
}

std::string ChatStore::create(const std::string& title) const {
    static std::atomic<unsigned> counter{0};
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::system_clock::now().time_since_epoch())
                        .count();
    char buf[48];
    std::snprintf(buf, sizeof buf, "c%llx%02x", static_cast<unsigned long long>(ms), counter++ & 0xFF);
    ChatRecord chat;
    chat.id = buf;
    chat.title = title.empty() ? "New chat" : title;
    chat.updated = now_iso();
    save(chat);
    return chat.id;
}

bool ChatStore::save(const ChatRecord& chat) const {
    if (!valid_id(chat.id)) return false;
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(chat.id));
    v.set("title", json::Value::string_of(chat.title));
    v.set("updated", json::Value::string_of(chat.updated));
    json::Value arr = json::Value::array_of();
    for (const ChatMessage& m : chat.messages) {
        json::Value msg = json::Value::object_of();
        msg.set("role", json::Value::string_of(m.role));
        msg.set("content", json::Value::string_of(m.content));
        arr.array.push_back(std::move(msg));
    }
    v.set("messages", std::move(arr));
    try {
        write_json_file((fs::path(dir_) / (chat.id + ".json")).string(), v);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

bool ChatStore::load(const std::string& id, ChatRecord* out) const {
    if (!valid_id(id)) return false;
    bool ok = false;
    const json::Value v = read_json_file((fs::path(dir_) / (id + ".json")).string(), &ok);
    if (!ok || !v.is_object()) return false;
    ChatRecord chat;
    chat.id = id;
    chat.title = v.find("title") != nullptr ? v.find("title")->str_or("New chat") : "New chat";
    chat.updated = v.find("updated") != nullptr ? v.find("updated")->str_or("") : "";
    if (const json::Value* msgs = v.find("messages"); msgs != nullptr && msgs->is_array()) {
        for (const json::Value& m : msgs->array) {
            ChatMessage msg;
            msg.role = m.find("role") != nullptr ? m.find("role")->str_or("user") : "user";
            msg.content = m.find("content") != nullptr ? m.find("content")->str_or("") : "";
            chat.messages.push_back(std::move(msg));
        }
    }
    if (out != nullptr) *out = std::move(chat);
    return true;
}

bool ChatStore::remove(const std::string& id) const {
    if (!valid_id(id)) return false;
    std::error_code ec;
    return fs::remove((fs::path(dir_) / (id + ".json")).string(), ec) && !ec;
}

std::vector<ChatRecord> ChatStore::list() const {
    std::vector<ChatRecord> out;
    std::error_code ec;
    if (!fs::exists(dir_, ec)) return out;
    for (const auto& entry : fs::directory_iterator(dir_, ec)) {
        if (entry.path().extension() != ".json") continue;
        ChatRecord chat;
        if (load(entry.path().stem().string(), &chat)) out.push_back(std::move(chat));
    }
    std::sort(out.begin(), out.end(),
              [](const ChatRecord& a, const ChatRecord& b) { return a.updated > b.updated; });
    return out;
}

// ------------------------------------------------------------ ModelRegistry

ModelRegistry::ModelRegistry(std::string file) : file_(std::move(file)) { load_file(); }

void ModelRegistry::load_file() {
    bool ok = false;
    const json::Value v = read_json_file(file_, &ok);
    entries_.clear();
    if (!ok || !v.is_object()) return;
    const json::Value* list = v.find("models");
    if (list == nullptr || !list->is_array()) return;
    for (const json::Value& m : list->array) {
        ModelEntry e;
        e.id = m.find("id") != nullptr ? m.find("id")->str_or("") : "";
        e.name = m.find("name") != nullptr ? m.find("name")->str_or("") : "";
        e.path = m.find("path") != nullptr ? m.find("path")->str_or("") : "";
        e.added = m.find("added") != nullptr ? m.find("added")->str_or("") : "";
        if (!e.id.empty() && !e.path.empty()) entries_.push_back(std::move(e));
    }
}

void ModelRegistry::save_file() const {
    json::Value v = json::Value::object_of();
    json::Value arr = json::Value::array_of();
    for (const ModelEntry& e : entries_) {
        json::Value m = json::Value::object_of();
        m.set("id", json::Value::string_of(e.id));
        m.set("name", json::Value::string_of(e.name));
        m.set("path", json::Value::string_of(e.path));
        m.set("added", json::Value::string_of(e.added));
        arr.array.push_back(std::move(m));
    }
    v.set("models", std::move(arr));
    try {
        write_json_file(file_, v);
    } catch (const std::exception&) {
        // Losing the registry is not worth crashing the UI over; the models are
        // still on disk and can be re-added.
    }
}

bool ModelRegistry::describe(const std::string& path, ModelEntry* out, std::string* error) {
    std::error_code ec;
    fs::path p(path);
    if (path.empty() || !fs::exists(p, ec)) {
        if (error != nullptr) *error = "path does not exist: " + path;
        return false;
    }
    ModelEntry e;
    e.path = fs::absolute(p, ec).lexically_normal().string();
    e.added = now_iso();
    // A lone shard is still a checkpoint: describe the directory that holds it
    // so adding one file works the same as adding the whole model.
    if (fs::is_regular_file(p, ec) && fs::exists(p.parent_path() / "config.json", ec) &&
        (p.extension() == ".safetensors" || p.extension() == ".bin" || p.extension() == ".pt" ||
         p.extension() == ".pth")) {
        p = p.parent_path();
    }
    // A .gguf is a whole model in one file, so it describes itself.
    if (fs::is_regular_file(p, ec) && p.extension() == ".gguf") {
        try {
            GgufFile gguf(p.string());
            e.kind = "hf";
            e.name = p.stem().string();
            e.dtype = "gguf";
            e.bytes = fs::file_size(p, ec);
            const std::string arch = gguf.meta_string("general.architecture");
            std::size_t unsupported = 0;
            for (const GgufTensor& t : gguf.tensors()) {
                if (!ggml_type_supported(t.type)) ++unsupported;
            }
            std::ostringstream detail;
            detail << gguf.tensors().size() << " tensors, " << (arch.empty() ? "unknown arch" : arch) << ", "
                   << human_bytes(e.bytes) << " - convert to .vic to run it";
            e.detail = detail.str();
            e.id = "m" + fnv_hex(e.path);
            if (unsupported > 0) {
                e.detail += " (" + std::to_string(unsupported) + " tensors use a quantisation this build cannot read)";
            }
            if (out != nullptr) *out = std::move(e);
            return true;
        } catch (const std::exception& ex) {
            if (error != nullptr) *error = ex.what();
            return false;
        }
    }
    if (fs::is_regular_file(p, ec)) {
        if (p.extension() != ".vic") {
            if (error != nullptr) *error = "not a .vic file: " + path;
            return false;
        }
        std::unique_ptr<VicModel> model;
        try {
            OpenOptions opts;
            opts.verify_crc = false;  // described for the UI, verified on load
            model = VicModel::open(e.path, opts);
        } catch (const std::exception& ex) {
            if (error != nullptr) *error = ex.what();
            return false;
        }
        const ModelConfig cfg = config_from_header(model->header());
        e.kind = "vic";
        e.name = p.stem().string();
        if (const json::Value* q = model->header().find("quant"); q != nullptr) {
            e.dtype = q->is_string() ? q->str()
                                     : (q->find("scheme") != nullptr ? q->find("scheme")->str_or("?") : "?");
        }
        e.bytes = model->file_size();
        e.params = model->param_count();
        std::ostringstream detail;
        detail << cfg.num_layers << " layers, " << cfg.num_heads << "/" << cfg.num_kv_heads << " heads, "
               << cfg.vocab_size << " vocab, ctx " << cfg.max_ctx;
        e.detail = detail.str();
        e.id = "m" + fnv_hex(e.path);
        if (out != nullptr) *out = std::move(e);
        return true;
    }
    if (fs::is_directory(p, ec)) {
        if (!fs::exists(p / "config.json", ec)) {
            if (error != nullptr) *error = "not a Hugging Face model directory (no config.json)";
            return false;
        }
        std::uint64_t bytes = 0;
        std::size_t shards = 0;
        std::string weights;
        for (const auto& f : fs::directory_iterator(p, ec)) {
            const std::string ext = f.path().extension().string();
            const bool st = ext == ".safetensors";
            const bool pt = ext == ".bin" || ext == ".pt" || ext == ".pth";
            if (!st && !pt) continue;
            bytes += static_cast<std::uint64_t>(fs::file_size(f.path(), ec));
            ++shards;
            weights = st ? "safetensors" : "pytorch";
        }
        if (shards == 0) {
            if (error != nullptr) *error = "no *.safetensors, *.bin or *.pt weights in " + path;
            return false;
        }
        e.kind = "hf";
        e.name = p.filename().string();
        e.dtype = weights;
        e.bytes = bytes;
        std::ostringstream detail;
        detail << shards << " shard" << (shards == 1 ? "" : "s") << ", " << human_bytes(bytes)
               << " - convert to .vic to run it";
        e.detail = detail.str();
        e.id = "m" + fnv_hex(e.path);
        if (out != nullptr) *out = std::move(e);
        return true;
    }
    if (error != nullptr) {
        const std::string ext = p.extension().string();
        if (ext == ".bin" || ext == ".pt" || ext == ".pth" || ext == ".ckpt") {
            *error = "a " + ext + " file needs its model folder (config.json + tokenizer.json) beside it";
        } else if (ext == ".safetensors") {
            *error = "no config.json next to " + path + ": a single shard needs its model directory";
        } else {
            *error = "not a file or directory: " + path;
        }
    }
    return false;
}

void ModelRegistry::refresh() {
    for (ModelEntry& e : entries_) {
        ModelEntry fresh;
        std::string error;
        if (describe(e.path, &fresh, &error)) {
            const std::string id = e.id;
            const std::string added = e.added;
            e = std::move(fresh);
            e.id = id;
            if (!added.empty()) e.added = added;
        } else {
            e.kind = "missing";
            e.detail = error;
        }
    }
    save_file();
}

bool ModelRegistry::add(const std::string& path, std::string* error) {
    ModelEntry e;
    if (!describe(path, &e, error)) return false;
    for (const ModelEntry& existing : entries_) {
        if (existing.path == e.path) {
            if (error != nullptr) *error = "already added: " + e.name;
            return false;
        }
    }
    entries_.push_back(e);
    save_file();
    return true;
}

bool ModelRegistry::remove(const std::string& id) {
    const auto it = std::find_if(entries_.begin(), entries_.end(),
                                 [&](const ModelEntry& e) { return e.id == id; });
    if (it == entries_.end()) return false;
    entries_.erase(it);
    save_file();
    return true;
}

bool ModelRegistry::update_path(const std::string& id, const std::string& path, std::string* error) {
    const auto it = std::find_if(entries_.begin(), entries_.end(),
                                 [&](const ModelEntry& e) { return e.id == id; });
    if (it == entries_.end()) {
        if (error != nullptr) *error = "unknown model " + id;
        return false;
    }
    ModelEntry fresh;
    if (!describe(path, &fresh, error)) return false;
    const std::string keep_id = it->id;
    const std::string keep_added = it->added;
    *it = std::move(fresh);
    it->id = keep_id;
    it->added = keep_added;
    save_file();
    return true;
}

const ModelEntry* ModelRegistry::find(const std::string& id) const {
    for (const ModelEntry& e : entries_) {
        if (e.id == id) return &e;
    }
    return nullptr;
}

// ------------------------------------------------------------ prompt format

std::string format_chat_prompt(const Tokenizer& tokenizer, const std::vector<ChatMessage>& messages,
                               bool* chatml) {
    const bool use_chatml = tokenizer.encode("<|im_start|>").size() == 1 && tokenizer.encode("<|im_end|>").size() == 1;
    if (chatml != nullptr) *chatml = use_chatml;
    std::string prompt;
    if (use_chatml) {
        for (const ChatMessage& m : messages) {
            if (m.content.empty()) continue;
            prompt += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
        prompt += "<|im_start|>assistant\n";
        return prompt;
    }
    for (const ChatMessage& m : messages) {
        if (m.content.empty()) continue;
        if (m.role == "system") prompt += "System: " + m.content + "\n\n";
        else if (m.role == "assistant") prompt += "Assistant: " + m.content + "\n\n";
        else prompt += "User: " + m.content + "\n\n";
    }
    prompt += "Assistant:";
    return prompt;
}

// ------------------------------------------------------------------- Studio

struct Studio::LoadedModel {
    std::unique_ptr<VicModel> model;
    Tokenizer tokenizer;
    ModelConfig config;
    std::string path;
    std::string name;
};

Studio::Studio(StudioOptions options)
    : options_(std::move(options)),
      chats_(home_dir_for(options_.home) + "/chats"),
      models_(home_dir_for(options_.home) + "/models.json"),
      keys_(home_dir_for(options_.home) + "/keys.json"),
      agents_(home_dir_for(options_.home) + "/agents.json"),
      transcripts_(home_dir_for(options_.home) + "/agents"),
      audit_(home_dir_for(options_.home) + "/audit.jsonl"),
      mcp_(home_dir_for(options_.home) + "/mcp.json", options_.self) {
    if (options_.models_dir.empty()) options_.models_dir = "models";
    models_.refresh();
    agents_.load();
    std::error_code ec;
    for (const Agent& agent : agents_.agents()) {
        std::filesystem::create_directories(agents_.workspace(agent.id), ec);
    }
}

std::string Studio::home_dir_for(const std::string& configured) {
    return configured.empty() ? home_dir() : configured;
}

void Studio::remember_active(const std::string& model_id) const {
    json::Value v = json::Value::object_of();
    v.set("model", json::Value::string_of(model_id));
    try {
        write_json_file(home() + "/active.json", v);
    } catch (const std::exception&) {
        // Not fatal: the next start just will not auto-load.
    }
}

Studio::~Studio() { stop(); }

bool Studio::start(std::string* error) {
    http::ServerOptions so;
    so.host = options_.host;
    so.port = options_.port;
    server_ = std::make_unique<http::Server>(
        [this](const http::Request& req, http::Response& res) { handle(req, res); });
    if (!server_->start(so, error)) {
        server_.reset();
        return false;
    }
    port_ = server_->port();
    if (options_.autoload) {
        bool ok = false;
        const json::Value saved = read_json_file(home() + "/active.json", &ok);
        const std::string id = ok && saved.find("model") != nullptr ? saved.find("model")->str_or("") : "";
        const ModelEntry* entry = id.empty() ? nullptr : models_.find(id);
        if (entry != nullptr && entry->kind == "vic") start_job("load", id, "Load " + entry->name);
    }
    const std::string shown = (options_.host == "0.0.0.0" || options_.host.empty()) ? "localhost" : options_.host;
    url_ = "http://" + shown + ":" + std::to_string(port_);
    running_ = true;
    return true;
}

void Studio::serve() {
    if (server_) server_->serve();
}

void Studio::stop() {
    // Keep the server object alive: serve() may still be on its way out of the
    // accept loop, and the caller's thread is the one running it.
    if (server_) server_->stop();
    running_ = false;
}

json::Value Studio::state_json() {
    json::Value state = json::Value::object_of();
    std::vector<JobState> jobs;
    std::shared_ptr<LoadedModel> loaded;
    std::string model_id;
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs = jobs_;
        loaded = model_;
        model_id = model_id_;
    }
    json::Value models = json::Value::array_of();
    for (const ModelEntry& m : models_.entries()) models.array.push_back(model_json(m));
    state.set("models", std::move(models));

    json::Value chat_list = json::Value::array_of();
    for (const ChatRecord& c : chats_.list()) chat_list.array.push_back(chat_meta_json(c));
    state.set("chats", std::move(chat_list));

    json::Value job_list = json::Value::array_of();
    for (const JobState& j : jobs) job_list.array.push_back(job_json(j));
    state.set("jobs", std::move(job_list));

    state.set("active_model", json::Value::string_of(loaded != nullptr ? model_id : ""));
    state.set("active_name", json::Value::string_of(loaded != nullptr ? loaded->name : ""));
    state.set("ready", json::Value::boolean_of(loaded != nullptr));

    json::Value engine = json::Value::object_of();
    engine.set("isa", json::Value::string_of(ax::kernels().name));
    engine.set("precision", json::Value::string_of(ax::precision() == ax::Precision::Int8 ? "int8 W8A8" : "fp32"));
    engine.set("threads", json::Value::number_of(double(ax::threads())));
    engine.set("version", json::Value::string_of("VicLLM 0.1.0"));
    state.set("engine", std::move(engine));

    state.set("home", json::Value::string_of(options_.home.empty() ? home_dir() : options_.home));
    state.set("models_dir", json::Value::string_of(options_.models_dir));
    return state;
}

void Studio::api_state(http::Response& res) { send_json(res, 200, state_json()); }

void Studio::start_job(const std::string& kind, const std::string& model_id, const std::string& label) {
    JobState job;
    job.id = "j" + std::to_string(++job_counter_);
    job.kind = kind;
    job.model = model_id;
    job.label = label;
    job.state = "running";
    job.message = "starting";
    {
        std::lock_guard<std::mutex> lock(mu_);
        jobs_.push_back(job);
        if (jobs_.size() > 32) jobs_.erase(jobs_.begin());
    }

    const std::string job_id = job.id;
    const ModelEntry* entry = models_.find(model_id);
    const std::string path = entry != nullptr ? entry->path : std::string();
    const std::string name = entry != nullptr ? entry->name : std::string("model");

    std::thread([this, job_id, kind, model_id, path, name]() {
        const auto update = [&](const std::string& message, int percent) {
            std::lock_guard<std::mutex> lock(mu_);
            for (JobState& j : jobs_) {
                if (j.id != job_id) continue;
                j.message = message;
                if (percent >= 0) j.percent = percent;
            }
        };
        const auto finish = [&](const std::string& state, const std::string& message) {
            std::lock_guard<std::mutex> lock(mu_);
            for (JobState& j : jobs_) {
                if (j.id != job_id) continue;
                j.state = state;
                j.message = message;
                if (state == "done") j.percent = 100;
            }
            if (state == "failed") last_error_ = message;
        };
        try {
            if (kind == "convert") {
                ConvertOptions co;
                co.quant = options_.quant;
                co.embed_quant = "q8";
                co.norm_quant = "f16";
                co.group = 32;
                co.verbose = false;
                co.on_progress = [&](std::size_t done, std::size_t total, const std::string& tensor) {
                    const int pct = total > 0 ? int(90.0 * double(done) / double(total)) + 5 : 10;
                    update("quantising " + tensor, pct);
                };
                std::error_code ec;
                fs::create_directories(options_.models_dir, ec);
                const std::string out = (fs::path(options_.models_dir) / (name + "-q8.vic")).string();
                update("reading weights", 3);
                const ConvertStats stats = convert_checkpoint(path, out, co);
                update("indexing " + out, 97);
                std::string error;
                if (!models_.update_path(model_id, out, &error)) throw VicError(error);
                std::ostringstream msg;
                msg << "converted " << stats.tensor_count << " tensors to " << out << " ("
                    << human_bytes(stats.file_bytes) << ")";
                finish("done", msg.str());
            } else if (kind == "load") {
                update("opening " + path, 15);
                auto loaded = std::make_shared<LoadedModel>();
                OpenOptions open_options;
                loaded->model = VicModel::open(path, open_options);
                update("reading tokenizer", 55);
                loaded->tokenizer = Tokenizer::from_header(loaded->model->header());
                loaded->config = config_from_header(loaded->model->header());
                loaded->path = path;
                loaded->name = name;
                update("warming kernels", 85);
                {
                    // One tiny forward pass so the first user message is not
                    // paying for lazy tier validation.
                    LlamaRuntime probe(loaded->model.get(), std::min(loaded->config.max_ctx, 64));
                    std::vector<std::int32_t> ids(1, 1);
                    std::vector<float> logits(static_cast<std::size_t>(loaded->config.vocab_size));
                    probe.forward(ids.data(), 1, logits.data());
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    model_ = loaded;
                    model_id_ = model_id;
                }
                remember_active(model_id);
                finish("done", "loaded " + name + " (" + std::to_string(loaded->config.max_ctx) + " ctx)");
            } else {
                finish("failed", "unknown job kind " + kind);
            }
        } catch (const std::exception& e) {
            finish("failed", e.what());
        }
    }).detach();
}

std::shared_ptr<Studio::LoadedModel> Studio::active_model() const {
    std::lock_guard<std::mutex> lock(mu_);
    return model_;
}

std::string Studio::chat_title_from(const std::vector<ChatMessage>& messages) const {
    for (const ChatMessage& m : messages) {
        if (m.role != "user" || m.content.empty()) continue;
        std::string title;
        for (char c : m.content) {
            if (c == '\n') break;
            title.push_back(c);
            if (title.size() >= 48) break;
        }
        while (!title.empty() && (title.back() == ' ' || title.back() == '\t')) title.pop_back();
        if (title.empty()) title = "New chat";
        return title;
    }
    return "New chat";
}

void Studio::api_models(const http::Request& req, http::Response& res) {
    const std::string method = req.method;
    if (method == "GET") {
        json::Value out = json::Value::object_of();
        models_.refresh();
        json::Value arr = json::Value::array_of();
        for (const ModelEntry& m : models_.entries()) arr.array.push_back(model_json(m));
        out.set("models", std::move(arr));
        send_json(res, 200, out);
        return;
    }
    if (method != "POST") {
        send_error(res, 405, "use GET or POST");
        return;
    }
    // POST /api/models            {"path": "..."}     add
    // POST /api/models/<id>/activate                   load for chatting
    // POST /api/models/<id>/convert                    safetensors -> .vic
    // POST /api/models/<id>/remove                     forget (keeps the file)
    const std::string& path = req.path;
    const std::string prefix = "/api/models/";
    if (path.rfind(prefix, 0) == 0) {
        const std::string rest = path.substr(prefix.size());
        const std::size_t slash = rest.find('/');
        const std::string id = slash == std::string::npos ? rest : rest.substr(0, slash);
        const std::string action = slash == std::string::npos ? std::string() : rest.substr(slash + 1);
        const ModelEntry* entry = models_.find(id);
        if (entry == nullptr) {
            send_error(res, 404, "unknown model");
            return;
        }
        if (action == "remove") {
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (model_id_ == id) {
                    model_.reset();
                    model_id_.clear();
                    remember_active("");
                }
            }
            models_.remove(id);
            send_json(res, 200, state_json());
            return;
        }
        if (action == "convert") {
            if (entry->kind != "hf") {
                send_error(res, 400, "only Hugging Face checkpoints need converting");
                return;
            }
            start_job("convert", id, "Convert " + entry->name);
            send_json(res, 202, state_json());
            return;
        }
        if (action == "activate") {
            if (entry->kind != "vic") {
                send_error(res, 400, "convert this checkpoint first");
                return;
            }
            start_job("load", id, "Load " + entry->name);
            send_json(res, 202, state_json());
            return;
        }
        send_error(res, 404, "unknown model action");
        return;
    }

    json::Value body;
    try {
        body = must_parse(req.body);
    } catch (const std::exception& e) {
        send_error(res, 400, std::string("bad JSON: ") + e.what());
        return;
    }
    const std::string p = body.find("path") != nullptr ? body.find("path")->str_or("") : "";
    if (p.empty()) {
        send_error(res, 400, "missing \"path\"");
        return;
    }
    std::string error;
    if (!models_.add(p, &error)) {
        send_error(res, 400, error);
        return;
    }
    // A checkpoint that is not a .vic is useless until it is converted, so
    // adding one converts it straight away instead of waiting to be asked.
    if (!models_.entries().empty()) {
        const ModelEntry& added = models_.entries().back();
        if (added.kind == "hf") start_job("convert", added.id, "Convert " + added.name);
    }
    send_json(res, 200, state_json());
}

void Studio::api_jobs(http::Response& res) {
    std::lock_guard<std::mutex> lock(mu_);
    json::Value arr = json::Value::array_of();
    for (const JobState& j : jobs_) arr.array.push_back(job_json(j));
    json::Value out = json::Value::object_of();
    out.set("jobs", std::move(arr));
    send_json(res, 200, out);
}


/* ---------------------------------------------------------------- sandbox */

namespace {

// The fetch tool needs TLS, which the zero-dependency client cannot do, so it
// drives the system curl when it is installed. argv form, never a shell.
struct FetchResult {
    long status = 0;
    std::string title;
    std::string text;
    std::string error;
};

std::string collapse_whitespace(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    bool space = false;
    for (const char ch : in) {
        const bool is_space = ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n';
        if (is_space) {
            space = true;
            continue;
        }
        if (space && !out.empty()) out.push_back(' ');
        space = false;
        out.push_back(ch);
    }
    return out;
}

std::string strip_html(const std::string& html, std::string* title) {
    std::string text;
    text.reserve(html.size() / 2);
    for (std::size_t i = 0; i < html.size();) {
        if (html.compare(i, 7, "<script") == 0 || html.compare(i, 6, "<style") == 0) {
            const std::string close = html.compare(i, 7, "<script") == 0 ? "</script>" : "</style>";
            const std::size_t end = html.find(close, i);
            i = end == std::string::npos ? html.size() : end + close.size();
            continue;
        }
        if (html[i] == '<') {
            if (html.compare(i, 7, "<title>") == 0) {
                const std::size_t end = html.find("</title>", i);
                if (end != std::string::npos && title != nullptr) {
                    *title = collapse_whitespace(html.substr(i + 7, end - i - 7));
                }
            }
            const std::size_t end = html.find('>', i);
            i = end == std::string::npos ? html.size() : end + 1;
            text.push_back(' ');
            continue;
        }
        text.push_back(html[i]);
        ++i;
    }
    struct Entity {
        const char* from;
        const char* to;
    };
    static const Entity kEntities[] = {{"&nbsp;", " "}, {"&amp;", "&"}, {"&lt;", "<"}, {"&gt;", ">"},
                                       {"&quot;", "\""}, {"&#39;", "'"}};
    for (const Entity& entity : kEntities) {
        std::size_t pos = 0;
        while ((pos = text.find(entity.from, pos)) != std::string::npos) {
            text.replace(pos, std::strlen(entity.from), entity.to);
            pos += std::strlen(entity.to);
        }
    }
    return collapse_whitespace(text);
}

FetchResult fetch_url(const std::string& url) {
    FetchResult result;
    if (url.rfind("http://", 0) != 0 && url.rfind("https://", 0) != 0) {
        result.error = "only http:// and https:// urls are fetched";
        return result;
    }
    std::string curl;
    for (const std::string& candidate : plat::curl_candidates()) {
        if (plat::is_executable(candidate.c_str())) {
            curl = candidate;
            break;
        }
    }
    if (curl.empty()) {
        result.error = "the fetch tool needs curl installed";
        return result;
    }
    const std::vector<std::string> argv = {curl,          "-sS",  "-L",          "--max-time", "20",
                                           "--max-filesize", "2097152", "-A", "vic-studio/1.0", url};
    const plat::ProcResult proc = plat::run_process(argv, true);
    if (proc.status != 0) {
        result.status = proc.status < 0 ? 1 : proc.status;
        result.error = proc.out.empty() ? "fetch failed (curl exit " + std::to_string(result.status) + ")"
                                        : collapse_whitespace(proc.out);
        return result;
    }
    result.text = strip_html(proc.out, &result.title);
    if (result.text.size() > 20000) result.text = result.text.substr(0, 20000) + " ...";
    return result;
}

}  // namespace

void Studio::api_box(const http::Request& req, http::Response& res) {
    const box::Store store;
    if (req.path == "/api/box/images") {
        json::Value arr = json::Value::array_of();
        for (const box::ImageInfo& image : store.images()) {
            json::Value item = json::Value::object_of();
            item.set("name", json::Value::string_of(image.name));
            item.set("created", json::Value::string_of(image.created));
            item.set("digest", json::Value::string_of(image.digest));
            item.set("bytes", json::Value::number_of(static_cast<double>(image.bytes)));
            item.set("files", json::Value::number_of(static_cast<double>(image.files)));
            json::Value cmd = json::Value::array_of();
            for (const auto& arg : image.cmd) cmd.array.push_back(json::Value::string_of(arg));
            item.set("cmd", std::move(cmd));
            arr.array.push_back(std::move(item));
        }
        json::Value out = json::Value::object_of();
        out.set("images", std::move(arr));
        out.set("home", json::Value::string_of(store.home()));
        out.set("root", json::Value::boolean_of(plat::effective_uid() == 0));
        send_json(res, 200, out);
        return;
    }
    if (req.path == "/api/box/containers") {
        json::Value arr = json::Value::array_of();
        for (const box::ContainerInfo& c : store.containers()) {
            json::Value item = json::Value::object_of();
            item.set("id", json::Value::string_of(c.id));
            item.set("image", json::Value::string_of(c.image));
            item.set("status", json::Value::string_of(c.status));
            item.set("exit_code", json::Value::number_of(c.exit_code));
            item.set("command", json::Value::string_of(c.command));
            item.set("started", json::Value::string_of(c.started));
            arr.array.push_back(std::move(item));
        }
        json::Value out = json::Value::object_of();
        out.set("containers", std::move(arr));
        send_json(res, 200, out);
        return;
    }
    if (req.path == "/api/box/run") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        api_box_run(req, res);
        return;
    }
    send_error(res, 404, "unknown box endpoint");
}

void Studio::api_box_run(const http::Request& req, http::Response& res) {
    if (!res.open_stream(200, "text/event-stream")) return;
    const auto emit = [&](const char* type, const char* key, const std::string& value) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of(type));
        if (key != nullptr) ev.set(key, json::Value::string_of(value));
        res.write_event(json::dump(ev));
    };
    const auto fail = [&](const std::string& message) {
        emit("error", "error", message);
        res.close();
    };
    if (plat::effective_uid() != 0) {
        fail("the sandbox needs root: start `sudo vic ui` (it is a container runtime)");
        return;
    }
    json::Value body;
    try {
        body = must_parse(req.body);
    } catch (const std::exception& e) {
        fail(std::string("bad JSON: ") + e.what());
        return;
    }
    box::Spec spec;
    spec.image = body.find("image") != nullptr ? body.find("image")->str_or("") : "";
    if (spec.image.empty()) {
        fail("image is required");
        return;
    }
    if (const json::Value* cmd = body.find("cmd"); cmd != nullptr) {
        if (cmd->is_array()) {
            for (const json::Value& part : cmd->array) spec.cmd.push_back(part.str_or(""));
        } else if (cmd->is_string() && !cmd->str().empty()) {
            spec.cmd = {"/bin/sh", "-c", cmd->str()};
        }
    }
    if (const json::Value* env = body.find("env"); env != nullptr && env->is_object()) {
        for (const auto& pair : env->object) spec.env.push_back(pair.first + "=" + pair.second.str_or(""));
    }
    if (body.find("memory_mb") != nullptr) {
        spec.limits.memory_bytes = static_cast<std::int64_t>(body.find("memory_mb")->int_or(512)) * 1024 * 1024;
    }
    if (body.find("cpus") != nullptr) spec.limits.cpus = body.find("cpus")->num_or(1.0);
    if (body.find("pids") != nullptr) spec.limits.pids = static_cast<int>(body.find("pids")->int_or(256));
    if (body.find("network") != nullptr) spec.network = body.find("network")->bool_or(true);
    const int timeout_ms = body.find("timeout_s") != nullptr
                               ? static_cast<int>(body.find("timeout_s")->int_or(60) * 1000)
                               : 0;

    std::lock_guard<std::mutex> lock(box_mu_);
    const box::Result result = box::run(
        spec, [&](const char* data, std::size_t n) { emit("output", "text", std::string(data, n)); }, timeout_ms);
    if (!result.ok()) {
        fail(result.error);
        return;
    }
    json::Value done = json::Value::object_of();
    done.set("type", json::Value::string_of("exit"));
    done.set("code", json::Value::number_of(result.exit_code));
    done.set("id", json::Value::string_of(result.id));
    res.write_event(json::dump(done));
    res.close();
}

void Studio::api_tools(const http::Request& req, http::Response& res) {
    if (req.path == "/api/tools" && req.method == "GET") {
        json::Value arr = json::Value::array_of();
        const std::pair<const char*, const char*> tools[] = {
            {"box_images", "list sandbox images (GET /api/box/images)"},
            {"box_run", "run a command in a container (POST /api/box/run, SSE output)"},
            {"box_containers", "list container records (GET /api/box/containers)"},
            {"web_fetch", "fetch a URL as text (POST /api/tools/fetch {\"url\":...})"},
        };
        for (const auto& tool : tools) {
            json::Value item = json::Value::object_of();
            item.set("name", json::Value::string_of(tool.first));
            item.set("description", json::Value::string_of(tool.second));
            arr.array.push_back(std::move(item));
        }
        json::Value out = json::Value::object_of();
        out.set("tools", std::move(arr));
        send_json(res, 200, out);
        return;
    }
    if (req.path == "/api/tools/fetch") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        std::string url;
        try {
            const json::Value body = must_parse(req.body);
            url = body.find("url") != nullptr ? body.find("url")->str_or("") : "";
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        const FetchResult fetched = fetch_url(url);
        if (!fetched.error.empty()) {
            send_error(res, 400, fetched.error);
            return;
        }
        json::Value out = json::Value::object_of();
        out.set("url", json::Value::string_of(url));
        out.set("title", json::Value::string_of(fetched.title));
        out.set("text", json::Value::string_of(fetched.text));
        send_json(res, 200, out);
        return;
    }
    send_error(res, 404, "unknown tool endpoint");
}

void Studio::api_chats(const http::Request& req, http::Response& res) {
    const std::string& path = req.path;
    if (path == "/api/chats") {
        if (req.method == "GET") {
            json::Value arr = json::Value::array_of();
            for (const ChatRecord& c : chats_.list()) arr.array.push_back(chat_meta_json(c));
            json::Value out = json::Value::object_of();
            out.set("chats", std::move(arr));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "POST") {
            std::string title = "New chat";
            if (!req.body.empty()) {
                try {
                    const json::Value body = must_parse(req.body);
                    title = body.find("title") != nullptr ? body.find("title")->str_or(title) : title;
                } catch (const std::exception&) {
                    // a title is optional
                }
            }
            const std::string id = chats_.create(title);
            json::Value out = json::Value::object_of();
            out.set("id", json::Value::string_of(id));
            out.set("state", state_json());
            send_json(res, 200, out);
            return;
        }
        send_error(res, 405, "use GET or POST");
        return;
    }

    const std::string id = path.substr(std::string("/api/chats/").size());
    if (req.method == "GET") {
        ChatRecord chat;
        if (!chats_.load(id, &chat)) {
            send_error(res, 404, "unknown chat");
            return;
        }
        send_json(res, 200, chat_json(chat));
        return;
    }
    if (req.method == "PATCH" || req.method == "POST") {
        ChatRecord chat;
        if (!chats_.load(id, &chat)) {
            send_error(res, 404, "unknown chat");
            return;
        }
        try {
            const json::Value body = must_parse(req.body);
            if (const json::Value* t = body.find("title"); t != nullptr && t->is_string()) {
                std::string title = t->str();
                if (!title.empty()) chat.title = title.substr(0, 120);
            }
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        chat.updated = now_iso();
        chats_.save(chat);
        send_json(res, 200, chat_json(chat));
        return;
    }
    if (req.method == "DELETE") {
        if (!chats_.remove(id)) {
            send_error(res, 404, "unknown chat");
            return;
        }
        json::Value out = json::Value::object_of();
        out.set("ok", json::Value::boolean_of(true));
        out.set("state", state_json());
        send_json(res, 200, out);
        return;
    }
    send_error(res, 405, "use GET, PATCH or DELETE");
}

// ------------------------------------------------------- OpenAI-compatible API

namespace {

void send_openai_error(http::Response& res, int status, const std::string& message,
                       const std::string& type = "invalid_request_error", const std::string& code = "") {
    json::Value error = json::Value::object_of();
    error.set("message", json::Value::string_of(message));
    error.set("type", json::Value::string_of(type));
    error.set("param", json::Value());
    error.set("code", code.empty() ? json::Value() : json::Value::string_of(code));
    json::Value out = json::Value::object_of();
    out.set("error", std::move(error));
    send_json(res, status, out);
}

std::string bearer_token(const http::Request& req) {
    const std::string auth = req.header("authorization");
    if (auth.size() > 7 && (auth.compare(0, 7, "Bearer ") == 0 || auth.compare(0, 7, "bearer ") == 0)) {
        return auth.substr(7);
    }
    return req.header("x-api-key");
}

std::string completion_id() {
    static std::atomic<std::uint64_t> counter{0};
    const std::uint64_t n = ++counter;
    char buf[48];
    std::snprintf(buf, sizeof(buf), "chatcmpl-vic%llx%llx", static_cast<unsigned long long>(std::time(nullptr)),
                  static_cast<unsigned long long>(n));
    return buf;
}

std::string first_stop(const json::Value& body) {
    const json::Value* stop = body.find("stop");
    if (stop == nullptr) return std::string();
    if (stop->is_string()) return stop->str();
    if (stop->is_array() && !stop->array.empty() && stop->array[0].is_string()) return stop->array[0].str();
    return std::string();
}

}  // namespace

const ApiKey* Studio::authorize(const http::Request& req) { return keys_.verify(bearer_token(req)); }

void Studio::api_openai(const http::Request& req, http::Response& res) {
    const std::string& path = req.path;
    if (path == "/v1/models" || path == "/v1/models/") {
        if (req.method != "GET") {
            send_openai_error(res, 405, "GET only");
            return;
        }
        if (authorize(req) == nullptr) {
            send_openai_error(res, 401, "Incorrect API key provided. Create one in Vic Studio under API.",
                              "invalid_request_error", "invalid_api_key");
            return;
        }
        std::shared_ptr<LoadedModel> loaded = active_model();
        json::Value entry = json::Value::object_of();
        entry.set("id", json::Value::string_of(loaded != nullptr ? loaded->name : "vic"));
        entry.set("object", json::Value::string_of("model"));
        entry.set("created", json::Value::number_of(double(std::time(nullptr))));
        entry.set("owned_by", json::Value::string_of("vic"));
        json::Value data = json::Value::array_of();
        data.array.push_back(std::move(entry));
        json::Value out = json::Value::object_of();
        out.set("object", json::Value::string_of("list"));
        out.set("data", std::move(data));
        send_json(res, 200, out);
        return;
    }
    if (path == "/v1/chat/completions" || path == "/v1/chat/completions/") {
        if (req.method != "POST") {
            send_openai_error(res, 405, "POST only");
            return;
        }
        openai_complete(req, res, false);
        return;
    }
    if (path == "/v1/completions" || path == "/v1/completions/") {
        if (req.method != "POST") {
            send_openai_error(res, 405, "POST only");
            return;
        }
        openai_complete(req, res, true);
        return;
    }
    send_openai_error(res, 404, "unknown endpoint '" + path + "'", "invalid_request_error", "not_found");
}

void Studio::openai_complete(const http::Request& req, http::Response& res, bool completions) {
    if (authorize(req) == nullptr) {
        send_openai_error(res, 401, "Incorrect API key provided. Create one in Vic Studio under API.",
                          "invalid_request_error", "invalid_api_key");
        return;
    }
    json::Value body;
    try {
        body = must_parse(req.body);
    } catch (const std::exception& e) {
        send_openai_error(res, 400, std::string("We could not parse the JSON body: ") + e.what());
        return;
    }

    std::shared_ptr<LoadedModel> loaded = active_model();
    if (loaded == nullptr) {
        send_openai_error(res, 503, "No model is loaded in Vic Studio. Open Models and press Run on a .vic file.",
                          "server_error", "model_not_loaded");
        return;
    }
    const std::string requested = body.find("model") != nullptr ? body.find("model")->str_or("") : "";
    if (!requested.empty() && requested != loaded->name && requested != "vic") {
        send_openai_error(res, 404, "The model '" + requested + "' does not exist", "invalid_request_error",
                          "model_not_found");
        return;
    }

    std::vector<ChatMessage> messages;
    if (completions) {
        const json::Value* prompt = body.find("prompt");
        std::string text;
        if (prompt != nullptr && prompt->is_string()) {
            text = prompt->str();
        } else if (prompt != nullptr && prompt->is_array() && !prompt->array.empty()) {
            text = prompt->array[0].str_or("");
        }
        if (text.empty()) {
            send_openai_error(res, 400, "prompt must be a non-empty string");
            return;
        }
        messages.push_back({"user", text});
    } else {
        const json::Value* arr = body.find("messages");
        if (arr == nullptr || !arr->is_array() || arr->array.empty()) {
            send_openai_error(res, 400, "messages must be a non-empty array");
            return;
        }
        for (const json::Value& m : arr->array) {
            ChatMessage msg;
            msg.role = m.find("role") != nullptr ? m.find("role")->str_or("user") : "user";
            if (const json::Value* content = m.find("content"); content != nullptr) {
                if (content->is_string()) {
                    msg.content = content->str();
                } else if (content->is_array()) {
                    // OpenAI multipart content: keep the text parts.
                    for (const json::Value& part : content->array) {
                        const json::Value* t = part.find("text");
                        if (t != nullptr && t->is_string()) msg.content += t->str();
                    }
                }
            }
            if (!msg.content.empty()) messages.push_back(std::move(msg));
        }
        if (messages.empty()) {
            send_openai_error(res, 400, "messages must contain at least one non-empty content");
            return;
        }
    }

    SampleOptions sample;
    if (const json::Value* v = body.find("max_completion_tokens"); v != nullptr) {
        sample.max_new_tokens = static_cast<int>(v->int_or(sample.max_new_tokens));
    } else if (const json::Value* v = body.find("max_tokens"); v != nullptr) {
        sample.max_new_tokens = static_cast<int>(v->int_or(sample.max_new_tokens));
    }
    if (const json::Value* v = body.find("temperature"); v != nullptr) {
        sample.temperature = static_cast<float>(v->num_or(sample.temperature));
    }
    if (const json::Value* v = body.find("top_p"); v != nullptr) {
        sample.top_p = static_cast<float>(v->num_or(sample.top_p));
    }
    sample.repetition_penalty = 1.1f;
    sample.max_new_tokens = std::max(1, std::min(sample.max_new_tokens, 2048));
    const std::string stop = first_stop(body);
    const bool stream = body.find("stream") != nullptr && body.find("stream")->bool_or(false);

    const int ctx = options_.ctx > 0 ? options_.ctx : loaded->config.max_ctx;
    bool chatml = false;
    std::vector<std::int32_t> ids;
    try {
        const std::string prompt = format_chat_prompt(loaded->tokenizer, messages, &chatml);
        ids = loaded->tokenizer.encode(prompt);
    } catch (const std::exception& e) {
        send_openai_error(res, 400, e.what());
        return;
    }
    if (ids.empty()) {
        send_openai_error(res, 400, "the prompt tokenised to nothing");
        return;
    }
    const int room = ctx - static_cast<int>(ids.size());
    if (room <= 0) {
        send_openai_error(res, 400,
                          "the conversation is longer than the " + std::to_string(ctx) + "-token context window",
                          "invalid_request_error", "context_length_exceeded");
        return;
    }
    sample.max_new_tokens = std::min(sample.max_new_tokens, room);

    KvOptions kv;
    if (options_.kv_quant == "f16") kv.bits = 16;
    else if (options_.kv_quant == "q8") kv.bits = 8;
    else if (options_.kv_quant == "q4") kv.bits = 4;
    kv.group = options_.kv_group;
    if (kv.bits != 32 && loaded->config.head_dim > 0 && loaded->config.head_dim % kv.group != 0) {
        int group = std::min(kv.group, loaded->config.head_dim);
        while (group > 1 && loaded->config.head_dim % group != 0) --group;
        if (loaded->config.head_dim % group == 0) kv.group = group;
        else kv.bits = 32;
    }

    const std::string id = completion_id();
    const double created = double(std::time(nullptr));
    const std::string model_name = loaded->name;

    if (stream) {
        if (!res.open_stream(200, "text/event-stream")) return;
        // write_event() adds the SSE "data: " prefix and the blank line.
        const auto send = [&](json::Value frame) { return res.write_event(json::dump(frame)); };
        const auto frame = [&](const std::string& text, bool role_only, const std::string& finish) {
            json::Value chunk = json::Value::object_of();
            chunk.set("id", json::Value::string_of(id));
            chunk.set("object", json::Value::string_of(completions ? "text_completion" : "chat.completion.chunk"));
            chunk.set("created", json::Value::number_of(created));
            chunk.set("model", json::Value::string_of(model_name));
            json::Value choice = json::Value::object_of();
            choice.set("index", json::Value::number_of(0));
            if (completions) {
                choice.set("text", json::Value::string_of(text));
            } else {
                json::Value delta = json::Value::object_of();
                if (role_only) {
                    delta.set("role", json::Value::string_of("assistant"));
                    delta.set("content", json::Value::string_of(""));
                } else if (!text.empty()) {
                    delta.set("content", json::Value::string_of(text));
                }
                choice.set("delta", std::move(delta));
            }
            choice.set("finish_reason", finish.empty() ? json::Value() : json::Value::string_of(finish));
            json::Value choices = json::Value::array_of();
            choices.array.push_back(std::move(choice));
            chunk.set("choices", std::move(choices));
            return chunk;
        };
        send(frame("", true, ""));
        if (!res.ok()) return;

        stop_requested_ = false;
        std::string pending;
        std::string reply;
        GenerationStats stats;
        bool stopped_by_sequence = false;
        try {
            std::lock_guard<std::mutex> generation(gen_mu_);
            LlamaRuntime runtime(loaded->model.get(), ctx, kv);
            auto on_token = [&](std::int32_t token, const std::string&) {
                if (stop_requested_) return false;
                if (loaded->tokenizer.is_special(token)) return true;
                pending += loaded->tokenizer.decode_token(token);
                const std::size_t cut = utf8_prefix(pending);
                if (cut == 0) return true;
                const std::string text = utf8_sanitize(pending.substr(0, cut));
                pending.erase(0, cut);
                reply += text;
                if (!stop.empty() && reply.find(stop) != std::string::npos) {
                    stopped_by_sequence = true;
                    return false;
                }
                return send(frame(text, false, "")) && res.ok();
            };
            runtime.generate(ids, sample, on_token, &stats);
        } catch (const std::exception& e) {
            send_openai_error(res, 500, e.what(), "server_error");
            return;
        }
        if (!pending.empty() && !stopped_by_sequence) send(frame(utf8_sanitize(pending), false, ""));
        send(frame("", false, "stop"));
        res.write_event("[DONE]");
        res.close();
        return;
    }

    std::string reply;
    std::string pending;
    GenerationStats stats;
    try {
        std::lock_guard<std::mutex> generation(gen_mu_);
        LlamaRuntime runtime(loaded->model.get(), ctx, kv);
        auto on_token = [&](std::int32_t token, const std::string&) {
            if (loaded->tokenizer.is_special(token)) return true;
            pending += loaded->tokenizer.decode_token(token);
            const std::size_t cut = utf8_prefix(pending);
            if (cut == 0) return true;
            reply += utf8_sanitize(pending.substr(0, cut));
            pending.erase(0, cut);
            return stop.empty() || reply.find(stop) == std::string::npos;
        };
        runtime.generate(ids, sample, on_token, &stats);
    } catch (const std::exception& e) {
        send_openai_error(res, 500, e.what(), "server_error");
        return;
    }
    reply += utf8_sanitize(pending);
    if (!stop.empty()) {
        const std::size_t at = reply.find(stop);
        if (at != std::string::npos) reply.erase(at);
    }

    json::Value choice = json::Value::object_of();
    choice.set("index", json::Value::number_of(0));
    if (completions) {
        choice.set("text", json::Value::string_of(reply));
        choice.set("logprobs", json::Value());
    } else {
        json::Value message = json::Value::object_of();
        message.set("role", json::Value::string_of("assistant"));
        message.set("content", json::Value::string_of(reply));
        choice.set("message", std::move(message));
    }
    choice.set("finish_reason", json::Value::string_of("stop"));
    json::Value choices = json::Value::array_of();
    choices.array.push_back(std::move(choice));

    json::Value usage = json::Value::object_of();
    usage.set("prompt_tokens", json::Value::number_of(double(stats.prompt_tokens)));
    usage.set("completion_tokens", json::Value::number_of(double(stats.generated_tokens)));
    usage.set("total_tokens", json::Value::number_of(double(stats.prompt_tokens + stats.generated_tokens)));

    json::Value out = json::Value::object_of();
    out.set("id", json::Value::string_of(id));
    out.set("object", json::Value::string_of(completions ? "text_completion" : "chat.completion"));
    out.set("created", json::Value::number_of(created));
    out.set("model", json::Value::string_of(model_name));
    out.set("choices", std::move(choices));
    out.set("usage", std::move(usage));
    send_json(res, 200, out);
}

void Studio::api_keys(const http::Request& req, http::Response& res) {
    const std::string& path = req.path;
    if (path == "/api/keys") {
        if (req.method == "GET") {
            json::Value server = json::Value::object_of();
            server.set("base_url", json::Value::string_of(url_ + "/v1"));
            json::Value out = json::Value::object_of();
            out.set("keys", keys_.to_json());
            out.set("path", json::Value::string_of(keys_.path()));
            out.set("server", std::move(server));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "POST") {
            std::string name;
            try {
                if (!req.body.empty()) {
                    const json::Value body = must_parse(req.body);
                    name = body.find("name") != nullptr ? body.find("name")->str_or("") : "";
                }
            } catch (const std::exception& e) {
                send_error(res, 400, std::string("bad JSON: ") + e.what());
                return;
            }
            const ApiKeyStore::Created created = keys_.create(name);
            json::Value out = json::Value::object_of();
            out.set("ok", json::Value::boolean_of(true));
            out.set("key", json::Value::string_of(created.secret));  // shown once, never stored
            out.set("id", json::Value::string_of(created.key.id));
            out.set("name", json::Value::string_of(created.key.name));
            out.set("prefix", json::Value::string_of(created.key.prefix));
            out.set("created", json::Value::number_of(double(created.key.created)));
            out.set("keys", keys_.to_json());
            send_json(res, 200, out);
            return;
        }
        send_error(res, 405, "use GET or POST");
        return;
    }

    const std::string id = path.substr(std::string("/api/keys/").size());
    if (req.method == "PATCH" || req.method == "POST") {
        std::string name;
        int enabled = -1;
        try {
            const json::Value body = must_parse(req.body);
            if (const json::Value* n = body.find("name"); n != nullptr && n->is_string()) name = n->str();
            if (const json::Value* e = body.find("enabled"); e != nullptr) enabled = e->bool_or(true) ? 1 : 0;
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        if (!keys_.update(id, name, enabled)) {
            send_error(res, 404, "unknown key");
            return;
        }
        json::Value out = json::Value::object_of();
        out.set("ok", json::Value::boolean_of(true));
        out.set("keys", keys_.to_json());
        send_json(res, 200, out);
        return;
    }
    if (req.method == "DELETE") {
        if (!keys_.revoke(id)) {
            send_error(res, 404, "unknown key");
            return;
        }
        json::Value out = json::Value::object_of();
        out.set("ok", json::Value::boolean_of(true));
        out.set("keys", keys_.to_json());
        send_json(res, 200, out);
        return;
    }
    send_error(res, 405, "use PATCH or DELETE");
}

bool Studio::generate(const std::vector<ChatMessage>& messages, const SampleOptions& sample,
                      const std::function<bool(const std::string&)>& on_text, GenerationStats* stats,
                      std::string* error) {
    const std::shared_ptr<LoadedModel> loaded = active_model();
    if (loaded == nullptr) {
        if (error != nullptr) *error = "no model loaded - open Models and press Run on a .vic file";
        return false;
    }
    const int ctx = options_.ctx > 0 ? options_.ctx : loaded->config.max_ctx;
    bool chatml = false;
    std::string prompt;
    std::vector<std::int32_t> ids;
    try {
        prompt = format_chat_prompt(loaded->tokenizer, messages, &chatml);
        ids = loaded->tokenizer.encode(prompt);
    } catch (const std::exception& e) {
        if (error != nullptr) *error = e.what();
        return false;
    }
    if (ids.empty()) {
        if (error != nullptr) *error = "prompt tokenised to nothing";
        return false;
    }
    if (ctx - static_cast<int>(ids.size()) <= 0) {
        if (error != nullptr) {
            *error = "conversation is longer than the " + std::to_string(ctx) + "-token context window";
        }
        return false;
    }
    SampleOptions sample_used = sample;
    sample_used.max_new_tokens = std::max(1, std::min(sample_used.max_new_tokens, ctx - static_cast<int>(ids.size())));

    KvOptions kv;
    if (options_.kv_quant == "f16") kv.bits = 16;
    else if (options_.kv_quant == "q8") kv.bits = 8;
    else if (options_.kv_quant == "q4") kv.bits = 4;
    kv.group = options_.kv_group;
    if (kv.bits != 32 && loaded->config.head_dim > 0 && loaded->config.head_dim % kv.group != 0) {
        int group = std::min(kv.group, loaded->config.head_dim);
        while (group > 1 && loaded->config.head_dim % group != 0) --group;
        if (loaded->config.head_dim % group == 0) kv.group = group;
        else kv.bits = 32;
    }

    GenerationStats local;
    std::string pending;
    const auto on_token = [&](std::int32_t token, const std::string&) {
        if (stop_requested_) return false;
        if (loaded->tokenizer.is_special(token)) return true;
        pending += loaded->tokenizer.decode_token(token);
        const std::size_t cut = utf8_prefix(pending);
        if (cut == 0) return true;
        const std::string text = utf8_sanitize(pending.substr(0, cut));
        pending.erase(0, cut);
        return on_text == nullptr || on_text(text);
    };
    try {
        std::lock_guard<std::mutex> generation(gen_mu_);
        LlamaRuntime runtime(loaded->model.get(), ctx, kv);
        runtime.generate(ids, sample_used, on_token, &local);
    } catch (const std::exception& e) {
        if (error != nullptr) *error = e.what();
        return false;
    }
    if (!pending.empty() && on_text != nullptr) on_text(utf8_sanitize(pending));
    local.prompt_tokens = static_cast<int>(ids.size());
    if (stats != nullptr) *stats = local;
    return true;
}

std::mutex& Studio::container_mutex(const std::string& key) {
    std::lock_guard<std::mutex> lock(container_mu_guard_);
    std::shared_ptr<std::mutex>& slot = container_mu_[key];
    if (slot == nullptr) slot = std::make_shared<std::mutex>();
    return *slot;
}

Studio::ToolRun Studio::run_in_container(const Agent& agent, const std::string& command, const std::string& room) {
    ToolRun out;
    const std::string action = room.empty() ? "run" : "run(" + room + ")";
    if (!agent.perms.container) {
        out.error = agent.name + " has no container permission";
        audit_.write(agent.id, action, command, false, "no container permission");
        return out;
    }
    if (command.empty() || command.size() > 2000) {
        out.error = "command must be 1-2000 bytes";
        audit_.write(agent.id, action, command, false, "bad command length");
        return out;
    }
    if (!limiter_.allow(agent.id)) {
        out.error = "rate limit: more than " + std::to_string(40) + " commands in a minute";
        audit_.write(agent.id, action, command, false, "rate limited");
        return out;
    }
    if (plat::effective_uid() != 0) {
        out.error = "containers need root: start `sudo vic ui`";
        audit_.write(agent.id, action, command, false, "not root");
        return out;
    }
    const box::Store store;
    std::string rootfs;
    box::ImageInfo meta;
    std::string error;
    std::string image = agent.image;
    if (image.empty()) {
        const std::vector<box::ImageInfo> images = store.images();
        if (images.empty()) {
            out.error = "no container image: build one with `vic box build -t vic-agent .`";
            audit_.write(agent.id, action, command, false, "no image");
            return out;
        }
        image = images.front().name;
    }
    if (!store.resolve(image, &rootfs, &meta, &error)) {
        out.error = error;
        audit_.write(agent.id, action, command, false, error);
        return out;
    }
    std::error_code ec;
    const std::string workspace = agents_.workspace(agent.id);
    std::filesystem::create_directories(workspace, ec);

    box::Spec spec;
    spec.image = rootfs;
    spec.cmd = {"/bin/sh", "-c", command};
    spec.workdir = "/work";
    spec.hostname = "vic-agent";
    spec.network = agent.perms.network;
    spec.seccomp = true;
    spec.limits.memory_bytes = 256ll << 20;
    spec.limits.cpus = 1.0;
    spec.limits.pids = 128;
    spec.limits.file_bytes = 16ll << 20;
    spec.mounts.emplace_back(workspace, "/work");
    spec.env.push_back("VIC_AGENT=" + agent.id);
    spec.env.push_back("VIC_AGENT_NAME=" + agent.name);
    spec.env.push_back("HOME=/work");

    std::string captured;
    box::Result result;
    {
        std::lock_guard<std::mutex> lock(container_mutex(room.empty() ? agent.id : room));
        result = box::run(
            spec,
            [&](const char* data, std::size_t n) {
                if (captured.size() >= 8192) return;
                captured.append(data, std::min<std::size_t>(n, 8192 - captured.size()));
            },
            20000);
    }
    if (!result.ok()) {
        out.error = result.error;
        audit_.write(agent.id, action, command, false, result.error);
        return out;
    }
    out.ok = result.exit_code == 0;
    out.exit_code = result.exit_code;
    out.output = utf8_sanitize(captured);
    audit_.write(agent.id, action, command, out.ok,
                 "exit " + std::to_string(result.exit_code) + ", " + std::to_string(captured.size()) + " bytes");
    return out;
}

void Studio::api_chat(const http::Request& req, http::Response& res) {
    bool open = false;
    try {
        open = res.open_stream(200, "text/event-stream");
    } catch (const std::exception&) {
        open = false;
    }
    if (!open) return;

    std::shared_ptr<LoadedModel> loaded = active_model();
    const auto fail = [&](const std::string& message) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("error"));
        ev.set("error", json::Value::string_of(message));
        res.write_event(json::dump(ev));
    };
    if (loaded == nullptr) {
        fail("no model loaded - open Models and press Run on a .vic file");
        res.close();
        return;
    }

    json::Value body;
    try {
        body = must_parse(req.body);
    } catch (const std::exception& e) {
        fail(std::string("bad JSON: ") + e.what());
        res.close();
        return;
    }

    std::vector<ChatMessage> messages;
    if (const json::Value* arr = body.find("messages"); arr != nullptr && arr->is_array()) {
        for (const json::Value& m : arr->array) {
            ChatMessage msg;
            msg.role = m.find("role") != nullptr ? m.find("role")->str_or("user") : "user";
            msg.content = m.find("content") != nullptr ? m.find("content")->str_or("") : "";
            if (!msg.content.empty()) messages.push_back(std::move(msg));
        }
    }
    if (messages.empty()) {
        fail("empty prompt");
        res.close();
        return;
    }

    SampleOptions sample;
    sample.max_new_tokens = body.find("max_tokens") != nullptr
                                ? static_cast<int>(body.find("max_tokens")->int_or(sample.max_new_tokens))
                                : sample.max_new_tokens;
    sample.temperature = body.find("temperature") != nullptr
                             ? static_cast<float>(body.find("temperature")->num_or(sample.temperature))
                             : sample.temperature;
    sample.top_p = body.find("top_p") != nullptr ? static_cast<float>(body.find("top_p")->num_or(sample.top_p))
                                                 : sample.top_p;
    sample.top_k = body.find("top_k") != nullptr ? static_cast<int>(body.find("top_k")->int_or(sample.top_k))
                                                 : sample.top_k;
    sample.repetition_penalty = 1.1f;
    sample.max_new_tokens = std::max(1, std::min(sample.max_new_tokens, 2048));

    const int ctx = options_.ctx > 0 ? options_.ctx : loaded->config.max_ctx;
    bool chatml = false;
    const std::string prompt = format_chat_prompt(loaded->tokenizer, messages, &chatml);
    std::vector<std::int32_t> ids;
    try {
        ids = loaded->tokenizer.encode(prompt);
    } catch (const std::exception& e) {
        fail(e.what());
        res.close();
        return;
    }
    if (ids.empty()) {
        fail("prompt tokenised to nothing");
        res.close();
        return;
    }
    const int room = ctx - static_cast<int>(ids.size());
    if (room <= 0) {
        fail("conversation is longer than the " + std::to_string(ctx) +
             "-token context window; start a new chat or shorten it");
        res.close();
        return;
    }
    sample.max_new_tokens = std::min(sample.max_new_tokens, room);

    KvOptions kv;
    if (options_.kv_quant == "f16") kv.bits = 16;
    else if (options_.kv_quant == "q8") kv.bits = 8;
    else if (options_.kv_quant == "q4") kv.bits = 4;
    kv.group = options_.kv_group;
    if (kv.bits != 32 && loaded->config.head_dim > 0 && loaded->config.head_dim % kv.group != 0) {
        // The KV group has to divide the head dimension; shrink it, then give up
        // on quantising rather than refusing to chat.
        int group = std::min(kv.group, loaded->config.head_dim);
        while (group > 1 && loaded->config.head_dim % group != 0) --group;
        if (loaded->config.head_dim % group == 0) kv.group = group;
        else kv.bits = 32;
    }

    json::Value start = json::Value::object_of();
    start.set("type", json::Value::string_of("start"));
    start.set("model", json::Value::string_of(loaded->name));
    start.set("prompt_tokens", json::Value::number_of(double(ids.size())));
    start.set("chatml", json::Value::boolean_of(chatml));
    res.write_event(json::dump(start));

    stop_requested_ = false;
    std::string reply;
    std::string pending;
    GenerationStats stats;
    try {
        std::lock_guard<std::mutex> generation(gen_mu_);
        LlamaRuntime runtime(loaded->model.get(), ctx, kv);
        auto on_token = [&](std::int32_t id, const std::string&) {
            if (stop_requested_) return false;
            const std::string piece = loaded->tokenizer.decode_token(id);
            if (loaded->tokenizer.is_special(id)) return true;
            pending += piece;
            const std::size_t cut = utf8_prefix(pending);
            if (cut == 0) return true;
            const std::string text = utf8_sanitize(pending.substr(0, cut));
            pending.erase(0, cut);
            reply += text;
            json::Value ev = json::Value::object_of();
            ev.set("type", json::Value::string_of("token"));
            ev.set("text", json::Value::string_of(text));
            return res.write_event(json::dump(ev));
        };
        runtime.generate(ids, sample, on_token, &stats);
    } catch (const std::exception& e) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("error"));
        ev.set("error", json::Value::string_of(e.what()));
        res.write_event(json::dump(ev));
    }
    if (!pending.empty()) {
        const std::string tail = utf8_sanitize(pending);
        reply += tail;
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("token"));
        ev.set("text", json::Value::string_of(tail));
        res.write_event(json::dump(ev));
    }

    // Persist the turn so the sidebar entry survives a reload.
    std::string chat_id = body.find("chat_id") != nullptr ? body.find("chat_id")->str_or("") : "";
    ChatRecord record;
    const bool have_chat = ChatStore::valid_id(chat_id) && chats_.load(chat_id, &record);
    if (!have_chat) {
        record.id = "";
        record.title = chat_title_from(messages);
    }
    record.messages = messages;
    if (!reply.empty()) {
        ChatMessage assistant;
        assistant.role = "assistant";
        assistant.content = reply;
        record.messages.push_back(assistant);
    }
    record.updated = now_iso();
    if (record.id.empty()) {
        chat_id = chats_.create(record.title);
        record.id = chat_id;
        chats_.save(record);
    } else {
        chats_.save(record);
    }

    json::Value done = json::Value::object_of();
    done.set("type", json::Value::string_of("done"));
    done.set("text", json::Value::string_of(reply));
    done.set("chat_id", json::Value::string_of(chat_id));
    done.set("stopped", json::Value::boolean_of(stop_requested_));
    json::Value st = json::Value::object_of();
    st.set("prompt_tokens", json::Value::number_of(double(stats.prompt_tokens)));
    st.set("generated_tokens", json::Value::number_of(double(stats.generated_tokens)));
    st.set("prefill_seconds", json::Value::number_of(stats.prefill_seconds));
    st.set("decode_seconds", json::Value::number_of(stats.decode_seconds));
    st.set("tokens_per_second", json::Value::number_of(stats.tokens_per_second));
    done.set("stats", std::move(st));
    res.write_event(json::dump(done));
    res.close();
}

void Studio::static_asset(const http::Request& req, http::Response& res) {
    struct Asset {
        const char* path;
        const char* type;
        const char* (*body)();
    };
    static const Asset assets[] = {
        {"/", "text/html; charset=utf-8", &ui_index_html},
        {"/index.html", "text/html; charset=utf-8", &ui_index_html},
        {"/app.css", "text/css; charset=utf-8", &ui_app_css},
        {"/app.js", "application/javascript; charset=utf-8", &ui_app_js},
        {"/crew.js", "application/javascript; charset=utf-8", &ui_crew_js},
        {"/gallery.js", "application/javascript; charset=utf-8", &ui_gallery_js},
        {"/mcp.js", "application/javascript; charset=utf-8", &ui_mcp_js},
        {"/logo.svg", "image/svg+xml", &ui_logo_svg},
    };
    for (const Asset& asset : assets) {
        if (req.path != asset.path) continue;
        if (req.method != "GET" && req.method != "HEAD") {
            send_error(res, 405, "GET only");
            return;
        }
        const std::string body = asset.body();
        if (res.open(200, asset.type, static_cast<long long>(body.size()))) res.write(body);
        return;
    }
    send_error(res, 404, "no such asset");
}

void Studio::handle(const http::Request& req, http::Response& res) {
    const std::string& path = req.path;
    if (path.rfind("/v1/", 0) == 0) {
        api_openai(req, res);
        return;
    }
    if (path == "/api/keys" || path.rfind("/api/keys/", 0) == 0) {
        api_keys(req, res);
        return;
    }
    if (path.rfind("/api/", 0) != 0) {
        static_asset(req, res);
        return;
    }
    if (path.rfind("/api/box", 0) == 0) {
        api_box(req, res);
        return;
    }
    if (path.rfind("/api/agents", 0) == 0) {
        api_agents(req, res);
        return;
    }
    if (path.rfind("/api/mika", 0) == 0) {
        api_mika(req, res);
        return;
    }
    if (path.rfind("/api/gallery", 0) == 0) {
        api_gallery(req, res);
        return;
    }
    if (path.rfind("/api/tools", 0) == 0) {
        api_tools(req, res);
        return;
    }
    if (path.rfind("/api/mcp", 0) == 0) {
        api_mcp(req, res);
        return;
    }
    if (path == "/api/state") {
        api_state(res);
        return;
    }
    if (path == "/api/jobs") {
        api_jobs(res);
        return;
    }
    if (path == "/api/models" || path.rfind("/api/models/", 0) == 0) {
        api_models(req, res);
        return;
    }
    if (path == "/api/chat") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        api_chat(req, res);
        return;
    }
    if (path == "/api/chat/stop") {
        stop_requested_ = true;
        json::Value out = json::Value::object_of();
        out.set("ok", json::Value::boolean_of(true));
        send_json(res, 200, out);
        return;
    }
    if (path == "/api/chats" || path.rfind("/api/chats/", 0) == 0) {
        api_chats(req, res);
        return;
    }
    send_error(res, 404, "unknown endpoint");
}

int run_studio(const StudioOptions& options) {
    Studio studio(options);
    std::string error;
    if (!studio.start(&error)) {
        std::cerr << "vic: cannot start the UI server: " << error << "\n";
        return 1;
    }
    std::cout << "Vic Studio listening on " << studio.url() << "\n";
    std::cout << "  home        : " << studio.state_json().find("home")->str_or("") << "\n";
    std::cout << "  models dir  : " << studio.options().models_dir << "\n";
    std::cout << "  engine      : " << ax::kernels().name << ", "
              << (ax::precision() == ax::Precision::Int8 ? "int8 W8A8" : "fp32") << ", " << ax::threads()
              << " threads\n";
    std::cout << "  stop with Ctrl-C\n" << std::flush;

    if (options.open_browser && !plat::open_url(studio.url())) {
        std::cerr << "could not launch a browser; open " << studio.url() << " yourself\n";
    }
    studio.serve();
    return 0;
}

}  // namespace vic
