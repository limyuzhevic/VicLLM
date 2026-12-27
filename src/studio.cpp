#include "studio.hpp"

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

#include "ax/ax.hpp"
#include "convert.hpp"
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
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(path, ec);
        fs::rename(tmp, path, ec);
        if (ec) throw VicError("cannot replace '" + path + "'");
    }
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
    const fs::path p(path);
    if (path.empty() || !fs::exists(p, ec)) {
        if (error != nullptr) *error = "path does not exist: " + path;
        return false;
    }
    ModelEntry e;
    e.path = fs::absolute(p, ec).lexically_normal().string();
    e.added = now_iso();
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
        for (const auto& f : fs::directory_iterator(p, ec)) {
            if (f.path().extension() != ".safetensors") continue;
            bytes += static_cast<std::uint64_t>(fs::file_size(f.path(), ec));
            ++shards;
        }
        if (shards == 0) {
            if (error != nullptr) *error = "no *.safetensors weights in " + path;
            return false;
        }
        e.kind = "hf";
        e.name = p.filename().string();
        e.dtype = "safetensors";
        e.bytes = bytes;
        std::ostringstream detail;
        detail << shards << " shard" << (shards == 1 ? "" : "s") << ", " << human_bytes(bytes)
               << " - convert to .vic to run it";
        e.detail = detail.str();
        e.id = "m" + fnv_hex(e.path);
        if (out != nullptr) *out = std::move(e);
        return true;
    }
    if (error != nullptr) *error = "not a file or directory: " + path;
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
      models_(home_dir_for(options_.home) + "/models.json") {
    if (options_.models_dir.empty()) options_.models_dir = "models";
    models_.refresh();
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
    if (server_) {
        server_->stop();
        server_.reset();
    }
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
                const ConvertStats stats = convert_hf_model(path, out, co);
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
            const std::string text = pending.substr(0, cut);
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
        reply += pending;
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("token"));
        ev.set("text", json::Value::string_of(pending));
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
    if (path.rfind("/api/", 0) != 0) {
        static_asset(req, res);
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

    if (options.open_browser) {
#ifdef _WIN32
        const std::string cmd = "start \"\" \"" + studio.url() + "\"";
#elif defined(__APPLE__)
        const std::string cmd = "open " + studio.url() + " >/dev/null 2>&1 &";
#else
        const std::string cmd = "xdg-open " + studio.url() + " >/dev/null 2>&1 &";
#endif
        std::system(cmd.c_str());
    }
    studio.serve();
    return 0;
}

}  // namespace vic
