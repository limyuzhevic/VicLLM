// Vic Studio: the local app behind the UI.
//
// A dependency-free HTTP service that the web UI talks to. It owns the model
// registry, conversion and load jobs, the on-disk chat store and the streaming
// chat endpoint, all built on the same .vic runtime and Vic-AX engine the CLI
// uses. Binding to 127.0.0.1 by default: this is a local app, not a server.
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "agents.hpp"
#include "apikeys.hpp"
#include "gallery.hpp"
#include "http.hpp"
#include "json.hpp"
#include "mcp.hpp"
#include "model.hpp"

namespace vic {

struct StudioOptions {
    std::string host = "127.0.0.1";
    int port = 12000;
    std::string home;  // registry + chats; default $VIC_STUDIO_HOME or ~/.vic/studio
    std::string models_dir;  // where conversions are written; default ./models
    std::string kv_quant = "q8";
    int kv_group = 32;
    std::string quant = "q8";  // weight quantisation used by the converter
    int ctx = 0;  // 0 = model maximum
    bool autoload = true;  // reload the model that was running last time
    bool open_browser = false;
    bool quiet = false;
    // This binary's absolute path, so the MCP page can hand a client a command
    // that works. Empty when the platform cannot report it.
    std::string self;
};

// One stored conversation.
struct ChatMessage {
    std::string role;  // "system" | "user" | "assistant"
    std::string content;
};

struct ChatRecord {
    std::string id;
    std::string title;
    std::string updated;  // ISO-ish timestamp
    std::vector<ChatMessage> messages;
};

// A model the user added: either a ready .vic file or a Hugging Face directory
// that still needs converting.
struct ModelEntry {
    std::string id;
    std::string name;
    std::string path;
    std::string kind;      // "vic" | "hf" | "missing"
    std::string dtype;     // "q8", "q4", "f16", ...
    std::string detail;    // "30 layers, 49152 vocab" or the reason it is unusable
    std::uint64_t bytes = 0;
    std::uint64_t params = 0;
    std::string added;
};

struct JobState {
    std::string id;
    std::string kind;     // "convert" | "load"
    std::string model;    // model id
    std::string label;
    std::string state;    // "running" | "done" | "failed"
    int percent = 0;
    std::string message;
};

// Chat files under <home>/chats/<id>.json. Ids are generated, never trusted
// from the client without sanitising.
class ChatStore {
 public:
    explicit ChatStore(std::string dir);

    const std::string& dir() const { return dir_; }
    std::vector<ChatRecord> list() const;  // metadata only, newest first
    bool load(const std::string& id, ChatRecord* out) const;
    bool save(const ChatRecord& chat) const;
    bool remove(const std::string& id) const;
    std::string create(const std::string& title) const;

    static bool valid_id(const std::string& id);

 private:
    std::string dir_;
};

// Model registry persisted as <home>/models.json.
class ModelRegistry {
 public:
    explicit ModelRegistry(std::string file);

    // Re-reads every entry so a moved or deleted file shows up before use.
    void refresh();
    bool add(const std::string& path, std::string* error);
    bool remove(const std::string& id);
    bool update_path(const std::string& id, const std::string& path, std::string* error);
    const std::vector<ModelEntry>& entries() const { return entries_; }
    const ModelEntry* find(const std::string& id) const;

    // Inspects a path and fills an entry; false (with reason) if unusable.
    static bool describe(const std::string& path, ModelEntry* out, std::string* error);

 private:
    void load_file();
    void save_file() const;

    std::string file_;
    std::vector<ModelEntry> entries_;
};

// Builds the token sequence for a chat. ChatML when the tokenizer knows the
// control tokens, otherwise a plain transcript, which every model understands
// after instruct tuning (and is what the CLI does).
std::string format_chat_prompt(const class Tokenizer& tokenizer, const std::vector<ChatMessage>& messages,
                               bool* chatml);

// Serves the UI and the API. Owns the server thread lifecycle.
class Studio {
 public:
    explicit Studio(StudioOptions options);
    ~Studio();

    bool start(std::string* error);
    int port() const { return port_; }
    void serve();  // blocking
    void stop();
    const std::string& url() const { return url_; }
    const StudioOptions& options() const { return options_; }

    // Test seam: route one request in-process (no sockets involved).
    void handle(const http::Request& req, http::Response& res);

    // Status used by the UI header and by tests.
    json::Value state_json();

 private:
    struct LoadedModel;
    void api_state(http::Response& res);
    void api_models(const http::Request& req, http::Response& res);
    void api_chat(const http::Request& req, http::Response& res);
    void api_chats(const http::Request& req, http::Response& res);
    void api_jobs(http::Response& res);
    // OpenAI-compatible surface: /v1/models, /v1/chat/completions, /v1/completions
    // plus the key management the UI drives.
    void api_openai(const http::Request& req, http::Response& res);
    void api_keys(const http::Request& req, http::Response& res);
    const ApiKey* authorize(const http::Request& req);
    // The crew: agents with a persona, a private workspace and a container.
    // See docs/AGENTS.md for the capability model.
    void api_agents(const http::Request& req, http::Response& res);
    void api_mika(const http::Request& req, http::Response& res);
    // Curated gallery: list, import (download + register + convert).
    void api_gallery(const http::Request& req, http::Response& res);
    std::string start_import(const GalleryModel& model);
    void agent_chat(const http::Request& req, http::Response& res, const Agent& agent);
    void mika_chat(const http::Request& req, http::Response& res);
    struct ToolRun {
        bool ok = false;
        int exit_code = -1;
        std::string output;
        std::string error;
    };
    // Enforces the agent's permissions, the approval gate and the rate limit,
    // runs the command in its container and records the decision.
    ToolRun run_in_container(const Agent& agent, const std::string& command, const std::string& room);
    // One completion over a chat transcript; false (with `error`) when the
    // prompt cannot be built or generation throws.
    bool generate(const std::vector<ChatMessage>& messages, const SampleOptions& sample,
                  const std::function<bool(const std::string&)>& on_text, GenerationStats* stats,
                  std::string* error);
    std::mutex& container_mutex(const std::string& key);

    // Sandbox + tools: the surface agents call (see docs/BOX.md).
    void api_box(const http::Request& req, http::Response& res);
    void api_tools(const http::Request& req, http::Response& res);
    // MCP servers: the registry, and probing one by running its handshake.
    // See docs/MCP.md.
    void api_mcp(const http::Request& req, http::Response& res);
    void api_box_run(const http::Request& req, http::Response& res);
    void static_asset(const http::Request& req, http::Response& res);

    void start_job(const std::string& kind, const std::string& model_id, const std::string& label);
    std::shared_ptr<LoadedModel> active_model() const;
    std::string chat_title_from(const std::vector<ChatMessage>& messages) const;
    // Runs one completion for the OpenAI surface; streams when asked to.
    void openai_complete(const http::Request& req, http::Response& res, bool completions);
    static std::string home_dir_for(const std::string& configured);
    std::string home() const { return home_dir_for(options_.home); }
    void remember_active(const std::string& model_id) const;

    StudioOptions options_;
    int port_ = 0;
    std::string url_;
    ChatStore chats_;
    ModelRegistry models_;
    ApiKeyStore keys_;
    AgentStore agents_;
    TranscriptStore transcripts_;
    AuditLog audit_;
    RateLimiter limiter_;
    McpServerStore mcp_;

    mutable std::mutex mu_;
    std::vector<JobState> jobs_;
    std::shared_ptr<LoadedModel> model_;
    std::string model_id_;
    std::string last_error_;

    // Generation is serialised: one model, one GPU-less CPU pipeline.
    mutable std::mutex gen_mu_;
    // One lock per container: agents run in parallel, but two commands in the
    // same container would fight over the same workspace.
    std::mutex container_mu_guard_;
    std::map<std::string, std::shared_ptr<std::mutex>> container_mu_;
    // One container at a time: a sandbox per request would fight over limits.
    mutable std::mutex box_mu_;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> running_{false};
    std::unique_ptr<http::Server> server_;
    int job_counter_ = 0;
};

// Entry point for `vic ui`.
int run_studio(const StudioOptions& options);

}  // namespace vic
