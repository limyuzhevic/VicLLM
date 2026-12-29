// The Model Context Protocol server that ships inside `vic`.
//
// JSON-RPC 2.0 over stdio, one message per line, which is what every MCP client
// speaks when it launches a process (Claude Desktop, Claude Code, editor
// plugins). Nothing listens on a port: the client starts `vic mcp` on this
// machine, talks to the models that are already here and the process exits with
// the client. Tools: version, models, chat, convert.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

class VicModel;
class Tokenizer;

struct McpOptions {
    std::string home;        // studio home (models.json, active.json); empty = default
    std::string models_dir;  // where `vic_models` looks first; empty = "models"
};

// One session: a request line in, at most one response line out. Notifications
// (no id) return an empty string, as the protocol requires.
class McpSession {
 public:
    explicit McpSession(McpOptions options);
    ~McpSession();

    std::string handle(const std::string& line);

    const std::string& protocol() const { return protocol_; }
    static const char* const kProtocolVersion;

 private:
    json::Value tools_list() const;
    json::Value call_tool(const std::string& name, const json::Value& args);

    std::string tool_version(const json::Value& args);
    std::string tool_models(const json::Value& args);
    std::string tool_chat(const json::Value& args);
    std::string tool_convert(const json::Value& args);

    std::string home() const;
    std::string models_dir() const;
    // A registry id or name, an absolute path, or empty (the active model).
    std::string resolve_model(const std::string& wanted) const;
    // Loads (or reuses) the model and its tokenizer; throws on failure.
    void ensure_model(const std::string& path);

    McpOptions options_;
    std::string protocol_ = kProtocolVersion;
    std::unique_ptr<VicModel> model_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::string model_path_;
};

// Reads requests from stdin until EOF, writing responses to stdout.
int run_mcp_stdio(const McpOptions& options);

// ---------------------------------------------------------------- the registry

// One MCP server the studio knows about: the command an MCP client would run.
struct McpServer {
    std::string id;        // "m_1a2b3c4d"
    std::string name;      // label in the UI
    std::string command;   // program, as the client would spell it
    std::vector<std::string> args;
    std::string added;     // ISO-ish timestamp
    bool builtin = false;  // this binary's own `vic mcp`
};

// Servers persisted as <home>/mcp.json. The first run seeds the built-in one so
// a client can be handed a working config without any setup.
class McpServerStore {
 public:
    McpServerStore(std::string file, std::string builtin_command);

    const std::vector<McpServer>& servers() const { return servers_; }
    const McpServer* find(const std::string& id) const;
    bool add(const std::string& name, const std::string& command, const std::vector<std::string>& args,
             std::string* error);
    bool remove(const std::string& id);
    json::Value to_json() const;
    const std::string& file() const { return file_; }

 private:
    void load();
    void save() const;

    std::string file_;
    std::string builtin_command_;
    std::vector<McpServer> servers_;
};

// What a probe learned about a server: the handshake and the tools it lists.
struct McpProbe {
    bool ok = false;
    std::string protocol;
    std::string server_name;
    std::string server_version;
    std::vector<std::pair<std::string, std::string>> tools;  // name, description
    std::string error;
    int elapsed_ms = 0;
};

// Starts `argv`, runs initialize + tools/list against it and closes it again.
McpProbe probe_mcp_server(const std::vector<std::string>& argv, int timeout_ms = 8000);

}  // namespace vic
