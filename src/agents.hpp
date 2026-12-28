// The crew: agents with a personality, a private workspace and a container.
//
// An agent is a persona plus a set of capabilities. The capabilities are the
// security boundary: nothing runs in a container, and no file leaves another
// agent's workspace, unless the agent's permissions allow it and (by default) a
// human approves the command. Every decision lands in the audit log.
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

struct AgentPermissions {
    bool container = false;   // may run commands in its own container
    bool workspace = true;    // may read and write its own workspace
    bool network = false;     // container keeps a network namespace
    bool cross_fetch = false; // may copy files out of another agent's workspace
    bool approval = true;     // a human has to allow each command
};

struct Agent {
    std::string id;       // "a_" + 12 hex digits
    std::string name;     // "Grok"
    std::string emoji;    // "🦊"
    std::string tagline;  // one line under the name
    std::string persona;  // system prompt
    std::string color;    // "#ff8a4c" accent for the UI
    std::string image;    // container image, empty = the studio default
    AgentPermissions perms;
    std::string created;
    bool enabled = true;
};

// One turn in a conversation. `agent` is empty for the user and for the shared
// room's own notes.
struct AgentMessage {
    std::string role;  // "user" | "assistant" | "tool" | "system"
    std::string agent;
    std::string name;
    std::string emoji;
    std::string content;
    std::string command;  // tool turns only
    int exit_code = 0;
    bool ok = true;
};

struct AgentTranscript {
    std::vector<AgentMessage> messages;
    std::string updated;
};

// <home>/agents.json. Seeds the starter crew the first time it is read.
class AgentStore {
 public:
    explicit AgentStore(std::string file);

    void load();
    const std::vector<Agent>& agents() const { return agents_; }
    const Agent* find(const std::string& id) const;
    bool upsert(const Agent& agent, std::string* error);
    bool remove(const std::string& id);
    bool save() const;
    std::string workspace(const std::string& id) const;
    std::string dir() const;
    static std::string new_id();
    static std::vector<Agent> defaults();

 private:
    std::string file_;
    std::vector<Agent> agents_;
};

// One JSON file per conversation: "mika" for the shared room, an agent id for a
// direct chat.
class TranscriptStore {
 public:
    explicit TranscriptStore(std::string dir);

    bool load(const std::string& key, AgentTranscript* out) const;
    bool append(const std::string& key, const AgentMessage& message) const;
    bool replace(const std::string& key, const std::vector<AgentMessage>& messages) const;
    bool clear(const std::string& key) const;
    static bool valid_key(const std::string& key);

 private:
    std::string file_for(const std::string& key) const;
    std::string dir_;
};

// Append-only JSONL log of every capability decision, for the audit panel.
class AuditLog {
 public:
    explicit AuditLog(std::string file);

    void write(const std::string& agent, const std::string& action, const std::string& detail, bool ok,
               const std::string& note = "");
    std::vector<json::Value> tail(std::size_t limit) const;
    std::string path() const { return file_; }

 private:
    std::string file_;
};

// Sliding-window limiter so a looping model cannot spin a container forever.
class RateLimiter {
 public:
    explicit RateLimiter(std::size_t per_minute = 40) : per_minute_(per_minute) {}
    bool allow(const std::string& key);
    void set_limit(std::size_t per_minute) { per_minute_ = per_minute; }

 private:
    std::size_t per_minute_;
    mutable std::mutex mu_;
    std::map<std::string, std::deque<std::int64_t>> hits_;
};

// ---- the tool protocol -------------------------------------------------------

struct ToolCall {
    bool present = false;
    std::string command;
};

// Recognises the first `<<run: cmd>>` in a reply. Models that wrap the marker in
// code fences still match, which is most of them.
ToolCall parse_tool_call(const std::string& reply);

// Text stripped of every tool marker, so the marker never reaches the UI.
std::string strip_tool_markers(const std::string& reply);

// The system prompt for an agent: persona, capabilities, tool syntax.
std::string agent_system_prompt(const Agent& agent, bool shared_room);

// Resolves `path` inside `root` and refuses anything that escapes it: absolute
// paths, "..", and symlinks pointing out. Empty string means "not allowed".
std::string confine_path(const std::string& root, const std::string& path);

// json::Value <-> structs, shared by the store and the HTTP handlers.
json::Value agent_json(const Agent& agent);
json::Value message_json(const AgentMessage& message);
Agent agent_from_json(const json::Value& value);
AgentPermissions permissions_from_json(const json::Value& value);
std::string now_iso8601();

}  // namespace vic
