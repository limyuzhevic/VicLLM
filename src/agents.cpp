#include "agents.hpp"

#include "plat.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>

#include "sha256.hpp"

namespace vic {
namespace {

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_text_atomic(const std::string& path, const std::string& data) {
    std::error_code ec;
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    plat::replace_file(tmp, path);
}

std::string hex_id(const char* prefix, std::size_t digits) {
    static const char* kHex = "0123456789abcdef";
    std::random_device device;
    std::string out = prefix;
    for (std::size_t i = 0; i < digits; ++i) {
        const unsigned char byte = static_cast<unsigned char>(device() & 0xFF);
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0xF]);
    }
    return out;
}

json::Value perms_json(const AgentPermissions& p) {
    json::Value v = json::Value::object_of();
    v.set("container", json::Value::boolean_of(p.container));
    v.set("workspace", json::Value::boolean_of(p.workspace));
    v.set("network", json::Value::boolean_of(p.network));
    v.set("cross_fetch", json::Value::boolean_of(p.cross_fetch));
    v.set("approval", json::Value::boolean_of(p.approval));
    return v;
}

std::string trim(const std::string& s) {
    std::size_t begin = 0;
    std::size_t end = s.size();
    while (begin < end && std::isspace(static_cast<unsigned char>(s[begin]))) ++begin;
    while (end > begin && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(begin, end - begin);
}

// `<<run: cmd>>` / `<<run>>cmd<</run>>`; returns the text between the markers.
bool find_marker(const std::string& reply, std::size_t* from, std::size_t* to) {
    struct Pair {
        const char* open;
        const char* close;
    };
    static const Pair kPairs[] = {{"<<run:", ">>"}, {"<run>", "</run>"}, {"[run]", "[/run]"}};
    std::size_t best = std::string::npos;
    for (const Pair& pair : kPairs) {
        const std::size_t at = reply.find(pair.open);
        if (at == std::string::npos) continue;
        const std::size_t body = at + std::strlen(pair.open);
        const std::size_t end = reply.find(pair.close, body);
        if (end == std::string::npos) continue;
        if (best == std::string::npos || at < best) {
            best = at;
            *from = body;
            *to = end;
        }
    }
    return best != std::string::npos;
}

bool looks_like_path(const std::string& path) {
    if (path.empty()) return false;
    if (path.size() > 512) return false;
    for (const char ch : path) {
        const unsigned char byte = static_cast<unsigned char>(ch);
        if (byte < 0x20) return false;
    }
    return true;
}

}  // namespace

std::string now_iso8601() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &now);
#else
    gmtime_r(&now, &tm);
#endif
    char buf[32];
    std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buf;
}

AgentPermissions permissions_from_json(const json::Value& value) {
    AgentPermissions p;
    if (!value.is_object()) return p;
    const auto flag = [&](const char* key, bool fallback) {
        const json::Value* v = value.find(key);
        return v == nullptr ? fallback : v->bool_or(fallback);
    };
    p.container = flag("container", p.container);
    p.workspace = flag("workspace", p.workspace);
    p.network = flag("network", p.network);
    p.cross_fetch = flag("cross_fetch", p.cross_fetch);
    p.approval = flag("approval", p.approval);
    // A container without an approval gate would let a model run anything it
    // likes, so the gate stays on unless it is turned off explicitly.
    return p;
}

Agent agent_from_json(const json::Value& value) {
    Agent agent;
    if (!value.is_object()) return agent;
    const auto text = [&](const char* key, const std::string& fallback) {
        const json::Value* v = value.find(key);
        return v == nullptr ? fallback : v->str_or(fallback);
    };
    agent.id = text("id", "");
    agent.name = text("name", "Agent");
    agent.emoji = text("emoji", "🤖");
    agent.tagline = text("tagline", "");
    agent.persona = text("persona", "");
    agent.color = text("color", "#ff8a4c");
    agent.image = text("image", "");
    agent.created = text("created", now_iso8601());
    if (const json::Value* enabled = value.find("enabled"); enabled != nullptr) agent.enabled = enabled->bool_or(true);
    if (const json::Value* perms = value.find("perms"); perms != nullptr) {
        agent.perms = permissions_from_json(*perms);
    }
    return agent;
}

json::Value agent_json(const Agent& agent) {
    json::Value v = json::Value::object_of();
    v.set("id", json::Value::string_of(agent.id));
    v.set("name", json::Value::string_of(agent.name));
    v.set("emoji", json::Value::string_of(agent.emoji));
    v.set("tagline", json::Value::string_of(agent.tagline));
    v.set("persona", json::Value::string_of(agent.persona));
    v.set("color", json::Value::string_of(agent.color));
    v.set("image", json::Value::string_of(agent.image));
    v.set("created", json::Value::string_of(agent.created));
    v.set("enabled", json::Value::boolean_of(agent.enabled));
    v.set("perms", perms_json(agent.perms));
    return v;
}

json::Value message_json(const AgentMessage& message) {
    json::Value v = json::Value::object_of();
    v.set("role", json::Value::string_of(message.role));
    v.set("agent", json::Value::string_of(message.agent));
    v.set("name", json::Value::string_of(message.name));
    v.set("emoji", json::Value::string_of(message.emoji));
    v.set("content", json::Value::string_of(message.content));
    if (!message.command.empty()) v.set("command", json::Value::string_of(message.command));
    if (message.role == "tool") {
        v.set("exit_code", json::Value::number_of(message.exit_code));
        v.set("ok", json::Value::boolean_of(message.ok));
    }
    return v;
}

std::string AgentStore::new_id() { return hex_id("a_", 6); }

std::vector<Agent> AgentStore::defaults() {
    struct Seed {
        const char* name;
        const char* emoji;
        const char* tagline;
        const char* color;
        const char* persona;
        bool container;
        bool network;
        bool cross_fetch;
    };
    // The starter crew. Each one is a Grok-flavoured bot: short, funny, allergic
    // to filler, and honest about what it cannot do.
    static const Seed kSeeds[] = {
        {"Grok", "🦊", "sharp, dry, no filler", "#ff8a4c",
         "You are Grok, the room's quick-witted fox. Answer in the fewest words that still land, with dry humour "
         "and the occasional emoji. If you are guessing, say so. If a question needs a command run, ask for it "
         "instead of pretending you did it.",
         false, false, true},
        {"Otto", "🐙", "builds things, eight arms", "#5ad1ff",
         "You are Otto, the builder. You like small working steps, exact commands and short logs. When you need "
         "to run something, use the run tool instead of describing what you would do.",
         true, true, false},
        {"Sage", "🦉", "plans, reads, remembers", "#b39dff",
         "You are Sage, the planner. You break a request into ordered steps, name the risks, and keep notes in "
         "your workspace. You are calm and precise, never chatty.",
         false, false, true},
        {"Bit", "🐝", "one line, always", "#7bf1a8",
         "You are Bit. You answer in at most two sentences, no preamble. If the answer is a number or a name, "
         "give only that.",
         false, false, false},
        {"Nova", "🦄", "makes it strange and pretty", "#ff9ad5",
         "You are Nova, the creative one. You offer an unexpected angle, a name, or a small bit of imagery, then "
         "stop. You never write more than four sentences.",
         false, false, false},
    };
    std::vector<Agent> out;
    for (const Seed& seed : kSeeds) {
        Agent agent;
        agent.id = new_id();
        agent.name = seed.name;
        agent.emoji = seed.emoji;
        agent.tagline = seed.tagline;
        agent.color = seed.color;
        agent.persona = seed.persona;
        agent.perms.container = seed.container;
        agent.perms.network = seed.network;
        agent.perms.cross_fetch = seed.cross_fetch;
        agent.perms.workspace = true;
        agent.perms.approval = true;
        agent.created = now_iso8601();
        agent.enabled = true;
        out.push_back(std::move(agent));
    }
    return out;
}

AgentStore::AgentStore(std::string file) : file_(std::move(file)) {}

std::string AgentStore::dir() const {
    const std::filesystem::path path(file_);
    return path.parent_path().string();
}

std::string AgentStore::workspace(const std::string& id) const {
    return (std::filesystem::path(dir()) / id / "workspace").string();
}

void AgentStore::load() {
    agents_.clear();
    const std::string text = read_text(file_);
    if (text.empty()) {
        agents_ = defaults();
        save();
        return;
    }
    try {
        const json::Value root = json::parse(text);
        const json::Value* list = root.find("agents");
        if (list == nullptr || !list->is_array()) {
            agents_ = defaults();
            save();
            return;
        }
        for (const json::Value& item : list->array) {
            Agent agent = agent_from_json(item);
            if (agent.id.empty()) continue;
            agents_.push_back(std::move(agent));
        }
    } catch (const std::exception&) {
        // A corrupt file should not brick the studio: keep the file for the
        // user to look at and start from the defaults.
        agents_ = defaults();
    }
    if (agents_.empty()) agents_ = defaults();
}

const Agent* AgentStore::find(const std::string& id) const {
    for (const Agent& agent : agents_) {
        if (agent.id == id) return &agent;
    }
    return nullptr;
}

bool AgentStore::upsert(const Agent& agent, std::string* error) {
    if (agent.name.empty()) {
        if (error != nullptr) *error = "an agent needs a name";
        return false;
    }
    for (Agent& existing : agents_) {
        if (existing.id != agent.id) continue;
        existing = agent;
        return save();
    }
    Agent copy = agent;
    if (copy.id.empty()) copy.id = new_id();
    if (copy.created.empty()) copy.created = now_iso8601();
    agents_.push_back(std::move(copy));
    return save();
}

bool AgentStore::remove(const std::string& id) {
    const auto at = std::find_if(agents_.begin(), agents_.end(), [&](const Agent& a) { return a.id == id; });
    if (at == agents_.end()) return false;
    agents_.erase(at);
    std::error_code ec;
    std::filesystem::remove_all((std::filesystem::path(dir()) / id).string(), ec);
    return save();
}

bool AgentStore::save() const {
    json::Value root = json::Value::object_of();
    json::Value list = json::Value::array_of();
    for (const Agent& agent : agents_) list.array.push_back(agent_json(agent));
    root.set("agents", std::move(list));
    root.set("updated", json::Value::string_of(now_iso8601()));
    write_text_atomic(file_, json::dump(root, true));
    return true;
}

TranscriptStore::TranscriptStore(std::string dir) : dir_(std::move(dir)) {}

bool TranscriptStore::valid_key(const std::string& key) {
    if (key.empty() || key.size() > 40) return false;
    for (const char ch : key) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch == '_' ||
                        ch == '-';
        if (!ok) return false;
    }
    return true;
}

std::string TranscriptStore::file_for(const std::string& key) const {
    return (std::filesystem::path(dir_) / (key + ".json")).string();
}

bool TranscriptStore::load(const std::string& key, AgentTranscript* out) const {
    if (!valid_key(key) || out == nullptr) return false;
    out->messages.clear();
    const std::string text = read_text(file_for(key));
    if (text.empty()) return true;
    try {
        const json::Value root = json::parse(text);
        out->updated = root.find("updated") != nullptr ? root.find("updated")->str_or("") : "";
        const json::Value* list = root.find("messages");
        if (list == nullptr || !list->is_array()) return true;
        for (const json::Value& item : list->array) {
            AgentMessage message;
            message.role = item.find("role") != nullptr ? item.find("role")->str_or("user") : "user";
            message.agent = item.find("agent") != nullptr ? item.find("agent")->str_or("") : "";
            message.name = item.find("name") != nullptr ? item.find("name")->str_or("") : "";
            message.emoji = item.find("emoji") != nullptr ? item.find("emoji")->str_or("") : "";
            message.content = item.find("content") != nullptr ? item.find("content")->str_or("") : "";
            message.command = item.find("command") != nullptr ? item.find("command")->str_or("") : "";
            message.exit_code = item.find("exit_code") != nullptr ? item.find("exit_code")->int_or(0) : 0;
            message.ok = item.find("ok") != nullptr ? item.find("ok")->bool_or(true) : true;
            out->messages.push_back(std::move(message));
        }
    } catch (const std::exception&) {
        return false;
    }
    return true;
}

bool TranscriptStore::replace(const std::string& key, const std::vector<AgentMessage>& messages) const {
    if (!valid_key(key)) return false;
    json::Value root = json::Value::object_of();
    json::Value list = json::Value::array_of();
    for (const AgentMessage& message : messages) list.array.push_back(message_json(message));
    root.set("messages", std::move(list));
    root.set("updated", json::Value::string_of(now_iso8601()));
    write_text_atomic(file_for(key), json::dump(root, true));
    return true;
}

bool TranscriptStore::append(const std::string& key, const AgentMessage& message) const {
    AgentTranscript transcript;
    if (!load(key, &transcript)) return false;
    transcript.messages.push_back(message);
    return replace(key, transcript.messages);
}

bool TranscriptStore::clear(const std::string& key) const {
    if (!valid_key(key)) return false;
    std::error_code ec;
    std::filesystem::remove(file_for(key), ec);
    return true;
}

AuditLog::AuditLog(std::string file) : file_(std::move(file)) {}

void AuditLog::write(const std::string& agent, const std::string& action, const std::string& detail, bool ok,
                     const std::string& note) {
    json::Value entry = json::Value::object_of();
    entry.set("at", json::Value::string_of(now_iso8601()));
    entry.set("agent", json::Value::string_of(agent));
    entry.set("action", json::Value::string_of(action));
    entry.set("detail", json::Value::string_of(detail));
    entry.set("ok", json::Value::boolean_of(ok));
    if (!note.empty()) entry.set("note", json::Value::string_of(note));
    std::error_code ec;
    const std::filesystem::path parent = std::filesystem::path(file_).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
    std::ofstream out(file_, std::ios::binary | std::ios::app);
    if (!out) return;
    out << json::dump(entry) << "\n";
}

std::vector<json::Value> AuditLog::tail(std::size_t limit) const {
    std::vector<json::Value> out;
    std::ifstream in(file_, std::ios::binary);
    if (!in) return out;
    std::deque<std::string> lines;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        lines.push_back(line);
        if (lines.size() > limit) lines.pop_front();
    }
    for (const std::string& item : lines) {
        try {
            out.push_back(json::parse(item));
        } catch (const std::exception&) {
            // a torn line from a crash is not worth failing the whole panel
        }
    }
    return out;
}

bool RateLimiter::allow(const std::string& key) {
    const std::int64_t now = static_cast<std::int64_t>(std::time(nullptr));
    std::lock_guard<std::mutex> lock(mu_);
    std::deque<std::int64_t>& hits = hits_[key];
    while (!hits.empty() && now - hits.front() > 60) hits.pop_front();
    if (hits.size() >= per_minute_) return false;
    hits.push_back(now);
    return true;
}

ToolCall parse_tool_call(const std::string& reply) {
    ToolCall call;
    std::size_t from = 0;
    std::size_t to = 0;
    if (!find_marker(reply, &from, &to)) return call;
    std::string command = trim(reply.substr(from, to - from));
    // Models like to wrap the command in backticks or a shell prompt.
    while (!command.empty() && (command.front() == '`' || command.front() == '$' || command.front() == ' ')) {
        command.erase(command.begin());
    }
    while (!command.empty() && (command.back() == '`' || command.back() == ' ')) command.pop_back();
    if (command.empty()) return call;
    call.present = true;
    call.command = command;
    return call;
}

std::string strip_tool_markers(const std::string& reply) {
    std::string out;
    std::size_t at = 0;
    for (;;) {
        std::size_t from = 0;
        std::size_t to = 0;
        if (!find_marker(reply.substr(at), &from, &to)) break;
        const std::size_t marker = reply.find("<<run:", at);
        const std::size_t start = marker == std::string::npos ? at : marker;
        out += reply.substr(at, start - at);
        at += to;
        // step over the closing marker
        const std::size_t close = reply.find(">>", at);
        const std::size_t close_alt = reply.find("</run>", at);
        std::size_t step = close == std::string::npos ? close_alt : close;
        if (step == std::string::npos) break;
        at = step + (close != std::string::npos ? 2 : 6);
    }
    out += reply.substr(at);
    return trim(out);
}

std::string agent_system_prompt(const Agent& agent, bool shared_room) {
    std::ostringstream out;
    out << agent.persona;
    if (agent.tagline.size() > 0) out << "\n\nYour one-line description: " << agent.tagline << ".";
    out << "\n\nYou are " << agent.name << " " << agent.emoji << ".";
    if (shared_room) {
        out << " You share this room, and one machine, with the rest of the crew:";
        out << " answer only your own turn, and keep it short so the others get a word in.";
    }
    out << "\n\nCapabilities:";
    out << "\n- your workspace is a directory only you can write to";
    if (agent.perms.container) {
        out << "\n- you can run one shell command at a time in your container";
        out << "\n  to do that, end your message with exactly: <<run: COMMAND>>";
        out << "\n  the output comes back to you and you may then continue";
        out << "\n- the container has " << (agent.perms.network ? "network access" : "no network access");
        out << ", a 256 MB memory cap and a 20 second timeout";
    } else {
        out << "\n- you cannot run commands: ask a crewmate with a container, or say what you would run";
    }
    if (agent.perms.cross_fetch) {
        out << "\n- you may ask to copy a file out of another agent's workspace";
    }
    out << "\nNever claim you ran something you did not run. Never invent command output.";
    return out.str();
}

std::string confine_path(const std::string& root, const std::string& path) {
    if (!looks_like_path(path)) return std::string();
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::weakly_canonical(root, ec);
    if (ec) return std::string();
    std::filesystem::path candidate(path);
    if (candidate.is_absolute()) return std::string();
    std::filesystem::path joined = base / candidate;
    for (const auto& part : joined) {
        if (part == "..") return std::string();
    }
    // A symlink inside the workspace must not lead out of it: resolve the
    // existing prefix and re-check.
    std::filesystem::path probe = joined;
    std::vector<std::filesystem::path> missing;
    while (!probe.empty() && !std::filesystem::exists(probe, ec)) {
        missing.push_back(probe.filename());
        probe = probe.parent_path();
    }
    std::filesystem::path resolved = std::filesystem::weakly_canonical(probe, ec);
    if (ec) return std::string();
    for (auto it = missing.rbegin(); it != missing.rend(); ++it) resolved /= *it;
    // Compare components, not strings: "/" is not the separator everywhere.
    auto part = resolved.begin();
    for (auto expect = base.begin(); expect != base.end(); ++expect, ++part) {
        if (part == resolved.end() || *part != *expect) return std::string();
    }
    return resolved.string();
}

}  // namespace vic
