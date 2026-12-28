// The crew endpoints: agents, the Mika room, their containers and their files.
//
// Everything that can run code or move bytes between agents goes through the
// permission checks in run_in_container() / api_agents(); the UI never gets to
// bypass them. See docs/AGENTS.md.
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

#include "plat.hpp"


#include "studio.hpp"

namespace vic {
namespace {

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

std::string read_file(const std::string& path, std::size_t limit) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    std::string out;
    out.resize(limit);
    in.read(&out[0], static_cast<std::streamsize>(limit));
    out.resize(static_cast<std::size_t>(in.gcount()));
    return out;
}

bool write_file(const std::string& path, const std::string& data) {
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return false;
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
    return static_cast<bool>(out);
}

// Directory listing of a workspace, without following anything out of it.
json::Value list_dir(const std::string& root, const std::string& relative) {
    json::Value out = json::Value::array_of();
    const std::string resolved = confine_path(root, relative.empty() ? "." : relative);
    if (resolved.empty()) return out;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(resolved, ec)) {
        const std::filesystem::file_status status = entry.symlink_status(ec);
        json::Value item = json::Value::object_of();
        item.set("name", json::Value::string_of(entry.path().filename().string()));
        const bool dir = std::filesystem::is_directory(status);
        item.set("dir", json::Value::boolean_of(dir));
        item.set("bytes", json::Value::number_of(static_cast<double>(dir ? 0 : entry.file_size(ec))));
        out.array.push_back(std::move(item));
    }
    return out;
}

// The room transcript as plain chat messages for the model: every speaker is a
// user turn tagged with its emoji, except the agent that is answering.
std::vector<ChatMessage> room_messages(const AgentTranscript& transcript, const std::string& speaker) {
    std::vector<ChatMessage> out;
    for (const AgentMessage& message : transcript.messages) {
        if (message.role == "system") continue;
        ChatMessage chat;
        if (message.role == "assistant") {
            chat.role = "assistant";
            chat.content = message.content;
        } else if (message.role == "tool") {
            chat.role = "user";
            chat.content = "[command `" + message.command + "` in " + (message.agent.empty() ? "the room" : message.name) +
                           " exited " + std::to_string(message.exit_code) + "]\n" + message.content;
        } else {
            chat.role = "user";
            chat.content = message.agent.empty() ? message.content
                                                 : message.emoji + " " + message.name + ": " + message.content;
            if (!speaker.empty() && message.agent == speaker) chat.role = "assistant";
        }
        if (chat.content.empty()) continue;
        out.push_back(std::move(chat));
    }
    return out;
}

std::string trim_reply(const std::string& text, std::size_t limit) {
    std::string out = text;
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
    while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
    if (out.size() > limit) out = out.substr(0, limit) + "…";
    return out;
}

}  // namespace

void Studio::api_agents(const http::Request& req, http::Response& res) {
    const std::string& path = req.path;

    if (path == "/api/agents") {
        if (req.method == "GET") {
            json::Value list = json::Value::array_of();
            for (const Agent& agent : agents_.agents()) {
                json::Value item = agent_json(agent);
                item.set("workspace", json::Value::string_of(agents_.workspace(agent.id)));
                list.array.push_back(std::move(item));
            }
            json::Value out = json::Value::object_of();
            out.set("agents", std::move(list));
            out.set("home", json::Value::string_of(agents_.dir()));
            out.set("root", json::Value::boolean_of(plat::effective_uid() == 0));
            out.set("audit", json::Value::string_of(audit_.path()));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "POST") {
            Agent agent;
            try {
                const json::Value body = must_parse(req.body);
                // A default name would let an accidental empty POST join the
                // crew, so the name has to be there.
                const json::Value* name = body.find("name");
                if (name == nullptr || name->str_or("").empty()) {
                    send_error(res, 400, "an agent needs a name");
                    return;
                }
                agent = agent_from_json(body);
            } catch (const std::exception& e) {
                send_error(res, 400, std::string("bad JSON: ") + e.what());
                return;
            }
            agent.id = AgentStore::new_id();
            agent.created = now_iso8601();
            std::string error;
            if (!agents_.upsert(agent, &error)) {
                send_error(res, 400, error.empty() ? "cannot create the agent" : error);
                return;
            }
            std::error_code ec;
            std::filesystem::create_directories(agents_.workspace(agent.id), ec);
            audit_.write(agent.id, "create", agent.name, true);
            json::Value out = json::Value::object_of();
            out.set("agent", agent_json(agent));
            send_json(res, 200, out);
            return;
        }
        send_error(res, 405, "use GET or POST");
        return;
    }

    if (path == "/api/agents/audit") {
        json::Value list = json::Value::array_of();
        for (const json::Value& entry : audit_.tail(200)) list.array.push_back(entry);
        json::Value out = json::Value::object_of();
        out.set("entries", std::move(list));
        out.set("path", json::Value::string_of(audit_.path()));
        send_json(res, 200, out);
        return;
    }

    if (path == "/api/agents/parallel") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        std::string command;
        try {
            const json::Value body = must_parse(req.body);
            command = body.find("command") != nullptr ? body.find("command")->str_or("") : "";
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        if (command.empty()) {
            send_error(res, 400, "command is required");
            return;
        }
        // Every agent gets its own container, so the commands really do run at
        // the same time; the result is ordered like the crew list.
        std::vector<const Agent*> crew;
        for (const Agent& agent : agents_.agents()) {
            if (agent.enabled) crew.push_back(&agent);
        }
        std::vector<ToolRun> results(crew.size());
        std::vector<std::thread> workers;
        workers.reserve(crew.size());
        for (std::size_t i = 0; i < crew.size(); ++i) {
            workers.emplace_back([this, &crew, &results, i, &command] {
                results[i] = run_in_container(*crew[i], command, "parallel");
            });
        }
        for (std::thread& worker : workers) worker.join();
        json::Value list = json::Value::array_of();
        for (std::size_t i = 0; i < crew.size(); ++i) {
            json::Value item = json::Value::object_of();
            item.set("id", json::Value::string_of(crew[i]->id));
            item.set("name", json::Value::string_of(crew[i]->name));
            item.set("emoji", json::Value::string_of(crew[i]->emoji));
            item.set("ok", json::Value::boolean_of(results[i].ok));
            item.set("exit_code", json::Value::number_of(results[i].exit_code));
            item.set("output", json::Value::string_of(results[i].output));
            item.set("error", json::Value::string_of(results[i].error));
            list.array.push_back(std::move(item));
        }
        json::Value out = json::Value::object_of();
        out.set("results", std::move(list));
        send_json(res, 200, out);
        return;
    }

    if (path.rfind("/api/agents/", 0) != 0) {
        send_error(res, 404, "unknown agents endpoint");
        return;
    }
    const std::string rest = path.substr(std::string("/api/agents/").size());
    const std::size_t slash = rest.find('/');
    const std::string id = rest.substr(0, slash);
    const std::string sub = slash == std::string::npos ? std::string() : rest.substr(slash + 1);
    const Agent* found = agents_.find(id);
    if (found == nullptr) {
        send_error(res, 404, "unknown agent");
        return;
    }
    // Copy: the store can be rewritten underneath us by another request.
    const Agent agent = *found;

    if (sub.empty()) {
        if (req.method == "GET") {
            json::Value out = json::Value::object_of();
            out.set("agent", agent_json(agent));
            out.set("workspace", json::Value::string_of(agents_.workspace(agent.id)));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "PATCH" || req.method == "PUT") {
            Agent updated = agent;
            try {
                const json::Value body = must_parse(req.body);
                if (const json::Value* v = body.find("name"); v != nullptr) updated.name = v->str_or(updated.name);
                if (const json::Value* v = body.find("emoji"); v != nullptr) updated.emoji = v->str_or(updated.emoji);
                if (const json::Value* v = body.find("tagline"); v != nullptr) updated.tagline = v->str_or("");
                if (const json::Value* v = body.find("persona"); v != nullptr) updated.persona = v->str_or("");
                if (const json::Value* v = body.find("color"); v != nullptr) updated.color = v->str_or(updated.color);
                if (const json::Value* v = body.find("image"); v != nullptr) updated.image = v->str_or("");
                if (const json::Value* v = body.find("enabled"); v != nullptr) updated.enabled = v->bool_or(true);
                if (const json::Value* v = body.find("perms"); v != nullptr) {
                    const AgentPermissions perms = permissions_from_json(*v);
                    // Turning the approval gate off for a container agent is a
                    // deliberate act: require it to be sent on its own.
                    updated.perms = perms;
                }
            } catch (const std::exception& e) {
                send_error(res, 400, std::string("bad JSON: ") + e.what());
                return;
            }
            std::string error;
            if (!agents_.upsert(updated, &error)) {
                send_error(res, 400, error);
                return;
            }
            audit_.write(agent.id, "update", updated.name, true);
            json::Value out = json::Value::object_of();
            out.set("agent", agent_json(updated));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "DELETE") {
            if (!agents_.remove(agent.id)) {
                send_error(res, 400, "cannot remove the agent");
                return;
            }
            transcripts_.clear(agent.id);
            audit_.write(agent.id, "remove", agent.name, true);
            send_json(res, 200, json::Value::object_of());
            return;
        }
        send_error(res, 405, "use GET, PATCH or DELETE");
        return;
    }

    if (sub == "transcript") {
        if (req.method == "GET") {
            AgentTranscript transcript;
            transcripts_.load(agent.id, &transcript);
            json::Value list = json::Value::array_of();
            for (const AgentMessage& message : transcript.messages) list.array.push_back(message_json(message));
            json::Value out = json::Value::object_of();
            out.set("messages", std::move(list));
            out.set("agent", agent_json(agent));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "DELETE") {
            transcripts_.clear(agent.id);
            send_json(res, 200, json::Value::object_of());
            return;
        }
        send_error(res, 405, "use GET or DELETE");
        return;
    }

    if (sub == "chat") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        agent_chat(req, res, agent);
        return;
    }

    if (sub == "run") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        std::string command;
        try {
            const json::Value body = must_parse(req.body);
            command = body.find("command") != nullptr ? body.find("command")->str_or("") : "";
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        const ToolRun run = run_in_container(agent, command, "");
        AgentMessage message;
        message.role = "tool";
        message.agent = agent.id;
        message.name = agent.name;
        message.emoji = agent.emoji;
        message.command = command;
        message.exit_code = run.exit_code;
        message.ok = run.ok;
        message.content = run.ok ? run.output : (run.error.empty() ? run.output : run.error);
        transcripts_.append(agent.id, message);
        json::Value out = json::Value::object_of();
        out.set("ok", json::Value::boolean_of(run.ok));
        out.set("exit_code", json::Value::number_of(run.exit_code));
        out.set("output", json::Value::string_of(run.output));
        out.set("error", json::Value::string_of(run.error));
        out.set("message", message_json(message));
        send_json(res, 200, out);
        return;
    }

    if (sub == "files") {
        if (req.method == "GET") {
            if (!agent.perms.workspace) {
                send_error(res, 403, agent.name + " has no workspace permission");
                return;
            }
            const std::string relative = req.param("path");
            json::Value out = json::Value::object_of();
            out.set("path", json::Value::string_of(relative.empty() ? "." : relative));
            out.set("entries", list_dir(agents_.workspace(agent.id), relative));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "PUT" || req.method == "POST") {
            if (!agent.perms.workspace) {
                send_error(res, 403, agent.name + " has no workspace permission");
                return;
            }
            std::string relative;
            std::string content;
            try {
                const json::Value body = must_parse(req.body);
                relative = body.find("path") != nullptr ? body.find("path")->str_or("") : "";
                content = body.find("content") != nullptr ? body.find("content")->str_or("") : "";
            } catch (const std::exception& e) {
                send_error(res, 400, std::string("bad JSON: ") + e.what());
                return;
            }
            const std::string target = confine_path(agents_.workspace(agent.id), relative);
            if (target.empty() || relative.empty()) {
                send_error(res, 400, "path escapes the workspace");
                return;
            }
            if (content.size() > 1u << 20) {
                send_error(res, 400, "file too large (1 MiB limit)");
                return;
            }
            if (!write_file(target, content)) {
                send_error(res, 500, "cannot write " + relative);
                return;
            }
            audit_.write(agent.id, "write", relative, true, std::to_string(content.size()) + " bytes");
            send_json(res, 200, json::Value::object_of());
            return;
        }
        send_error(res, 405, "use GET or PUT");
        return;
    }

    if (sub == "fetch") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        if (!agent.perms.cross_fetch) {
            audit_.write(agent.id, "fetch", "", false, "no cross_fetch permission");
            send_error(res, 403, agent.name + " is not allowed to read other workspaces");
            return;
        }
        std::string from;
        std::string relative;
        try {
            const json::Value body = must_parse(req.body);
            from = body.find("from") != nullptr ? body.find("from")->str_or("") : "";
            relative = body.find("path") != nullptr ? body.find("path")->str_or("") : "";
        } catch (const std::exception& e) {
            send_error(res, 400, std::string("bad JSON: ") + e.what());
            return;
        }
        const Agent* other = agents_.find(from);
        if (other == nullptr || from == agent.id) {
            send_error(res, 404, "unknown or identical source agent");
            return;
        }
        if (!other->perms.workspace) {
            audit_.write(agent.id, "fetch", from + ":" + relative, false, "source has no workspace");
            send_error(res, 403, other->name + " does not share a workspace");
            return;
        }
        const std::string source = confine_path(agents_.workspace(from), relative);
        if (source.empty() || relative.empty()) {
            audit_.write(agent.id, "fetch", from + ":" + relative, false, "path escapes");
            send_error(res, 400, "path escapes the source workspace");
            return;
        }
        std::error_code ec;
        if (!std::filesystem::is_regular_file(source, ec)) {
            audit_.write(agent.id, "fetch", from + ":" + relative, false, "not a file");
            send_error(res, 404, "no such file in " + other->name + "'s workspace");
            return;
        }
        const std::string content = read_file(source, 1u << 20);
        const std::string name = std::filesystem::path(relative).filename().string();
        const std::string target = confine_path(agents_.workspace(agent.id), "shared/" + name);
        if (target.empty() || !write_file(target, content)) {
            audit_.write(agent.id, "fetch", from + ":" + relative, false, "cannot write copy");
            send_error(res, 500, "cannot write the copy into the workspace");
            return;
        }
        audit_.write(agent.id, "fetch", other->name + ":" + relative, true,
                     std::to_string(content.size()) + " bytes -> shared/" + name);
        json::Value out = json::Value::object_of();
        out.set("from", json::Value::string_of(other->name));
        out.set("path", json::Value::string_of(relative));
        out.set("wrote", json::Value::string_of("shared/" + name));
        out.set("bytes", json::Value::number_of(static_cast<double>(content.size())));
        out.set("content", json::Value::string_of(content.substr(0, 4000)));
        send_json(res, 200, out);
        return;
    }

    send_error(res, 404, "unknown agent endpoint");
}

void Studio::agent_chat(const http::Request& req, http::Response& res, const Agent& agent) {
    if (!res.open_stream(200, "text/event-stream")) return;
    const auto emit = [&](const json::Value& event) { return res.write_event(json::dump(event)); };
    const auto frame = [&](const char* type) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of(type));
        ev.set("agent", json::Value::string_of(agent.id));
        ev.set("name", json::Value::string_of(agent.name));
        ev.set("emoji", json::Value::string_of(agent.emoji));
        return ev;
    };
    const auto fail = [&](const std::string& message) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("error"));
        ev.set("error", json::Value::string_of(message));
        emit(ev);
        res.close();
    };

    std::string text;
    bool approve = false;
    int max_tokens = 256;
    try {
        const json::Value body = must_parse(req.body);
        text = body.find("message") != nullptr ? body.find("message")->str_or("") : "";
        approve = body.find("approve") != nullptr && body.find("approve")->bool_or(false);
        max_tokens = body.find("max_tokens") != nullptr ? static_cast<int>(body.find("max_tokens")->int_or(256)) : 256;
    } catch (const std::exception& e) {
        fail(std::string("bad JSON: ") + e.what());
        return;
    }
    text = trim_reply(text, 8000);
    if (text.empty()) {
        fail("message is required");
        return;
    }
    if (active_model() == nullptr) {
        fail("no model loaded - open Models and press Run on a .vic file");
        return;
    }
    if (!agent.enabled) {
        fail(agent.name + " is disabled");
        return;
    }

    AgentTranscript transcript;
    transcripts_.load(agent.id, &transcript);
    AgentMessage user;
    user.role = "user";
    user.content = text;
    transcript.messages.push_back(user);
    transcripts_.replace(agent.id, transcript.messages);

    std::vector<ChatMessage> chat;
    ChatMessage system;
    system.role = "system";
    system.content = agent_system_prompt(agent, false);
    chat.push_back(system);
    for (const AgentMessage& message : transcript.messages) {
        ChatMessage turn;
        if (message.role == "assistant") {
            turn.role = "assistant";
            turn.content = message.content;
        } else if (message.role == "tool") {
            turn.role = "user";
            turn.content = "[`" + message.command + "` exited " + std::to_string(message.exit_code) + "]\n" +
                           message.content;
        } else if (message.role == "user") {
            turn.role = "user";
            turn.content = message.content;
        } else {
            continue;
        }
        if (!turn.content.empty()) chat.push_back(std::move(turn));
    }
    // Keep the window sane: the last few turns are what matter.
    while (chat.size() > 13) chat.erase(chat.begin() + 1);

    json::Value start = frame("start");
    start.set("prompt_tokens", json::Value::number_of(0));
    emit(start);

    SampleOptions sample;
    sample.max_new_tokens = std::max(1, std::min(max_tokens, 1024));
    sample.temperature = 0.7f;
    sample.top_p = 0.95f;
    sample.repetition_penalty = 1.1f;

    std::string reply;
    GenerationStats stats;
    std::string error;
    const bool generated = generate(
        chat, sample,
        [&](const std::string& piece) {
            reply += piece;
            json::Value ev = frame("token");
            ev.set("text", json::Value::string_of(piece));
            return emit(ev) && res.ok();
        },
        &stats, &error);
    if (!generated) {
        fail(error);
        return;
    }

    const ToolCall call = parse_tool_call(reply);
    std::string visible = strip_tool_markers(reply);
    if (call.present) {
        const bool allowed = agent.perms.container && (!agent.perms.approval || approve);
        json::Value ev = frame("tool");
        ev.set("command", json::Value::string_of(call.command));
        ev.set("status", json::Value::string_of(allowed ? "running" : (agent.perms.container ? "pending" : "denied")));
        if (!agent.perms.container) {
            ev.set("reason", json::Value::string_of(agent.name + " has no container permission"));
        } else if (!allowed) {
            ev.set("reason", json::Value::string_of("waiting for your approval"));
        }
        emit(ev);

        AgentMessage tool;
        tool.role = "tool";
        tool.agent = agent.id;
        tool.name = agent.name;
        tool.emoji = agent.emoji;
        tool.command = call.command;
        if (allowed) {
            const ToolRun run = run_in_container(agent, call.command, "");
            tool.exit_code = run.exit_code;
            tool.ok = run.ok;
            tool.content = run.ok ? run.output : (run.error.empty() ? run.output : run.error);
            json::Value done = frame("tool_result");
            done.set("command", json::Value::string_of(call.command));
            done.set("ok", json::Value::boolean_of(run.ok));
            done.set("exit_code", json::Value::number_of(run.exit_code));
            done.set("output", json::Value::string_of(tool.content));
            done.set("error", json::Value::string_of(run.error));
            emit(done);
            transcripts_.append(agent.id, tool);
        } else {
            // Recorded as a refusal so the model sees what happened, but the
            // command is not run and nothing is charged against the limit.
            tool.ok = false;
            tool.exit_code = -1;
            tool.content = std::string("not run: ") +
                           (agent.perms.container ? "waiting for the user's approval" : "no permission");
            audit_.write(agent.id, "run", call.command, false,
                         agent.perms.container ? "awaiting approval" : "no container permission");
            transcripts_.append(agent.id, tool);
        }
    }

    AgentMessage assistant;
    assistant.role = "assistant";
    assistant.agent = agent.id;
    assistant.name = agent.name;
    assistant.emoji = agent.emoji;
    assistant.content = visible.empty() ? reply : visible;
    transcripts_.append(agent.id, assistant);

    json::Value done = frame("done");
    done.set("reply", json::Value::string_of(assistant.content));
    done.set("prompt_tokens", json::Value::number_of(double(stats.prompt_tokens)));
    done.set("tokens", json::Value::number_of(double(stats.generated_tokens)));
    done.set("pending_tool", json::Value::boolean_of(call.present && agent.perms.container && !approve));
    if (call.present) done.set("command", json::Value::string_of(call.command));
    emit(done);
    res.close();
}

void Studio::api_mika(const http::Request& req, http::Response& res) {
    if (req.path == "/api/mika") {
        if (req.method == "GET") {
            AgentTranscript transcript;
            transcripts_.load("mika", &transcript);
            json::Value list = json::Value::array_of();
            for (const AgentMessage& message : transcript.messages) list.array.push_back(message_json(message));
            json::Value out = json::Value::object_of();
            out.set("messages", std::move(list));
            out.set("room", json::Value::string_of("Mika"));
            out.set("updated", json::Value::string_of(transcript.updated));
            send_json(res, 200, out);
            return;
        }
        if (req.method == "DELETE") {
            transcripts_.clear("mika");
            send_json(res, 200, json::Value::object_of());
            return;
        }
        send_error(res, 405, "use GET or DELETE");
        return;
    }
    if (req.path == "/api/mika/chat") {
        if (req.method != "POST") {
            send_error(res, 405, "POST only");
            return;
        }
        mika_chat(req, res);
        return;
    }
    send_error(res, 404, "unknown Mika endpoint");
}

void Studio::mika_chat(const http::Request& req, http::Response& res) {
    if (!res.open_stream(200, "text/event-stream")) return;
    const auto emit = [&](const json::Value& event) { return res.write_event(json::dump(event)); };
    const auto fail = [&](const std::string& message) {
        json::Value ev = json::Value::object_of();
        ev.set("type", json::Value::string_of("error"));
        ev.set("error", json::Value::string_of(message));
        emit(ev);
        res.close();
    };

    std::string text;
    int max_tokens = 160;
    std::vector<std::string> only;
    try {
        const json::Value body = must_parse(req.body);
        text = body.find("message") != nullptr ? body.find("message")->str_or("") : "";
        max_tokens = body.find("max_tokens") != nullptr ? static_cast<int>(body.find("max_tokens")->int_or(160)) : 160;
        if (const json::Value* ids = body.find("agents"); ids != nullptr && ids->is_array()) {
            for (const json::Value& id : ids->array) only.push_back(id.str_or(""));
        }
    } catch (const std::exception& e) {
        fail(std::string("bad JSON: ") + e.what());
        return;
    }
    text = trim_reply(text, 8000);
    if (text.empty()) {
        fail("message is required");
        return;
    }
    if (active_model() == nullptr) {
        fail("no model loaded - open Models and press Run on a .vic file");
        return;
    }

    std::vector<Agent> speakers;
    for (const Agent& agent : agents_.agents()) {
        if (!agent.enabled) continue;
        if (!only.empty() && std::find(only.begin(), only.end(), agent.id) == only.end()) continue;
        speakers.push_back(agent);
    }
    if (speakers.empty()) {
        fail("no enabled agents in the room");
        return;
    }

    AgentTranscript transcript;
    transcripts_.load("mika", &transcript);
    AgentMessage user;
    user.role = "user";
    user.content = text;
    transcript.messages.push_back(user);
    transcripts_.replace("mika", transcript.messages);

    SampleOptions sample;
    sample.max_new_tokens = std::max(16, std::min(max_tokens, 512));
    sample.temperature = 0.8f;
    sample.top_p = 0.95f;
    sample.repetition_penalty = 1.1f;

    for (const Agent& agent : speakers) {
        if (!res.ok()) break;
        json::Value start = json::Value::object_of();
        start.set("type", json::Value::string_of("agent_start"));
        start.set("agent", json::Value::string_of(agent.id));
        start.set("name", json::Value::string_of(agent.name));
        start.set("emoji", json::Value::string_of(agent.emoji));
        start.set("color", json::Value::string_of(agent.color));
        emit(start);

        std::vector<ChatMessage> chat;
        ChatMessage system;
        system.role = "system";
        system.content = agent_system_prompt(agent, true);
        chat.push_back(system);
        std::vector<ChatMessage> room = room_messages(transcript, agent.id);
        while (room.size() > 13) room.erase(room.begin());
        chat.insert(chat.end(), room.begin(), room.end());

        std::string reply;
        GenerationStats stats;
        std::string error;
        const bool generated = generate(
            chat, sample,
            [&](const std::string& piece) {
                reply += piece;
                json::Value ev = json::Value::object_of();
                ev.set("type", json::Value::string_of("token"));
                ev.set("agent", json::Value::string_of(agent.id));
                ev.set("text", json::Value::string_of(piece));
                return emit(ev) && res.ok();
            },
            &stats, &error);
        if (!generated) {
            json::Value ev = json::Value::object_of();
            ev.set("type", json::Value::string_of("error"));
            ev.set("agent", json::Value::string_of(agent.id));
            ev.set("error", json::Value::string_of(error));
            emit(ev);
            continue;
        }

        const ToolCall call = parse_tool_call(reply);
        std::string visible = strip_tool_markers(reply);
        if (call.present) {
            // The room shares one machine, so the command runs in the room's
            // container, under the speaker's own permissions.
            const bool allowed = agent.perms.container && !agent.perms.approval;
            json::Value ev = json::Value::object_of();
            ev.set("type", json::Value::string_of("tool"));
            ev.set("agent", json::Value::string_of(agent.id));
            ev.set("command", json::Value::string_of(call.command));
            ev.set("status", json::Value::string_of(allowed ? "running" : "pending"));
            ev.set("reason", json::Value::string_of(allowed ? "" : "approval needed (run it from " + agent.name + "'s chat)"));
            emit(ev);
            if (allowed) {
                const ToolRun run = run_in_container(agent, call.command, "mika");
                AgentMessage tool;
                tool.role = "tool";
                tool.agent = agent.id;
                tool.name = agent.name;
                tool.emoji = agent.emoji;
                tool.command = call.command;
                tool.exit_code = run.exit_code;
                tool.ok = run.ok;
                tool.content = run.ok ? run.output : (run.error.empty() ? run.output : run.error);
                transcript.messages.push_back(tool);
                json::Value done = json::Value::object_of();
                done.set("type", json::Value::string_of("tool_result"));
                done.set("agent", json::Value::string_of(agent.id));
                done.set("command", json::Value::string_of(call.command));
                done.set("ok", json::Value::boolean_of(run.ok));
                done.set("exit_code", json::Value::number_of(run.exit_code));
                done.set("output", json::Value::string_of(tool.content));
                emit(done);
            }
        }

        AgentMessage assistant;
        assistant.role = "assistant";
        assistant.agent = agent.id;
        assistant.name = agent.name;
        assistant.emoji = agent.emoji;
        assistant.content = visible.empty() ? reply : visible;
        transcript.messages.push_back(assistant);

        json::Value done = json::Value::object_of();
        done.set("type", json::Value::string_of("agent_done"));
        done.set("agent", json::Value::string_of(agent.id));
        done.set("name", json::Value::string_of(agent.name));
        done.set("reply", json::Value::string_of(assistant.content));
        done.set("tokens", json::Value::number_of(double(stats.generated_tokens)));
        emit(done);
    }
    transcripts_.replace("mika", transcript.messages);

    json::Value done = json::Value::object_of();
    done.set("type", json::Value::string_of("done"));
    done.set("speakers", json::Value::number_of(double(speakers.size())));
    emit(done);
    res.close();
}

}  // namespace vic
