// The MCP page's API: list the servers this machine runs, add one, remove one,
// and probe one by actually starting it and speaking the protocol to it.
//
// Nothing here re-implements MCP: a probe is `plat::run_process_input` with the
// three handshake messages and a deadline, so the answer the page shows is what
// a real client would get. See docs/MCP.md.
#include <string>
#include <vector>

#include "mcp.hpp"
#include "studio.hpp"

namespace vic {
namespace {

std::vector<std::string> read_args(const json::Value& body) {
    std::vector<std::string> args;
    const json::Value* value = body.find("args");
    if (value == nullptr) return args;
    if (value->is_array()) {
        for (const json::Value& item : value->array) {
            if (item.is_string() && !item.str().empty()) args.push_back(item.str());
        }
        return args;
    }
    if (!value->is_string()) return args;
    // One line, split on whitespace, with "double" or 'single' quotes kept.
    const std::string text = value->str();
    std::string current;
    char quote = 0;
    for (char c : text) {
        if (quote != 0) {
            if (c == quote) {
                quote = 0;
            } else {
                current += c;
            }
        } else if (c == '"' || c == '\'') {
            quote = c;
        } else if (c == ' ' || c == '\t') {
            if (!current.empty()) {
                args.push_back(current);
                current.clear();
            }
        } else {
            current += c;
        }
    }
    if (!current.empty()) args.push_back(current);
    return args;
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

json::Value probe_json(const McpProbe& probe) {
    json::Value out = json::Value::object_of();
    out.set("ok", json::Value::boolean_of(probe.ok));
    out.set("protocol", json::Value::string_of(probe.protocol));
    out.set("elapsed_ms", json::Value::number_of(probe.elapsed_ms));
    if (!probe.error.empty()) out.set("error", json::Value::string_of(probe.error));
    json::Value server = json::Value::object_of();
    server.set("name", json::Value::string_of(probe.server_name));
    server.set("version", json::Value::string_of(probe.server_version));
    out.set("server", std::move(server));
    json::Value tools = json::Value::array_of();
    for (const auto& tool : probe.tools) {
        json::Value item = json::Value::object_of();
        item.set("name", json::Value::string_of(tool.first));
        item.set("description", json::Value::string_of(tool.second));
        tools.array.push_back(std::move(item));
    }
    out.set("tools", std::move(tools));
    return out;
}

}  // namespace

void Studio::api_mcp(const http::Request& req, http::Response& res) {
    const std::string path = req.path;
    if (path == "/api/mcp" || path == "/api/mcp/") {
        if (req.method == "GET") {
            json::Value body = json::Value::object_of();
            body.set("servers", mcp_.to_json());
            body.set("registry", json::Value::string_of(mcp_.file()));
            // What a client such as Claude Desktop would need for this binary.
            json::Value client = json::Value::object_of();
            client.set("command", json::Value::string_of(options_.self));
            json::Value args = json::Value::array_of();
            args.array.push_back(json::Value::string_of("mcp"));
            client.set("args", std::move(args));
            client.set("protocol", json::Value::string_of(McpSession::kProtocolVersion));
            body.set("client", std::move(client));
            send_json(res, 200, body);
            return;
        }
        if (req.method == "POST") {
            json::Value body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception&) {
                send_error(res, 400, "expected a JSON body");
                return;
            }
            const json::Value* command = body.find("command");
            const json::Value* name = body.find("name");
            if (command == nullptr || !command->is_string() || command->str().empty()) {
                send_error(res, 400, "a server needs a command to run");
                return;
            }
            std::string error;
            const std::string label = name != nullptr && name->is_string() ? name->str() : std::string();
            if (!mcp_.add(label, command->str(), read_args(body), &error)) {
                send_error(res, 400, error);
                return;
            }
            json::Value out = json::Value::object_of();
            out.set("servers", mcp_.to_json());
            send_json(res, 200, out);
            return;
        }
        send_error(res, 405, "GET or POST");
        return;
    }

    const std::string prefix = "/api/mcp/";
    if (path.rfind(prefix, 0) != 0) {
        send_error(res, 404, "no such MCP endpoint");
        return;
    }
    std::string rest = path.substr(prefix.size());
    while (!rest.empty() && rest.back() == '/') rest.pop_back();
    std::string id = rest;
    std::string action;
    if (const std::size_t slash = rest.find('/'); slash != std::string::npos) {
        id = rest.substr(0, slash);
        action = rest.substr(slash + 1);
    }

    const McpServer* server = mcp_.find(id);
    if (server == nullptr) {
        send_error(res, 404, "no such server");
        return;
    }

    if (action == "probe") {
        if (req.method != "POST") {
            send_error(res, 405, "POST");
            return;
        }
        std::vector<std::string> argv;
        argv.push_back(server->command);
        argv.insert(argv.end(), server->args.begin(), server->args.end());
        const McpProbe probe = probe_mcp_server(argv);
        json::Value out = probe_json(probe);
        out.set("id", json::Value::string_of(server->id));
        send_json(res, 200, out);
        return;
    }

    if (action.empty()) {
        if (req.method != "DELETE") {
            send_error(res, 405, "DELETE");
            return;
        }
        if (server->builtin) {
            send_error(res, 400, "the built-in server cannot be removed");
            return;
        }
        if (!mcp_.remove(id)) {
            send_error(res, 500, "could not update the registry");
            return;
        }
        json::Value out = json::Value::object_of();
        out.set("servers", mcp_.to_json());
        send_json(res, 200, out);
        return;
    }

    send_error(res, 404, "no such action");
}

}  // namespace vic
