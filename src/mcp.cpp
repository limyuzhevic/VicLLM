#include "mcp.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>

#include "convert.hpp"
#include "model.hpp"
#include "plat.hpp"
#include "tokenizer.hpp"
#include "vic.hpp"

namespace fs = std::filesystem;
using vic::json::Value;

namespace vic {
namespace {

std::string get_env(const char* name) {
    const char* value = std::getenv(name);
    return value == nullptr ? std::string() : std::string(value);
}

Value error_response(const Value* id, int code, const std::string& message) {
    Value res = Value::object_of();
    res.set("jsonrpc", Value::string_of("2.0"));
    if (id != nullptr) res.set("id", *id);
    else res.set("id", Value::null());
    Value error = Value::object_of();
    error.set("code", Value::number_of(code));
    error.set("message", Value::string_of(message));
    res.set("error", std::move(error));
    return res;
}

Value ok_response(const Value* id, Value result) {
    Value res = Value::object_of();
    res.set("jsonrpc", Value::string_of("2.0"));
    if (id != nullptr) res.set("id", *id);
    else res.set("id", Value::null());
    res.set("result", std::move(result));
    return res;
}

Value text_content(const std::string& text, bool is_error) {
    Value result = Value::object_of();
    Value content = Value::array_of();
    Value item = Value::object_of();
    item.set("type", Value::string_of("text"));
    item.set("text", Value::string_of(text));
    content.array.push_back(std::move(item));
    result.set("content", std::move(content));
    result.set("isError", Value::boolean_of(is_error));
    return result;
}

Value schema_object() {
    Value schema = Value::object_of();
    schema.set("type", Value::string_of("object"));
    schema.set("properties", Value::object_of());
    schema.set("required", Value::array_of());
    return schema;
}

Value schema_string(const std::string& description) {
    Value prop = Value::object_of();
    prop.set("type", Value::string_of("string"));
    prop.set("description", Value::string_of(description));
    return prop;
}

Value schema_number(const std::string& description) {
    Value prop = Value::object_of();
    prop.set("type", Value::string_of("number"));
    prop.set("description", Value::string_of(description));
    return prop;
}

std::string arg_string(const Value& args, const char* name, const std::string& fallback = {}) {
    const Value* value = args.find(name);
    return value == nullptr || !value->is_string() ? fallback : value->str();
}

double arg_number(const Value& args, const char* name, double fallback) {
    const Value* value = args.find(name);
    return value == nullptr || !value->is_number() ? fallback : value->number;
}

}  // namespace

const char* const McpSession::kProtocolVersion = "2025-06-18";

McpSession::McpSession(McpOptions options) : options_(std::move(options)) {}

McpSession::~McpSession() = default;

std::string McpSession::home() const {
    if (!options_.home.empty()) return options_.home;
    const std::string configured = get_env("VIC_STUDIO_HOME");
    if (!configured.empty()) return configured;
    const std::string user = get_env("HOME");
    return (user.empty() ? std::string(".") : user) + "/.vic/studio";
}

std::string McpSession::models_dir() const {
    return options_.models_dir.empty() ? std::string("models") : options_.models_dir;
}

std::string McpSession::handle(const std::string& line) {
    Value request;
    try {
        request = json::parse(line);
    } catch (const std::exception& e) {
        return json::dump(error_response(nullptr, -32700, std::string("parse error: ") + e.what()));
    }
    if (!request.is_object()) return json::dump(error_response(nullptr, -32600, "request must be an object"));

    const Value* id = request.find("id");
    const std::string method = request.find("method") == nullptr ? std::string() : request.find("method")->str_or();
    const Value* params = request.find("params");

    if (method.empty()) {
        if (id == nullptr) return {};  // a response to something we never send: ignore
        return json::dump(error_response(id, -32600, "missing method"));
    }
    // Notifications carry no id and are never answered.
    const bool notification = id == nullptr;

    if (method == "initialize") {
        const std::string requested = params == nullptr ? std::string() : arg_string(*params, "protocolVersion");
        // Answer with the version this server implements; clients fall back to
        // the intersection and every released client knows this one.
        if (!requested.empty()) protocol_ = kProtocolVersion;
        Value result = Value::object_of();
        result.set("protocolVersion", Value::string_of(protocol_));
        Value capabilities = Value::object_of();
        Value tools = Value::object_of();
        tools.set("listChanged", Value::boolean_of(false));
        capabilities.set("tools", std::move(tools));
        result.set("capabilities", std::move(capabilities));
        Value info = Value::object_of();
        info.set("name", Value::string_of("vic"));
        info.set("title", Value::string_of("VicLLM"));
        info.set("version", Value::string_of(VIC_VERSION));
        result.set("serverInfo", std::move(info));
        Value instructions = Value::string_of(
            "VicLLM runs models on this machine. vic_models lists what is installed, vic_chat answers a prompt "
            "with a local .vic model, vic_convert turns a Hugging Face folder or a .gguf file into one.");
        result.set("instructions", std::move(instructions));
        if (notification) return {};
        return json::dump(ok_response(id, std::move(result)));
    }
    if (method == "notifications/initialized" || method == "initialized" || method == "notifications/cancelled") {
        return {};
    }
    if (method == "ping") {
        if (notification) return {};
        return json::dump(ok_response(id, Value::object_of()));
    }
    if (method == "tools/list") {
        if (notification) return {};
        Value result = Value::object_of();
        result.set("tools", tools_list());
        return json::dump(ok_response(id, std::move(result)));
    }
    if (method == "tools/call") {
        if (notification) return {};
        const std::string name = params == nullptr ? std::string() : arg_string(*params, "name");
        const Value* arguments = params == nullptr ? nullptr : params->find("arguments");
        if (name.empty()) return json::dump(error_response(id, -32602, "tools/call needs a name"));
        const Value empty = Value::object_of();
        try {
            return json::dump(ok_response(id, call_tool(name, arguments != nullptr ? *arguments : empty)));
        } catch (const std::exception& e) {
            return json::dump(ok_response(id, text_content(e.what(), true)));
        }
    }
    if (notification) return {};
    return json::dump(error_response(id, -32601, "unknown method '" + method + "'"));
}

Value McpSession::tools_list() const {
    Value tools = Value::array_of();

    auto add = [&tools](const std::string& name, const std::string& title, const std::string& description,
                        Value schema) {
        Value tool = Value::object_of();
        tool.set("name", Value::string_of(name));
        tool.set("title", Value::string_of(title));
        tool.set("description", Value::string_of(description));
        tool.set("inputSchema", std::move(schema));
        tools.array.push_back(std::move(tool));
    };

    add("vic_version", "VicLLM version",
        "Report the VicLLM build, where the studio keeps its state and which model is active.", schema_object());

    {
        Value schema = schema_object();
        schema.find_mut("properties")->set("dir", schema_string("Directory to scan for .vic files. Defaults to the studio's models directory."));
        add("vic_models", "Installed models",
            "List the .vic models installed on this machine: name, quantisation, size and path.", std::move(schema));
    }
    {
        Value schema = schema_object();
        Value props = Value::object_of();
        props.set("prompt", schema_string("The user message to answer."));
        props.set("model", schema_string("Registry id, model name or a path to a .vic file. Defaults to the active model."));
        props.set("system", schema_string("Optional system prompt."));
        props.set("max_tokens", schema_number("Tokens to generate. Default 128."));
        props.set("temperature", schema_number("Sampling temperature. Default 0.7."));
        schema.set("properties", std::move(props));
        schema.find_mut("required")->array.push_back(Value::string_of("prompt"));
        add("vic_chat", "Chat with a local model",
            "Answer a prompt with a model loaded from this machine's disk. Generation happens locally; nothing leaves the box.",
            std::move(schema));
    }
    {
        Value schema = schema_object();
        Value props = Value::object_of();
        props.set("source", schema_string("A Hugging Face folder, a single .gguf, or a .bin/.pt/.pth checkpoint."));
        props.set("output", schema_string("Where to write the .vic file. Defaults to the models directory."));
        props.set("quant", schema_string("Weight scheme: q4 or q8. Default q8."));
        schema.set("properties", std::move(props));
        schema.find_mut("required")->array.push_back(Value::string_of("source"));
        add("vic_convert", "Convert a checkpoint",
            "Convert a downloaded checkpoint into a .vic container this build can run. Runs locally and writes only to the output path.",
            std::move(schema));
    }
    return tools;
}

Value McpSession::call_tool(const std::string& name, const Value& args) {
    if (name == "vic_version") return text_content(tool_version(args), false);
    if (name == "vic_models") return text_content(tool_models(args), false);
    if (name == "vic_chat") return text_content(tool_chat(args), false);
    if (name == "vic_convert") return text_content(tool_convert(args), false);
    throw VicError("unknown tool '" + name + "'");
}

std::string McpSession::tool_version(const Value&) {
    std::ostringstream out;
    out << "VicLLM " << VIC_VERSION << " (" << VIC_ARCH << ")\n";
    out << "studio home : " << home() << "\n";
    out << "models dir  : " << models_dir() << "\n";
    const std::string active = resolve_model("");
    out << "active model: " << (active.empty() ? std::string("none") : active) << "\n";
    out << "tools       : vic_version, vic_models, vic_chat, vic_convert\n";
    return out.str();
}

std::string McpSession::tool_models(const Value& args) {
    const std::string dir = arg_string(args, "dir", models_dir());
    std::vector<std::string> lines;
    std::vector<std::string> seen;

    const std::string registry = home() + "/models.json";
    std::error_code ec;
    if (fs::exists(registry, ec)) {
        try {
            std::ifstream in(registry);
            std::ostringstream ss;
            ss << in.rdbuf();
            const Value doc = json::parse(ss.str());
            const Value* models = doc.find("models");
            if (models != nullptr && models->is_array()) {
                for (const Value& entry : models->array) {
                    const std::string path = entry.find("path") == nullptr ? std::string() : entry.find("path")->str_or();
                    const std::string name = entry.find("name") == nullptr ? std::string() : entry.find("name")->str_or();
                    if (path.empty()) continue;
                    seen.push_back(path);
                    const bool present = fs::exists(path, ec) && fs::is_regular_file(path, ec);
                    const std::uint64_t bytes = present ? static_cast<std::uint64_t>(fs::file_size(path, ec)) : 0;
                    lines.push_back(name + "  " + (present ? human_bytes(bytes) : std::string("missing")) + "  " + path);
                }
            }
        } catch (const std::exception&) {
            // A corrupt registry is not a reason to fail the tool; the scan below still works.
        }
    }

    if (fs::is_directory(dir, ec)) {
        for (const auto& item : fs::directory_iterator(dir, ec)) {
            if (!item.is_regular_file(ec)) continue;
            const std::string path = item.path().string();
            if (item.path().extension() != ".vic") continue;
            if (std::find(seen.begin(), seen.end(), path) != seen.end()) continue;
            const std::uint64_t bytes = static_cast<std::uint64_t>(fs::file_size(item.path(), ec));
            lines.push_back(item.path().filename().string() + "  " + human_bytes(bytes) + "  " + path);
        }
    }

    if (lines.empty()) {
        return "No .vic models found. Convert one with vic_convert or `vic convert`.\nScanned: " + dir + " and " +
               registry;
    }
    std::ostringstream out;
    out << lines.size() << " model" << (lines.size() == 1 ? "" : "s") << " on this machine:\n";
    for (const std::string& line : lines) out << "  " << line << "\n";
    return out.str();
}

std::string McpSession::resolve_model(const std::string& wanted) const {
    std::error_code ec;
    if (!wanted.empty()) {
        if (fs::exists(wanted, ec)) return wanted;
        // Registry id or name.
        try {
            std::ifstream in(home() + "/models.json");
            std::ostringstream ss;
            ss << in.rdbuf();
            const Value doc = json::parse(ss.str());
            const Value* models = doc.find("models");
            if (models != nullptr && models->is_array()) {
                for (const Value& entry : models->array) {
                    const std::string id = entry.find("id") == nullptr ? std::string() : entry.find("id")->str_or();
                    const std::string name = entry.find("name") == nullptr ? std::string() : entry.find("name")->str_or();
                    const std::string path = entry.find("path") == nullptr ? std::string() : entry.find("path")->str_or();
                    if ((id == wanted || name == wanted) && fs::exists(path, ec)) return path;
                }
            }
        } catch (const std::exception&) {
        }
        return {};
    }
    // Nothing asked for: the model the studio last ran.
    try {
        std::ifstream in(home() + "/active.json");
        std::ostringstream ss;
        ss << in.rdbuf();
        const Value doc = json::parse(ss.str());
        const std::string id = doc.find("model") == nullptr ? std::string() : doc.find("model")->str_or();
        if (!id.empty()) return resolve_model(id);
    } catch (const std::exception&) {
    }
    return {};
}

void McpSession::ensure_model(const std::string& path) {
    if (model_ != nullptr && model_path_ == path) return;
    model_.reset();
    tokenizer_.reset();
    model_path_.clear();
    OpenOptions options;
    options.require_dot_vic = true;
    model_ = VicModel::open(path, options);
    tokenizer_ = std::make_unique<Tokenizer>(Tokenizer::from_header(model_->header()));
    model_path_ = path;
}

std::string McpSession::tool_chat(const Value& args) {
    const std::string prompt = arg_string(args, "prompt");
    if (prompt.empty()) throw VicError("vic_chat needs a prompt");
    const std::string path = resolve_model(arg_string(args, "model"));
    if (path.empty()) {
        throw VicError("no model: pass `model` (a path or a registry name) or load one in the studio first");
    }
    ensure_model(path);

    std::string text = prompt;
    const Value* tokenizer_section = model_->header().find("tokenizer");
    const Value* template_section = tokenizer_section == nullptr ? nullptr : tokenizer_section->find("chat_template");
    const bool chatml = template_section != nullptr && template_section->str_or("").find("im_start") != std::string::npos;
    const std::string system = arg_string(args, "system");
    if (chatml) {
        std::string wrapped = "<|im_start|>system\n" + system + "<|im_end|>\n";
        wrapped += "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
        if (system.empty()) wrapped.erase(0, wrapped.find("<|im_start|>user"));
        text = std::move(wrapped);
    } else if (!system.empty()) {
        text = system + "\n\n" + prompt;
    }

    const std::vector<std::int32_t> ids = tokenizer_->encode(text);
    if (ids.empty()) throw VicError("prompt tokenised to nothing");

    SampleOptions sample;
    sample.max_new_tokens = static_cast<int>(arg_number(args, "max_tokens", 128));
    if (sample.max_new_tokens <= 0) sample.max_new_tokens = 1;
    if (sample.max_new_tokens > 2048) sample.max_new_tokens = 2048;
    sample.temperature = static_cast<float>(arg_number(args, "temperature", 0.7));

    KvOptions kv;
    kv.bits = 8;
    kv.group = 32;
    LlamaRuntime runtime(model_.get(), 2048, kv);

    std::string output;
    auto on_token = [&](std::int32_t id, const std::string&) {
        if (tokenizer_->is_special(id)) return true;
        output += tokenizer_->decode_token(id);
        return true;
    };
    GenerationStats stats;
    runtime.generate(ids, sample, on_token, &stats);

    std::ostringstream out;
    out << output;
    if (!output.empty() && output.back() != '\n') out << '\n';
    out.setf(std::ios::fixed);
    out.precision(1);
    out << "\n[" << fs::path(model_path_).filename().string() << " · " << stats.prompt_tokens << " prompt tokens · "
        << stats.generated_tokens << " generated · " << stats.tokens_per_second << " tok/s]";
    return out.str();
}

std::string McpSession::tool_convert(const Value& args) {
    const std::string source = arg_string(args, "source");
    if (source.empty()) throw VicError("vic_convert needs a source path");
    std::error_code ec;
    if (!fs::exists(source, ec)) throw VicError("no such path: " + source);

    std::string output = arg_string(args, "output");
    if (output.empty()) {
        std::string base = fs::path(source).filename().string();
        if (fs::is_directory(source, ec)) {
            if (base.empty()) base = "model";
        } else {
            base = fs::path(base).stem().string();
        }
        std::error_code mk;
        fs::create_directories(models_dir(), mk);
        output = (fs::path(models_dir()) / (base + ".vic")).string();
    }
    ConvertOptions options;
    options.quant = arg_string(args, "quant", "q8");
    options.verbose = false;
    const ConvertStats stats = convert_checkpoint(source, output, options);

    std::ostringstream out;
    out << "wrote " << output << "\n";
    out << stats.tensor_count << " tensors, " << human_bytes(stats.file_bytes) << " (from "
        << human_bytes(stats.fp16_bytes) << " fp16)\n";
    out << "add it with `vic ui` → Models → Add model, or call vic_chat with model=" << output;
    return out.str();
}

int run_mcp_stdio(const McpOptions& options) {
    std::ios::sync_with_stdio(false);
    McpSession session(options);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        std::string response;
        try {
            response = session.handle(line);
        } catch (const std::exception& e) {
            response = json::dump(error_response(nullptr, -32603, std::string("internal error: ") + e.what()));
        }
        if (response.empty()) continue;
        std::cout << response << '\n' << std::flush;
    }
    return 0;
}


// ---------------------------------------------------------------- registry

namespace {

std::string now_iso() {
    const std::time_t now = std::time(nullptr);
    std::tm tm{};
    plat::utc_time(now, &tm);
    char buffer[32];
    std::strftime(buffer, sizeof buffer, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return buffer;
}

std::string new_server_id() {
    static std::uint64_t counter = 0;
    const auto ticks = static_cast<std::uint64_t>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    std::ostringstream ss;
    ss << "m_" << std::hex << ((ticks ^ (++counter * 0x9e3779b97f4a7c15ull)) & 0xffffffffull);
    return ss.str();
}

Value read_json_or_empty(const std::string& path) {
    std::ifstream in(path);
    if (!in) return Value::object_of();
    std::ostringstream ss;
    ss << in.rdbuf();
    try {
        return json::parse(ss.str());
    } catch (const std::exception&) {
        return Value::object_of();
    }
}

void write_json_file(const std::string& path, const Value& value) {
    const fs::path target(path);
    if (target.has_parent_path()) fs::create_directories(target.parent_path());
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) throw VicError("cannot write " + path);
        out << json::dump(value, 2) << "\n";
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(path, ec);
        fs::rename(tmp, path, ec);
    }
}

}  // namespace

McpServerStore::McpServerStore(std::string file, std::string builtin_command)
    : file_(std::move(file)), builtin_command_(std::move(builtin_command)) {
    load();
    bool seeded = false;
    for (const McpServer& server : servers_) seeded = seeded || server.builtin;
    if (!seeded && !builtin_command_.empty()) {
        McpServer server;
        server.id = new_server_id();
        server.name = "Vic tools";
        server.command = builtin_command_;
        server.args = {"mcp"};
        server.added = now_iso();
        server.builtin = true;
        servers_.push_back(std::move(server));
        try {
            save();
        } catch (const std::exception&) {
            // The file is a convenience; the seeded entry still works this session.
        }
    }
}

void McpServerStore::load() {
    servers_.clear();
    const Value doc = read_json_or_empty(file_);
    const Value* list = doc.find("servers");
    if (list == nullptr || !list->is_array()) return;
    for (const Value& entry : list->array) {
        if (!entry.is_object()) continue;
        McpServer server;
        server.id = entry.find("id") == nullptr ? std::string() : entry.find("id")->str_or();
        server.name = entry.find("name") == nullptr ? std::string() : entry.find("name")->str_or();
        server.command = entry.find("command") == nullptr ? std::string() : entry.find("command")->str_or();
        server.added = entry.find("added") == nullptr ? std::string() : entry.find("added")->str_or();
        server.builtin = entry.find("builtin") != nullptr && entry.find("builtin")->bool_or();
        if (const Value* args = entry.find("args"); args != nullptr && args->is_array()) {
            for (const Value& arg : args->array) {
                if (arg.is_string()) server.args.push_back(arg.str());
            }
        }
        if (server.id.empty() || server.command.empty()) continue;
        servers_.push_back(std::move(server));
    }
}

void McpServerStore::save() const {
    Value doc = Value::object_of();
    Value list = Value::array_of();
    for (const McpServer& server : servers_) {
        Value entry = Value::object_of();
        entry.set("id", Value::string_of(server.id));
        entry.set("name", Value::string_of(server.name));
        entry.set("command", Value::string_of(server.command));
        Value args = Value::array_of();
        for (const std::string& arg : server.args) args.array.push_back(Value::string_of(arg));
        entry.set("args", std::move(args));
        entry.set("added", Value::string_of(server.added));
        entry.set("builtin", Value::boolean_of(server.builtin));
        list.array.push_back(std::move(entry));
    }
    doc.set("servers", std::move(list));
    write_json_file(file_, doc);
}

const McpServer* McpServerStore::find(const std::string& id) const {
    for (const McpServer& server : servers_) {
        if (server.id == id) return &server;
    }
    return nullptr;
}

bool McpServerStore::add(const std::string& name, const std::string& command,
                         const std::vector<std::string>& args, std::string* error) {
    if (command.empty()) {
        if (error != nullptr) *error = "a server needs a command to run";
        return false;
    }
    McpServer server;
    server.id = new_server_id();
    server.name = name.empty() ? command : name;
    server.command = command;
    server.args = args;
    server.added = now_iso();
    servers_.push_back(std::move(server));
    try {
        save();
    } catch (const std::exception& e) {
        servers_.pop_back();
        if (error != nullptr) *error = e.what();
        return false;
    }
    return true;
}

bool McpServerStore::remove(const std::string& id) {
    for (auto it = servers_.begin(); it != servers_.end(); ++it) {
        if (it->id != id) continue;
        if (it->builtin) return false;  // this binary's own server stays
        McpServer removed = *it;
        servers_.erase(it);
        try {
            save();
        } catch (const std::exception&) {
            servers_.push_back(std::move(removed));
            return false;
        }
        return true;
    }
    return false;
}

Value McpServerStore::to_json() const {
    Value list = Value::array_of();
    for (const McpServer& server : servers_) {
        Value entry = Value::object_of();
        entry.set("id", Value::string_of(server.id));
        entry.set("name", Value::string_of(server.name));
        entry.set("command", Value::string_of(server.command));
        Value args = Value::array_of();
        for (const std::string& arg : server.args) args.array.push_back(Value::string_of(arg));
        entry.set("args", std::move(args));
        entry.set("added", Value::string_of(server.added));
        entry.set("builtin", Value::boolean_of(server.builtin));
        list.array.push_back(std::move(entry));
    }
    return list;
}

McpProbe probe_mcp_server(const std::vector<std::string>& argv, int timeout_ms) {
    McpProbe probe;
    if (argv.empty()) {
        probe.error = "no command to run";
        return probe;
    }
    std::string input =
        "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"" +
        std::string(McpSession::kProtocolVersion) +
        "\",\"capabilities\":{},\"clientInfo\":{\"name\":\"vic-studio\",\"version\":\"" + std::string(VIC_VERSION) +
        "\"}}}\n";
    input += "{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}\n";
    input += "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}\n";

    const auto started = std::chrono::steady_clock::now();
    const plat::ProcResult run = plat::run_process_input(argv, input, true, timeout_ms);
    probe.elapsed_ms = static_cast<int>(std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count());
    if (run.status == -1) {
        probe.error = run.err.empty() ? "the server did not start" : run.err;
        return probe;
    }
    if (run.out.empty()) {
        probe.error = run.status == 127 ? "command not found: " + argv.front()
                                        : "no response on stdout (exit " + std::to_string(run.status) + ")";
        return probe;
    }

    bool got_init = false;
    bool got_tools = false;
    std::istringstream lines(run.out);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty()) continue;
        Value message;
        try {
            message = json::parse(line);
        } catch (const std::exception&) {
            continue;  // servers may print banners; ignore what is not JSON-RPC
        }
        const Value* id = message.find("id");
        const double request_id = id != nullptr && id->is_number() ? id->number : -1;
        if (const Value* error = message.find("error"); error != nullptr) {
            const std::string text = error->find("message") == nullptr ? "error" : error->find("message")->str_or();
            probe.error = text;
            return probe;
        }
        const Value* result = message.find("result");
        if (result == nullptr) continue;
        if (request_id == 1) {
            got_init = true;
            probe.protocol = result->find("protocolVersion") == nullptr ? std::string()
                                                                        : result->find("protocolVersion")->str_or();
            if (const Value* info = result->find("serverInfo"); info != nullptr) {
                probe.server_name = info->find("name") == nullptr ? std::string() : info->find("name")->str_or();
                probe.server_version = info->find("version") == nullptr ? std::string() : info->find("version")->str_or();
            }
        } else if (request_id == 2) {
            got_tools = true;
            if (const Value* tools = result->find("tools"); tools != nullptr && tools->is_array()) {
                for (const Value& tool : tools->array) {
                    const std::string name = tool.find("name") == nullptr ? std::string() : tool.find("name")->str_or();
                    const std::string description =
                        tool.find("description") == nullptr ? std::string() : tool.find("description")->str_or();
                    if (!name.empty()) probe.tools.emplace_back(name, description);
                }
            }
        }
    }
    if (!got_init) {
        probe.error = "the server did not answer initialize";
        return probe;
    }
    if (!got_tools) {
        probe.error = "the server did not answer tools/list";
        return probe;
    }
    probe.ok = true;
    return probe;
}

}  // namespace vic
