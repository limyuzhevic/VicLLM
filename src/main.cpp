// vic - the VicLLM command line tool.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "ax/ax.hpp"
#include "ax/devices.hpp"
#include "box/box.hpp"
#include "convert.hpp"
#include "studio.hpp"
#include "json.hpp"
#include "mcp.hpp"
#include "model.hpp"
#include "plat.hpp"
#include "tokenizer.hpp"
#include "vic.hpp"

namespace {

using namespace vic;

const std::set<std::string> kBoolFlags = {"tensors", "json",    "deep",  "chat",     "stats",
                                          "quiet",   "stream",  "sign",  "ids",      "verbose",
                                          "help",    "no-crc",  "raw",   "no-fused", "require-signed", "bench",
                                          "open", "no-autoload", "keep", "no-seccomp"};

struct Args {
    std::vector<std::string> positional;
    std::map<std::string, std::string> values;
    std::set<std::string> flags;

    bool has(const std::string& name) const { return flags.count(name) != 0; }
    std::string get(const std::string& name, const std::string& fallback = {}) const {
        auto it = values.find(name);
        return it == values.end() ? fallback : it->second;
    }
    long long get_int(const std::string& name, long long fallback) const {
        auto it = values.find(name);
        if (it == values.end()) return fallback;
        return std::strtoll(it->second.c_str(), nullptr, 10);
    }
    double get_double(const std::string& name, double fallback) const {
        auto it = values.find(name);
        if (it == values.end()) return fallback;
        return std::strtod(it->second.c_str(), nullptr);
    }
};

Args parse_args(int argc, char** argv, int start) {
    static const std::set<std::string> kRepeatable = {"env"};
    Args args;
    for (int i = start; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--") {  // everything after it belongs to the command
            for (++i; i < argc; ++i) args.positional.emplace_back(argv[i]);
            break;
        }
        if (arg.rfind("--", 0) == 0) {
            const std::string name = arg.substr(2);
            if (kBoolFlags.count(name) != 0) {
                args.flags.insert(name);
                continue;
            }
            if (i + 1 >= argc) throw VicError("missing value for --" + name);
            std::string& slot = args.values[name];
            const std::string value = argv[++i];
            if (kRepeatable.count(name) != 0 && !slot.empty()) {
                slot += "," + value;
            } else {
                slot = value;
            }
        } else if (!arg.empty() && arg[0] == '-' && arg.size() > 1) {
            if (i + 1 >= argc) throw VicError("missing value for " + arg);
            args.values[arg.substr(1)] = argv[++i];
        } else {
            args.positional.push_back(arg);
        }
    }
    return args;
}

void usage() {
    std::cout <<
        "VicLLM " VIC_VERSION " - a compact model container and runtime (.vic)\n"
        "\n"
        "usage: vic <command> [options]\n"
        "\n"
        "commands:\n"
        "  info     FILE              Show model metadata and size breakdown\n"
        "  verify   FILE [--deep]     Check header digest, CRCs, signature\n"
        "  tokenize FILE --text TEXT  Show token ids for a string\n"
        "  run      FILE --prompt T   Generate text with the .vic runtime\n"
        "  bench    FILE              Measure prefill/decode speed\n"
        "  convert  DIR -o OUT.vic    Convert a Hugging Face safetensors model\n"
        "  demo     -o OUT.vic        Write a tiny random model for smoke tests\n"
        "  compare  A.vic B.vic       Compare logits / greedy output of two models\n"
        "  compress FILE [--to S] [-o OUT]  Lossless codec costs; re-encode with --to bf16|bf16x|df11\n"
        "  perplex  FILE --file TEXT  Score text: loss and perplexity\n"
        "  logits   FILE --prompt T   Top-k next-token logits (debug/validation)\n"
        "  ax [FILE]                  Vic-AX capabilities; with FILE, cross-tier accuracy/speed\n"
        "  kv       FILE              KV-cache quantisation study (f32/f16/q8/q4, groups)\n"
        "  ui                         Start Vic Studio, the local UI (see docs/UI.md)\n"
        "  box SUBCOMMAND             Container engine for agent sandboxes (see docs/BOX.md)\n"
        "  mcp                        Serve this machine's models over MCP on stdio (see docs/MCP.md)\n"
        "\n"
        "global options:\n"
        "  --isa NAME                force kernel tier: scalar|avx2|avx512|vnni|neon|auto\n"
        "  --precision NAME          int8|fp32|auto (int8 = W8A8 decode)\n"
        "  --threads N               worker threads (default: physical cores)\n"
        "  --npu NAME                use a validated NPU backend (cpu-vector, cpu-reference, plugin)\n"
        "  --device NAME             offload fp32 matmuls: auto|cpu|blas|cuda|rocm|metal|vulkan|opencl|hexagon\n"
        "  --kv-quant f32|f16|q8|q4  KV-cache precision (default f32)\n"
        "  --kv-group N              KV group size for q8/q4 (default 32)\n"
        "  --key K / --key-env VAR   signing key (default $VIC_SIGNING_KEY)\n"
        "  --require-signed          refuse unsigned .vic files\n"
        "  --no-crc                  skip per-tensor CRC (faster load)\n"
        "  --cache-mb N              weight cache budget in MiB, 0 = 256 (or the model)\n"
        "\n"
        "ui options:\n"
        "  --port N                  port to listen on (default 12000)\n"
        "  --host ADDR               bind address (default 127.0.0.1; 0.0.0.0 to share on a LAN)\n"
        "  --home DIR                where models.json and chats live (default ~/.vic/studio)\n"
        "  --models DIR              folder for converted .vic files (default models)\n"
        "  --quant S                 converter weight scheme: q8|q4|f16|bf16|bf16x|df11\n"
        "  --ctx N                   context window (default: the model's maximum)\n"
        "  --no-autoload             do not reload the model that ran last time\n"
        "  --open                    open the UI in the default browser\n"
        "\n"
        "box subcommands:\n"
        "  box run IMAGE [CMD...]     run a container from an image\n"
        "  box build DIR -t TAG       build an image from DIR/CONTAINERFILE\n"
        "  box import NAME DIR        register a rootfs directory as an image\n"
        "  box images | rmi NAME      list or remove images\n"
        "  box ps | rm ID            list or remove container records\n"
        "box options:\n"
        "  --memory-mb N              memory limit (default 512)\n"
        "  --cpus F                   cpu limit, cores (default 1.0)\n"
        "  --pids N                   process limit (default 256)\n"
        "  --rw-mb N                  writable layer size in MB (default 256)\n"
        "  --fs-mb N                  RLIMIT_FSIZE per file, 0 = off (default 0)\n"
        "  --net host|none            network namespace (default host)\n"
        "  --workdir DIR              working directory inside the container\n"
        "  --env K=V[,...]            environment, repeatable\n"
        "  --hostname NAME            container hostname (default vic-box)\n"
        "  --timeout S                kill the container after S seconds\n"
        "  --no-seccomp               do not install the syscall filter\n"
        "  --keep                     keep the container directory for debugging\n"
        "  -t TAG, -f FILE            build: image tag and CONTAINERFILE\n"
        "\n"
        "run options:\n"
        "  -n N            tokens to generate (default 64)\n"
        "  --temp F        sampling temperature, 0 = greedy (default 0.8)\n"
        "  --top-k N       top-k cutoff (default 40)\n"
        "  --top-p F       nucleus cutoff (default 0.95)\n"
        "  --rep F         repetition penalty (default 1.0)\n"
        "  --seed N        sampling seed (default 1234)\n"
        "  --ctx N         context window in tokens (default 2048)\n"
        "  --cache-mb N    weight cache budget in MiB (default 256)\n"
        "  --no-fused      disable fused quantised decode kernels\n"
        "  --chat          wrap the prompt in the model's ChatML template\n"
        "  --system TEXT   system message used by --chat\n"
        "  --stream        print tokens as they are produced\n"
        "  --stats         print timing to stderr\n"
        "\n"
        "bench options:\n"
        "  -n N            generated tokens (default 64)\n"
        "  --prompt-len N  repeat the prompt to N tokens (prefill sizing)\n"
        "  --runs N        repetitions, best pass reported (default 3)\n"
        "  --json          one-line JSON with throughput, KV bytes and peak RSS\n"
        "\n"
        "kv options:\n"
        "  --prompt-len N  prompt length (default 128)\n"
        "  --modes LIST    f32,f16,q8,q4 (default all)\n"
        "  --groups LIST   KV group sizes for q8/q4 (default 16,32,64)\n"
        "\n"
        "convert options:\n"
        "  --quant q4|q8|f16   matrix scheme (default q8; q4 is ~3x smaller but lossier on small models)\n"
        "  --embed-quant q4|q8|f16  embedding scheme (default q8)\n"
        "  --group N           quantisation group size (default 32)\n"
        "\n"
        "demo options:\n"
        "  -o OUT.vic          output path\n"
        "  --scheme q4|q8|f16|f32  weight scheme for every matrix (default q4)\n"
        "  --experts N         build a sparse MoE (mixtral layout) with N experts\n"
        "  --experts-per-tok N top-k routing (default 2)\n"
        "  --name NAME         model name stored in the header\n"
        "  --sign              sign with $VIC_SIGNING_KEY\n"
        "\n"
        "security: the runtime only executes files with the .vic suffix.\n";
}

std::optional<std::string> signing_key(const Args& args) {
    if (args.values.count("key") != 0) return args.get("key");
    if (args.values.count("key-env") != 0) {
        const char* v = std::getenv(args.get("key-env").c_str());
        if (v == nullptr) throw VicError("environment variable " + args.get("key-env") + " is not set");
        return std::string(v);
    }
    if (const char* v = std::getenv("VIC_SIGNING_KEY"); v != nullptr && *v != '\0') return std::string(v);
    return std::nullopt;
}

OpenOptions open_options(const Args& args) {
    OpenOptions opts;
    opts.require_dot_vic = true;
    opts.verify_crc = !args.has("no-crc");
    const long long cache_mb = args.get_int("cache-mb", 0);
    opts.cache_bytes = cache_mb > 0 ? static_cast<std::uint64_t>(cache_mb) << 20 : 0;
    opts.fused_gemv = !args.has("no-fused");
    static std::string key_storage;
    if (auto key = signing_key(args)) {
        key_storage = *key;
        opts.sign_key = &key_storage;
    }
    opts.require_signed = args.has("require-signed");
    return opts;
}

// --kv-quant f32|f16|q8|q4 plus --kv-group N
KvOptions kv_options(const Args& args) {
    KvOptions kv;
    const std::string mode = args.get("kv-quant", "f32");
    if (mode == "f32" || mode == "32") kv.bits = 32;
    else if (mode == "f16" || mode == "16") kv.bits = 16;
    else if (mode == "q8" || mode == "8" || mode == "int8") kv.bits = 8;
    else if (mode == "q4" || mode == "4" || mode == "int4") kv.bits = 4;
    else throw VicError("unknown --kv-quant '" + mode + "' (use f32, f16, q8 or q4)");
    kv.group = static_cast<int>(args.get_int("kv-group", 32));
    return kv;
}

// Repeats the prompt token ids until at least `want` tokens, then truncates.
std::vector<std::int32_t> build_ids(const Tokenizer& tokenizer, const std::string& prompt, long long want) {
    std::vector<std::int32_t> ids = tokenizer.encode(prompt);
    if (ids.empty()) throw VicError("prompt tokenised to nothing");
    if (want <= 0 || static_cast<long long>(ids.size()) >= want) {
        if (want > 0) ids.resize(static_cast<std::size_t>(want));
        return ids;
    }
    const std::vector<std::int32_t> seed = ids;
    while (static_cast<long long>(ids.size()) < want) {
        ids.insert(ids.end(), seed.begin(), seed.end());
    }
    ids.resize(static_cast<std::size_t>(want));
    return ids;
}

std::uint64_t peak_rss_bytes() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            const std::size_t kb = std::strtoull(line.c_str() + 6, nullptr, 10);
            return static_cast<std::uint64_t>(kb) * 1024;
        }
    }
    return 0;
}

std::string fmt_count(std::uint64_t n) {
    if (n >= 1000000000ull) return std::to_string(n / 1000000000ull) + "." + std::to_string((n / 100000000ull) % 10) + "B";
    if (n >= 1000000ull) return std::to_string(n / 1000000ull) + "." + std::to_string((n / 100000ull) % 10) + "M";
    if (n >= 1000ull) return std::to_string(n / 1000ull) + "." + std::to_string((n / 100ull) % 10) + "k";
    return std::to_string(n);
}

void print_summary(const std::unique_ptr<VicModel>& model) {
    const json::Value& h = model->header();
    const json::Value* cfg = h.find("config");
    const json::Value* tok = h.find("tokenizer");
    const json::Value* quant = h.find("quant");
    const json::Value* stats = h.find("stats");
    const json::Value* integrity = h.find("integrity");
    const json::Value* demo = h.find("demo");

    auto num = [](const json::Value* v, const char* key, double fallback) {
        if (v == nullptr) return fallback;
        const json::Value* f = v->find(key);
        return (f != nullptr && f->is_number()) ? f->number : fallback;
    };

    std::cout << "model      : " << (h.find("name") != nullptr ? h.find("name")->str_or("-") : "-") << "\n";
    std::cout << "container  : .vic v1 (runtime ABI " << num(h.find("runtime"), "min_abi", 1) << ")\n";
    std::cout << "arch       : " << (h.find("arch") != nullptr ? h.find("arch")->str_or("?") : "?");
    if (cfg != nullptr) {
        std::cout << " (" << int(num(cfg, "num_hidden_layers", 0)) << " layers, "
                  << int(num(cfg, "hidden_size", 0)) << " hidden, "
                  << int(num(cfg, "num_attention_heads", 0)) << "/" << int(num(cfg, "num_key_value_heads", 0))
                  << " heads, " << int(num(cfg, "intermediate_size", 0)) << " ffn, "
                  << int(num(cfg, "vocab_size", 0)) << " vocab, ctx " << int(num(cfg, "max_position_embeddings", 0))
                  << ")";
    }
    std::cout << "\n";
    std::cout << "tokenizer  : " << (tok != nullptr ? tok->find("kind")->str_or("bytes") : "bytes");
    if (tok != nullptr) {
        std::cout << " (" << int(num(tok, "vocab_size", 0)) << " tokens";
        const json::Value* eos = tok->find("eos_token_ids");
        if (eos != nullptr && eos->is_array() && !eos->array.empty()) {
            std::cout << ", eos=";
            for (std::size_t i = 0; i < eos->array.size(); ++i) {
                std::cout << (i ? "," : "") << int(eos->array[i].number);
            }
        }
        std::cout << ")";
    }
    std::cout << "\n";
    // Say which RoPE variant the runtime will build, including the scaled ones,
    // so nobody has to guess whether yarn was applied or approximated.
    if (cfg != nullptr) {
        ModelConfig model_cfg = config_from_header(h);
        const RopeTable rope = build_rope_table(model_cfg, 1);
        const std::string& kind = model_cfg.features.rope_type;
        std::cout << "rope       : " << (kind == "none" ? "plain" : kind);
        if (!rope.description.empty()) std::cout << " (" << rope.description << ")";
        std::cout << ", theta " << model_cfg.rope_theta << "\n";
    }
    std::cout << "quant      : " << (quant != nullptr ? quant->find("scheme")->str_or("mixed") : "unknown");
    if (quant != nullptr) {
        const json::Value* counts = quant->find("tensor_counts");
        if (counts != nullptr) {
            std::cout << "  [";
            bool first = true;
            for (const auto& kv : counts->object) {
                std::cout << (first ? "" : ", ") << kv.first << " x" << int(kv.second.number);
                first = false;
            }
            std::cout << "]";
        }
    }
    std::cout << "\n";
    std::cout << "params     : " << fmt_count(model->param_count()) << "\n";
    std::cout << "file size  : " << human_bytes(model->file_size()) << "\n";
    if (stats != nullptr && stats->find("compression_vs_fp16") != nullptr) {
        std::cout << "vs fp16    : " << std::fixed << std::setprecision(2)
                  << stats->find("compression_vs_fp16")->num_or(0) << "x smaller ("
                  << stats->find("bits_per_weight")->num_or(0) << " bits/weight)\n";
    }
    std::cout << "tensors    : " << model->tensors().size();
    {
        std::size_t shared = 0;
        std::uint64_t shared_bytes = 0;
        for (const auto& e : model->tensors()) {
            if (!e.aliased) continue;
            ++shared;
            shared_bytes += e.nbytes;
        }
        if (shared > 0) {
            std::cout << " (" << shared << " share " << human_bytes(shared_bytes) << " with a twin)";
        }
    }
    std::cout << "\n";
    std::cout << "integrity  : "
              << (integrity != nullptr && integrity->find("hmac_sha256") != nullptr ? "signed (hmac-sha256)"
                                                                                  : "unsigned + per-tensor crc32")
              << "\n";
    if (demo != nullptr) {
        std::cout << "demo       : random weights, not a trained model\n";
    }
}

int cmd_info(const Args& args) {
    if (args.positional.empty()) throw VicError("info needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    if (args.has("json")) {
        std::cout << json::dump(model->header(), 2) << "\n";
        return 0;
    }
    print_summary(model);
    if (args.has("tensors")) {
        std::cout << "\n" << std::left << std::setw(58) << "tensor" << std::right << std::setw(10) << "scheme"
                  << std::setw(14) << "shape" << std::setw(12) << "bytes" << "\n";
        for (const auto& t : model->tensors()) {
            std::ostringstream shape;
            for (int i = 0; i < t.ndim; ++i) shape << (i ? "x" : "") << t.shape[i];
            std::cout << std::left << std::setw(58) << t.name << std::right << std::setw(10)
                      << dtype_name(t.dtype) << std::setw(14) << shape.str() << std::setw(12) << t.nbytes << "\n";
        }
    }
    return 0;
}

int cmd_verify(const Args& args) {
    if (args.positional.empty()) throw VicError("verify needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    std::cout << "header digest : ok\n";
    std::cout << "tensor crc    : ok (" << model->tensors().size() << " tensors, " << human_bytes(model->file_size())
              << ")\n";
    const json::Value* integrity = model->header().find("integrity");
    if (integrity != nullptr && integrity->find("hmac_sha256") != nullptr) {
        std::cout << "signature     : ok (" << integrity->find("hmac_sha256")->str_or("") << ")\n";
    } else {
        std::cout << "signature     : none\n";
    }
    if (args.has("deep")) {
        std::uint64_t elements = 0;
        for (const auto& t : model->tensors()) {
            std::vector<float> values = dequantize_tensor(t, model->payload(t));
            elements += values.size();
        }
        std::cout << "deep decode   : ok (" << elements << " values)\n";
    }
    std::cout << "result        : valid .vic\n";
    return 0;
}

int cmd_tokenize(const Args& args) {
    if (args.positional.empty()) throw VicError("tokenize needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    const std::string text = args.get("text");
    if (text.empty() && args.positional.size() < 2) throw VicError("tokenize needs --text");
    const std::string input = text.empty() ? args.positional[1] : text;
    const std::vector<std::int32_t> ids = tokenizer.encode(input);
    std::cout << "count: " << ids.size() << "\n";
    std::cout << "ids  : ";
    for (std::size_t i = 0; i < ids.size(); ++i) std::cout << (i ? " " : "") << ids[i];
    std::cout << "\n";
    if (args.has("raw")) {
        std::cout << "pieces: ";
        for (std::int32_t id : ids) std::cout << "[" << tokenizer.decode_token(id) << "]";
        std::cout << "\n";
    } else {
        std::cout << "text : " << tokenizer.decode(ids) << "\n";
    }
    return 0;
}

int cmd_run(const Args& args) {
    if (args.positional.empty()) throw VicError("run needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());

    std::string prompt = args.get("prompt");
    if (prompt.empty()) {
        std::ostringstream ss;
        ss << std::cin.rdbuf();
        prompt = ss.str();
        while (!prompt.empty() && (prompt.back() == '\n' || prompt.back() == '\r')) prompt.pop_back();
    }
    if (prompt.empty()) throw VicError("run needs --prompt \"...\"");
    if (args.has("chat")) {
        const json::Value* tok_section = model->header().find("tokenizer");
        const json::Value* stored = tok_section != nullptr ? tok_section->find("chat_template") : nullptr;
        const std::string system = args.get("system");
        std::string tmpl = args.get("template");
        if (tmpl.empty()) {
            // v1 understands ChatML-style templates; anything else falls back to ChatML.
            const bool chatml = stored == nullptr || stored->str_or("").find("im_start") != std::string::npos;
            tmpl = chatml ? "<|im_start|>system\n{system}<|im_end|>\n" : "";
            tmpl += "<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n";
            if (system.empty()) tmpl.erase(0, tmpl.find("<|im_start|>user"));
        }
        std::string wrapped = tmpl;
        auto replace_all = [](std::string& text, const std::string& needle, const std::string& value) {
            for (std::size_t pos = text.find(needle); pos != std::string::npos; pos = text.find(needle, pos + value.size())) {
                text.replace(pos, needle.size(), value);
            }
        };
        replace_all(wrapped, "{system}", system);
        replace_all(wrapped, "{prompt}", prompt);
        prompt = wrapped;
    }

    const std::vector<std::int32_t> ids = tokenizer.encode(prompt);
    if (ids.empty()) throw VicError("prompt tokenised to nothing");

    SampleOptions sample;
    sample.max_new_tokens = static_cast<int>(args.get_int("n", sample.max_new_tokens));
    sample.temperature = static_cast<float>(args.get_double("temp", sample.temperature));
    sample.top_k = static_cast<int>(args.get_int("top-k", sample.top_k));
    sample.top_p = static_cast<float>(args.get_double("top-p", sample.top_p));
    sample.repetition_penalty = static_cast<float>(args.get_double("rep", sample.repetition_penalty));
    sample.seed = static_cast<std::uint64_t>(args.get_int("seed", static_cast<long long>(sample.seed)));

    const int ctx = static_cast<int>(args.get_int("ctx", 2048));
    LlamaRuntime runtime(model.get(), ctx, kv_options(args));
    const bool stream = args.has("stream");
    std::string output;
    auto on_token = [&](std::int32_t id, const std::string&) {
        if (tokenizer.is_special(id)) return true;
        output += tokenizer.decode_token(id);
        if (stream) {
            std::cout << tokenizer.decode_token(id) << std::flush;
        }
        return true;
    };

    GenerationStats stats;
    runtime.generate(ids, sample, on_token, &stats);
    if (!stream) std::cout << output;
    std::cout << "\n";

    if (args.has("stats")) {
        std::cerr << "prompt tokens : " << stats.prompt_tokens << "\n";
        std::cerr << "generated     : " << stats.generated_tokens << "\n";
        std::cerr << "prefill       : " << std::fixed << std::setprecision(3) << stats.prefill_seconds << " s ("
                  << (stats.prefill_seconds > 0 ? stats.prompt_tokens / stats.prefill_seconds : 0) << " tok/s)\n";
        std::cerr << "decode        : " << stats.decode_seconds << " s\n";
        std::cerr << "speed         : " << stats.tokens_per_second << " tokens/s\n";
    }
    return 0;
}

int cmd_ax(const Args& args) {
    std::cout << "VIC Acceleration Engine (vic-AX)\n\n" << ax::summary();
    const auto backends = ax::npu_backends();
    if (!backends.empty()) {
        std::cout << "\nnpu backends:\n";
        for (const auto& b : backends) {
            std::cout << "  " << std::left << std::setw(16) << b.name << std::setw(12) << b.vendor
                      << "abi v" << b.abi << "  " << std::setw(22) << ax::npu_caps_text(b.caps) << std::setw(34)
                      << b.device << (b.validated ? "validated" : "rejected: " + b.reason) << "\n";
        }
    }
    const auto& providers = ax::gpu_providers();
    if (!providers.empty()) {
        std::cout << "\ngpu providers:\n";
        for (const auto& p : providers) {
            std::cout << "  " << std::left << std::setw(8) << p.api << std::setw(30)
                      << (p.device.size() > 29 ? p.device.substr(0, 28) + "~" : p.device);
            if (p.active) {
                std::cout << "in use: " << p.reason;
            } else if (!p.compiled) {
                std::cout << p.reason;
            } else if (p.available) {
                std::cout << "available, not selected: " << p.reason;
            } else {
                std::cout << p.reason;
            }
            std::cout << "\n";
        }
    }

    const auto& device_list = ax::devices();
    std::cout << "\ndevices:\n";
    for (const auto& device : device_list) {
        std::cout << "  " << std::left << std::setw(9) << ax::device_kind_name(device.kind) << std::setw(30)
                  << (device.name.size() > 29 ? device.name.substr(0, 28) + "~" : device.name) << std::setw(24)
                  << (device.driver.size() > 23 ? device.driver.substr(0, 22) + "~" : device.driver);
        if (!device.present) {
            std::cout << "absent: " << device.reason;
        } else if (device.compute) {
            std::cout << "ready" << (device.memory_bytes ? "  " + human_bytes(device.memory_bytes) : "");
        } else {
            std::cout << device.reason;
        }
        std::cout << "\n";
    }
    std::cout << "active: " << ax::device_status() << "\n";

    if (args.has("bench")) {
        const int out_dim = static_cast<int>(args.get_int("out", 1024));
        const int in_dim = static_cast<int>(args.get_int("in", 1024));
        const int reps = static_cast<int>(args.get_int("runs", 20));
        const auto rows = ax::microbench(out_dim, in_dim, 32, reps);
        std::cout << "\nmicrobench " << out_dim << "x" << in_dim << " (best of " << reps << "):\n";
        std::cout << "  " << std::left << std::setw(32) << "kernel" << std::right << std::setw(12) << "GMAC/s"
                  << std::setw(12) << "max err" << "\n";
        for (const auto& row : rows) {
            std::cout << "  " << std::left << std::setw(32) << row.name << std::right << std::setw(12)
                      << std::fixed << std::setprecision(1) << row.gmacs << std::setw(12) << std::setprecision(6)
                      << row.max_error << (row.ok ? "" : "  MISMATCH") << "\n";
        }
    }
    return 0;
}

int cmd_kv(const Args& args) {
    if (args.positional.empty()) throw VicError("kv needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    const std::string prompt = args.get("prompt", "The quick brown fox jumps over the lazy dog. ");
    const std::vector<std::int32_t> ids = build_ids(tokenizer, prompt, args.get_int("prompt-len", 128));
    const int gen = static_cast<int>(args.get_int("n", 16));
    const int ctx = static_cast<int>(ids.size()) + gen;

    std::vector<std::string> modes;
    {
        std::stringstream ss(args.get("modes", "f32,f16,q8,q4"));
        std::string item;
        while (std::getline(ss, item, ',')) modes.push_back(item);
    }
    std::vector<int> groups;
    {
        std::stringstream ss(args.get("groups", "16,32,64"));
        std::string item;
        while (std::getline(ss, item, ',')) groups.push_back(std::atoi(item.c_str()));
    }

    const int vocab = config_from_header(model->header()).vocab_size;
    const std::size_t npos = ids.size();
    std::vector<float> ref_logits(static_cast<std::size_t>(vocab > 0 ? vocab : 1), 0.0f);
    // Teacher-forced reference over every prompt position: a single last-position
    // cosine is dominated by sampling noise once a mode diverges.
    std::vector<float> ref_all(npos * std::size_t(vocab));
    {
        LlamaRuntime rt(model.get(), ctx, KvOptions{});
        rt.forward(ids.data(), static_cast<int>(ids.size()), ref_all.data(), true);
        std::memcpy(ref_logits.data(), ref_all.data() + (npos - 1) * std::size_t(vocab),
                    std::size_t(vocab) * sizeof(float));
    }

    std::cout << "kv-quant study: " << model->path() << ", prompt " << ids.size() << " tokens, " << gen
              << " generated, ctx " << ctx << "\n";
    std::cout << "engine: isa " << ax::isa_name(ax::selected_isa()) << ", precision "
              << (ax::precision() == ax::Precision::Int8 ? "int8" : "fp32") << ", threads " << ax::threads()
              << "\n\n";
    std::printf("%-5s %6s %10s %13s %13s %10s %10s %8s %6s\n", "mode", "group", "kv MiB", "prefill tok/s",
                "decode tok/s", "cos", "max|d|", "top1/gen", "top1/pos");

    auto run_mode = [&](const std::string& mode, int group) {
        KvOptions kv;
        if (mode == "f32") kv.bits = 32;
        else if (mode == "f16") kv.bits = 16;
        else if (mode == "q8") kv.bits = 8;
        else if (mode == "q4") kv.bits = 4;
        else return;
        kv.group = group;

        LlamaRuntime rt(model.get(), ctx, kv);
        std::vector<float> logits(static_cast<std::size_t>(vocab));
        const auto t0 = std::chrono::steady_clock::now();
        rt.forward(ids.data(), static_cast<int>(ids.size()), logits.data());
        const double prefill_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0;
        int top_ref = 0, top_got = 0;
        for (int i = 0; i < vocab; ++i) {
            dot += double(ref_logits[std::size_t(i)]) * logits[std::size_t(i)];
            na += double(ref_logits[std::size_t(i)]) * ref_logits[std::size_t(i)];
            nb += double(logits[std::size_t(i)]) * logits[std::size_t(i)];
            maxd = std::max(maxd, double(std::fabs(logits[std::size_t(i)] - ref_logits[std::size_t(i)])));
            if (ref_logits[std::size_t(i)] > ref_logits[std::size_t(top_ref)]) top_ref = i;
            if (logits[std::size_t(i)] > logits[std::size_t(top_got)]) top_got = i;
        }
        const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
        const double kv_mib = double(rt.kv_bytes()) / (1024.0 * 1024.0);

        // Position-averaged quality: mean cosine and top-1 agreement over the
        // whole prompt, which is far steadier than the final token alone.
        std::vector<float> got_all(npos * std::size_t(vocab));
        rt.reset();
        rt.forward(ids.data(), static_cast<int>(ids.size()), got_all.data(), true);
        double pos_cos = 0.0;
        std::size_t pos_hits = 0;
        for (std::size_t p = 0; p < npos; ++p) {
            double pd = 0.0, pna = 0.0, pnb = 0.0;
            int best_ref = 0, best_got = 0;
            for (int i = 0; i < vocab; ++i) {
                const double a = ref_all[p * std::size_t(vocab) + std::size_t(i)];
                const double b = got_all[p * std::size_t(vocab) + std::size_t(i)];
                pd += a * b;
                pna += a * a;
                pnb += b * b;
                if (a > ref_all[p * std::size_t(vocab) + std::size_t(best_ref)]) best_ref = i;
                if (b > got_all[p * std::size_t(vocab) + std::size_t(best_got)]) best_got = i;
            }
            pos_cos += (pna > 0 && pnb > 0) ? pd / std::sqrt(pna * pnb) : 1.0;
            if (best_ref == best_got) ++pos_hits;
        }
        pos_cos /= double(npos);

        rt.reset();
        SampleOptions so;
        so.max_new_tokens = gen;
        so.temperature = 0.0f;
        GenerationStats st;
        rt.generate(ids, so, nullptr, &st);
        std::printf("%-5s %6d %10.2f %13.1f %13.1f %10.6f %10.4f %8s %5.1f%%\n", mode.c_str(), group, kv_mib,
                    ids.size() / prefill_s, st.tokens_per_second, cos, maxd,
                    top_ref == top_got ? "yes" : "NO", 100.0 * double(pos_hits) / double(npos));
    };

    for (const std::string& mode : modes) {
        if (mode == "q8" || mode == "q4") {
            for (int g : groups) run_mode(mode, g);
        } else {
            run_mode(mode, 0);
        }
    }
    std::cout << "\npeak rss: " << human_bytes(peak_rss_bytes()) << " (whole process, including model mapping)\n";
    return 0;
}

int cmd_ax_model(const Args& args, const std::string& path) {
    auto model = VicModel::open(path, open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    const std::string prompt = args.get("prompt", "The quick brown fox jumps over the lazy dog. ");
    const std::vector<std::int32_t> ids = build_ids(tokenizer, prompt, args.get_int("prompt-len", 64));
    const int gen = static_cast<int>(args.get_int("n", 16));
    const int ctx = static_cast<int>(ids.size()) + gen;
    const int vocab = config_from_header(model->header()).vocab_size;

    std::vector<float> ref(static_cast<std::size_t>(vocab), 0.0f);
    ax::select_isa(ax::Isa::Scalar);
    ax::set_precision_by_name("fp32");
    {
        LlamaRuntime rt(model.get(), ctx, kv_options(args));
        rt.forward(ids.data(), static_cast<int>(ids.size()), ref.data());
    }
    ax::select_isa_by_name("auto");

    std::cout << "cross-tier check: " << path << ", prompt " << ids.size() << " tokens, threads " << ax::threads()
              << "\nreference: scalar kernels, fp32 precision\n\n";
    std::printf("%-14s %-8s %10s %10s %10s %8s %13s %13s\n", "tier", "precis.", "cos", "max|d|", "rel rms",
                "top1", "prefill tok/s", "decode tok/s");

    for (ax::Isa isa : {ax::Isa::Scalar, ax::Isa::Avx2, ax::Isa::Avx512, ax::Isa::Avx512Vnni}) {
        if (!ax::select_isa(isa)) continue;
        for (const char* prec : {"fp32", "int8"}) {
            if (!ax::set_precision_by_name(prec)) continue;
            if (std::string(prec) == "int8" && !ax::kernels().has_int8) continue;
            LlamaRuntime rt(model.get(), ctx, kv_options(args));
            std::vector<float> logits(static_cast<std::size_t>(vocab));
            const auto t0 = std::chrono::steady_clock::now();
            rt.forward(ids.data(), static_cast<int>(ids.size()), logits.data());
            const double prefill_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0, sumsq = 0.0;
            int top_ref = 0, top_got = 0;
            for (int i = 0; i < vocab; ++i) {
                const double a = ref[std::size_t(i)], b = logits[std::size_t(i)];
                dot += a * b;
                na += a * a;
                nb += b * b;
                maxd = std::max(maxd, std::fabs(a - b));
                sumsq += (a - b) * (a - b);
                if (a > ref[std::size_t(top_ref)]) top_ref = i;
                if (b > logits[std::size_t(top_got)]) top_got = i;
            }
            const double cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
            const double rms = std::sqrt(sumsq / std::max(1, vocab));
            rt.reset();
            SampleOptions so;
            so.max_new_tokens = gen;
            so.temperature = 0.0f;
            GenerationStats st;
            rt.generate(ids, so, nullptr, &st);
            std::printf("%-14s %-8s %10.7f %10.4f %10.5f %8s %13.1f %13.1f\n", ax::isa_name(isa), prec, cos, maxd,
                        rms, top_ref == top_got ? "yes" : "NO", ids.size() / prefill_s, st.tokens_per_second);
        }
    }
    ax::select_isa_by_name("auto");
    ax::set_precision_by_name("auto");
    return 0;
}

int cmd_bench(const Args& args) {
    if (args.positional.empty()) throw VicError("bench needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    const std::string prompt = args.get("prompt", "The quick brown fox jumps over the lazy dog. ");
    const std::vector<std::int32_t> ids = build_ids(tokenizer, prompt, args.get_int("prompt-len", 0));
    const int n = static_cast<int>(args.get_int("n", 64));
    const int runs = static_cast<int>(std::max<long long>(1, args.get_int("runs", 3)));

    LlamaRuntime runtime(model.get(), static_cast<int>(args.get_int("ctx", 2048)), kv_options(args));
    SampleOptions sample;
    sample.max_new_tokens = n;
    sample.temperature = 0.0f;  // greedy: deterministic work per step

    GenerationStats best;
    best.tokens_per_second = 0.0;
    for (int r = 0; r < runs; ++r) {
        GenerationStats s;
        runtime.generate(ids, sample, nullptr, &s);
        if (r == 0 || s.tokens_per_second > best.tokens_per_second) best = s;
    }
    const double total = best.prefill_seconds + best.decode_seconds;
    if (args.has("json")) {
        std::cout << "{\"model\":\"" << model->path() << "\",\"file_bytes\":" << model->file_size()
                  << ",\"prompt_tokens\":" << best.prompt_tokens << ",\"generated\":" << best.generated_tokens
                  << ",\"prefill_s\":" << std::fixed << std::setprecision(6) << best.prefill_seconds
                  << ",\"prefill_tps\":" << (best.prefill_seconds > 0 ? best.prompt_tokens / best.prefill_seconds : 0.0)
                  << ",\"decode_s\":" << best.decode_seconds << ",\"decode_tps\":" << best.tokens_per_second
                  << ",\"e2e_tps\":" << (total > 0 ? best.generated_tokens / total : 0.0)
                  << ",\"peak_rss_bytes\":" << peak_rss_bytes() << ",\"kv_bits\":" << runtime.kv_bits()
                  << ",\"kv_group\":" << runtime.kv_group() << ",\"kv_bytes\":" << runtime.kv_bytes()
                  << ",\"threads\":" << ax::threads() << ",\"isa\":\"" << ax::isa_name(ax::selected_isa())
                  << "\",\"precision\":\"" << (ax::precision() == ax::Precision::Int8 ? "int8" : "fp32")
                  << "\",\"wide\":" << (ax::wide_enabled() ? "true" : "false") << "}\n";
        return 0;
    }
    std::cout << "model        : " << model->path() << "\n";
    std::cout << "file size    : " << human_bytes(model->file_size()) << "\n";
    std::cout << "weights cache: " << (args.get("cache-mb", "auto")) << " MiB budget, scratch "
              << human_bytes(runtime.scratch_bytes()) << "\n";
    std::cout << "prompt tokens: " << best.prompt_tokens << "\n";
    std::cout << "prefill      : " << std::fixed << std::setprecision(3) << best.prefill_seconds << " s ("
              << (best.prefill_seconds > 0 ? best.prompt_tokens / best.prefill_seconds : 0.0) << " tok/s)\n";
    std::cout << "decode       : " << best.decode_seconds << " s for " << best.generated_tokens << " tokens\n";
    std::cout << "throughput   : " << best.tokens_per_second << " tokens/s\n";
    std::cout << "end to end   : " << (total > 0 ? best.generated_tokens / total : 0.0) << " tokens/s (incl. prefill)\n";
    std::cout << "kv cache     : " << runtime.kv_bits() << "-bit, group " << runtime.kv_group() << ", "
              << human_bytes(runtime.kv_bytes()) << " for context " << runtime.kv_capacity() << "\n";
    std::cout << "peak rss     : " << human_bytes(peak_rss_bytes()) << "\n";
    return 0;
}

int cmd_convert(const Args& args) {
    if (args.positional.empty()) throw VicError("convert needs a Hugging Face model directory");
    const std::string out = args.get("o", args.get("output"));
    if (out.empty()) throw VicError("convert needs -o OUT.vic");
    ConvertOptions options;
    options.quant = args.get("quant", options.quant);
    options.embed_quant = args.get("embed-quant", options.embed_quant);
    options.norm_quant = args.get("norm-quant", options.norm_quant);
    options.group = static_cast<std::uint16_t>(args.get_int("group", options.group));
    options.name = args.get("name", options.name);
    options.verbose = !args.has("quiet");
    if (args.has("sign")) {
        auto key = signing_key(args);
        if (!key) throw VicError("--sign needs VIC_SIGNING_KEY (or --key-env VAR)");
        options.sign_key = *key;
    }
    const ConvertStats stats = convert_checkpoint(args.positional[0], out, options);
    std::cout << "wrote " << out << "\n";
    std::cout << "tensors : " << stats.tensor_count << "\n";
    std::cout << "params  : " << fmt_count(stats.params) << "\n";
    std::cout << "size    : " << human_bytes(stats.file_bytes) << " (fp16 would be "
              << human_bytes(stats.fp16_bytes) << ", "
              << (stats.file_bytes > 0 ? double(stats.fp16_bytes) / double(stats.file_bytes) : 0.0) << "x)\n";
    return 0;
}

int cmd_logits(const Args& args) {
    if (args.positional.empty()) throw VicError("logits needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    const std::string prompt = args.get("prompt", "The capital of France is");
    const std::vector<std::int32_t> ids = tokenizer.encode(prompt);
    LlamaRuntime runtime(model.get(), static_cast<int>(args.get_int("ctx", 2048)), kv_options(args));
    const int vocab = runtime.config().vocab_size;
    std::vector<float> logits(static_cast<std::size_t>(vocab));
    runtime.forward(ids.data(), static_cast<int>(ids.size()), logits.data());

    const std::string out = args.get("out");
    if (!out.empty()) {
        std::ofstream f(out, std::ios::binary | std::ios::trunc);
        if (!f) throw VicError("cannot write '" + out + "'");
        f.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size() * 4));
    }
    std::vector<int> order(vocab);
    std::iota(order.begin(), order.end(), 0);
    const int k = static_cast<int>(std::min<long long>(10, args.get_int("top", 10)));
    std::partial_sort(order.begin(), order.begin() + k, order.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    std::cout << "tokens: " << ids.size() << "\n";
    for (int i = 0; i < k; ++i) {
        std::cout << "  " << order[i] << "  " << std::fixed << std::setprecision(4) << logits[order[i]] << "  \""
                  << tokenizer.decode_token(order[i]) << "\"\n";
    }
    return 0;
}

// ---------------------------------------------------------------- compress
// Costs of the lossless codecs for every tensor, measured by actually coding
// it. Rows are coded in chunks so the f32 staging buffer stays bounded, which
// makes the totals an estimate only for tensors larger than the chunk.
int cmd_compress(const Args& args) {
    if (args.positional.empty()) throw VicError("compress needs a .vic model");
    auto model = VicModel::open(args.positional[0]);
    const std::string to = args.get("to");
    const std::string out = args.get("o", args.get("output"));
    const bool apply = !out.empty();
    const bool show_all = args.has("all");
    const std::uint64_t chunk_bytes = static_cast<std::uint64_t>(args.get_int("chunk-mb", 32)) << 20;
    if (apply) {
        if (to.empty()) throw VicError("compress -o OUT.vic needs --to bf16|bf16x|df11|f16|best");
        if (to != "best" && !is_bf16_family(dtype_from_name(to)) && to != "f16") {
            throw VicError("compress can only re-encode to bf16, bf16x, df11, f16 or best");
        }
    }

    struct Row {
        std::string name;
        std::uint64_t elements = 0;
        std::uint64_t current = 0;
        std::uint64_t bf16 = 0, bf16x = 0, df11 = 0, best = 0;
        double entropy = 0.0;  // bits of exponent entropy per weight
    };
    std::vector<Row> rows;
    std::vector<std::string> names;
    for (const TensorEntry& entry : model->tensors()) names.push_back(entry.name);

    std::vector<float> buffer;
    std::vector<std::uint16_t> bits;
    std::vector<std::uint8_t> data, side;
    for (const std::string& name : names) {
        const TensorEntry* entry = model->find(name);
        if (entry == nullptr) continue;
        Row row;
        row.name = name;
        row.elements = entry->n_elements();
        row.current = entry->nbytes;
        const std::uint32_t cols = static_cast<std::uint32_t>(entry->is_matrix() ? entry->cols() : row.elements);
        const std::uint32_t total_rows = static_cast<std::uint32_t>(row.elements / std::max<std::uint32_t>(cols, 1));
        std::uint32_t per_chunk = static_cast<std::uint32_t>(std::max<std::uint64_t>(
            1, chunk_bytes / (std::uint64_t(cols) * sizeof(float))));
        per_chunk = std::min(per_chunk, std::max<std::uint32_t>(total_rows, 1));
        std::uint64_t freq[256] = {0};
        for (std::uint32_t r0 = 0; r0 < total_rows; r0 += per_chunk) {
            const std::uint32_t r1 = std::min(total_rows, r0 + per_chunk);
            buffer.resize(std::size_t(r1 - r0) * cols);
            if (entry->is_matrix()) {
                dequantize_rows(*entry, model->payload(*entry), r0, r1, buffer.data());
            } else {
                const std::vector<float> all = model->tensor_f32(name);
                std::copy(all.begin() + std::ptrdiff_t(r0) * cols, all.begin() + std::ptrdiff_t(r1) * cols,
                          buffer.begin());
            }
            bits.resize(buffer.size());
            for (std::size_t i = 0; i < buffer.size(); ++i) {
                bits[i] = f32_to_bf16(buffer[i]);
                ++freq[(bits[i] >> 7) & 0xFFu];
            }
            const std::uint64_t chunk_raw = std::uint64_t(r1 - r0) * cols * 2;
            std::uint64_t chunk_bf16x = chunk_raw, chunk_df11 = chunk_raw;
            if (codec::bf16x_encode(buffer.data(), r1 - r0, cols, &data, &side)) {
                chunk_bf16x = data.size() + side.size();
            }
            if (codec::df11_encode(buffer.data(), r1 - r0, cols, &data, &side)) {
                chunk_df11 = data.size() + side.size();
            }
            row.bf16x += chunk_bf16x;
            row.df11 += chunk_df11;
            row.bf16 += chunk_raw;
            row.best += std::min({chunk_bf16x, chunk_df11, chunk_raw});
        }
        double entropy = 0.0;
        const double n = static_cast<double>(row.elements);
        for (std::uint64_t f : freq) {
            if (f == 0) continue;
            const double p = static_cast<double>(f) / n;
            entropy -= p * std::log2(p);
        }
        row.entropy = entropy;
        rows.push_back(std::move(row));
    }

    std::uint64_t tot_elements = 0, tot_current = 0, tot_bf16 = 0, tot_bf16x = 0, tot_df11 = 0, tot_best = 0;
    for (const Row& r : rows) {
        tot_elements += r.elements;
        tot_current += r.current;
        tot_bf16 += r.bf16;
        tot_bf16x += r.bf16x;
        tot_df11 += r.df11;
        tot_best += r.best;
    }

    const auto bpw = [](std::uint64_t bytes, std::uint64_t elements) {
        return elements == 0 ? 0.0 : double(bytes) * 8.0 / double(elements);
    };
    std::cout << "compress   : " << model->path() << "\n";
    std::cout << "weights    : " << fmt_count(tot_elements) << " parameters\n";
    {
        char line[96];
        std::snprintf(line, sizeof line, "h(exponent): %.3f bits/weight of the DF11 code\n\n",
                      bpw(tot_df11, tot_elements) - 8.0);
        std::cout << line;
    }

    std::printf("%-10s %12s %12s %10s %8s\n", "scheme", "size", "bits/weight", "vs bf16", "in use");
    const std::uint64_t bf16_ref = tot_bf16 == 0 ? 1 : tot_bf16;
    for (const auto& [label, bytes] : {std::make_pair("bf16", tot_bf16), std::make_pair("bf16x", tot_bf16x),
                                       std::make_pair("df11", tot_df11), std::make_pair("best", tot_best)}) {
        const std::uint64_t used = model->header().find("quant") != nullptr &&
                                           model->header().find("quant")->find("scheme") != nullptr &&
                                           model->header().find("quant")->find("scheme")->str_or() == label
                                       ? 1
                                       : 0;
        std::printf("%-10s %12s %12.3f %9.3fx %8s\n", label, human_bytes(bytes).c_str(), bpw(bytes, tot_elements),
                    double(bf16_ref) / double(bytes == 0 ? 1 : bytes), used ? "yes" : "");
    }
    std::printf("%-10s %12s %12.3f\n\n", "current", human_bytes(tot_current).c_str(), bpw(tot_current, tot_elements));

    std::vector<const Row*> order;
    for (const Row& r : rows) order.push_back(&r);
    std::sort(order.begin(), order.end(), [](const Row* a, const Row* b) { return a->bf16 > b->bf16; });
    const std::size_t limit = show_all ? order.size() : std::min<std::size_t>(order.size(), 12);
    std::printf("%-44s %10s %7s %7s %7s %6s\n", "tensor", "params", "bf16x", "df11", "gain", "h(exp)");
    for (std::size_t i = 0; i < limit; ++i) {
        const Row& r = *order[i];
        std::printf("%-44s %10s %7.3f %7.3f %6.3fx %6.2f\n", r.name.substr(0, 44).c_str(),
                    fmt_count(r.elements).c_str(), bpw(r.bf16x, r.elements), bpw(r.df11, r.elements),
                    double(r.bf16) / double(r.bf16x == 0 ? 1 : r.bf16x), r.entropy);
    }
    if (limit < order.size()) std::printf("... %zu more tensors (--all)\n", order.size() - limit);

    if (!apply) return 0;

    // Re-encode into a new container. The header is carried over minus the
    // integrity block, which the writer regenerates (or drops when unsigned).
    json::Value header = model->header();
    std::vector<std::pair<std::string, json::Value>> kept;
    for (auto& kv : header.object) {
        if (kv.first == "integrity" || kv.first == "stats" || kv.first == "quant" ||
            kv.first == "tensor_count" || kv.first == "tensors") {
            continue;
        }
        kept.push_back(kv);
    }
    header.object = std::move(kept);
    json::Value quant = json::Value::object_of();
    quant.set("scheme", json::Value::string_of(to));
    quant.set("group", json::Value::number_of(32));
    quant.set("policy", json::Value::string_of(to == "best"
                                                    ? "smallest lossless coding per tensor (bf16x|df11|bf16)"
                                                    : "matrices=" + to + ",embeddings=" + to + ",1d=" + to));
    header.set("quant", quant);

    std::uint64_t written = 0;
    {
        VicWriter writer(out, header);
        for (const std::string& name : names) {
            const TensorEntry* entry = model->find(name);
            if (entry == nullptr) continue;
            const std::vector<float> values = model->tensor_f32(name);
            if (to == "best") {
                EncodedTensor pick = quantize_tensor(name, values.data(), entry->shape, entry->ndim, "df11", 0);
                for (const char* alt : {"bf16x", "bf16"}) {
                    EncodedTensor other =
                        quantize_tensor(name, values.data(), entry->shape, entry->ndim, alt, 0);
                    if (other.nbytes() < pick.nbytes()) pick = std::move(other);
                }
                writer.add(std::move(pick));
            } else {
                writer.add(quantize_tensor(name, values.data(), entry->shape, entry->ndim, to, 0));
            }
            written += entry->n_elements();
            if (!args.has("quiet")) {
                std::fprintf(stderr, "\r  %-40.40s", name.c_str());
                std::fflush(stderr);
            }
        }
        const WriteResult result = writer.finish();
        if (!args.has("quiet")) std::fprintf(stderr, "\r%-60s\r", "");
        std::cout << "\nwrote " << out << " (" << human_bytes(result.file_size) << ", "
                  << fmt_count(written) << " params, " << result.tensor_count << " tensors)\n";
    }
    return 0;
}


int cmd_perplex(const Args& args) {
    if (args.positional.empty()) throw VicError("perplex needs a .vic file");
    auto model = VicModel::open(args.positional[0], open_options(args));
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    std::string text = args.get("text");
    if (text.empty()) {
        const std::string path = args.get("file");
        if (path.empty()) throw VicError("perplex needs --file TEXT or --text \"...\"");
        std::ifstream in(path, std::ios::binary);
        if (!in) throw VicError("cannot read '" + path + "'");
        std::ostringstream ss;
        ss << in.rdbuf();
        text = ss.str();
    }
    const std::vector<std::int32_t> ids = tokenizer.encode(text);
    if (ids.size() < 2) throw VicError("text is too short to score");

    const long long requested = args.get_int("ctx", 0);
    LlamaRuntime probe(model.get(), 2048);
    const int window = static_cast<int>(
        std::min<long long>(requested > 0 ? requested : 256, probe.config().max_ctx));
    const PerplexityResult r = perplexity(*model, ids, window, kv_options(args));

    std::cout << "tokens    : " << r.scored << " scored (" << r.total << " total)\n";
    std::cout << "window    : " << window << " tokens\n";
    std::cout << "loss      : " << std::fixed << std::setprecision(4) << r.loss << " nats/token\n";
    std::cout << "perplexity: " << std::setprecision(3) << r.perplexity << "\n";
    return 0;
}

int cmd_compare(const Args& args) {
    if (args.positional.size() < 2) throw VicError("compare needs two .vic files");
    auto a = VicModel::open(args.positional[0], open_options(args));
    auto b = VicModel::open(args.positional[1], open_options(args));
    if (a->param_count() != b->param_count()) {
        std::cerr << "vic: warning: models have different parameter counts; comparing anyway\n";
    }
    Tokenizer tokenizer = Tokenizer::from_header(a->header());
    if (tokenizer.vocab_size() != Tokenizer::from_header(b->header()).vocab_size()) {
        throw VicError("models use different tokenizers; cannot compare logits position by position");
    }
    const std::string prompt = args.get("prompt", "The capital of France is");
    const std::vector<std::int32_t> ids = tokenizer.encode(prompt);

    LlamaRuntime ra(a.get(), static_cast<int>(args.get_int("ctx", 2048)));
    LlamaRuntime rb(b.get(), static_cast<int>(args.get_int("ctx", 2048)));
    const int vocab = ra.config().vocab_size;
    std::vector<float> la(static_cast<std::size_t>(vocab)), lb(static_cast<std::size_t>(vocab));
    ra.forward(ids.data(), static_cast<int>(ids.size()), la.data());
    rb.forward(ids.data(), static_cast<int>(ids.size()), lb.data());

    double dot = 0.0, na = 0.0, nb = 0.0, max_abs = 0.0;
    for (int i = 0; i < vocab; ++i) {
        dot += double(la[i]) * lb[i];
        na += double(la[i]) * la[i];
        nb += double(lb[i]) * lb[i];
        max_abs = std::max(max_abs, std::fabs(double(la[i] - lb[i])));
    }
    const double cosine = dot / std::sqrt(na * nb);
    auto top = [&](const std::vector<float>& v, int k) {
        std::vector<int> idx(vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int x, int y) { return v[x] > v[y]; });
        idx.resize(k);
        return idx;
    };
    const auto ta = top(la, 5);
    const auto tb = top(lb, 5);
    const int overlap = static_cast<int>(std::count_if(ta.begin(), ta.end(), [&](int id) {
        return std::find(tb.begin(), tb.end(), id) != tb.end();
    }));

    std::cout << "A            : " << args.positional[0] << " (" << human_bytes(a->file_size()) << ")\n";
    std::cout << "B            : " << args.positional[1] << " (" << human_bytes(b->file_size()) << ")\n";
    std::cout << "prompt       : " << prompt << "\n";
    std::cout << "logit cosine : " << std::fixed << std::setprecision(6) << cosine << "\n";
    std::cout << "top-1 same   : " << (ta[0] == tb[0] ? "yes" : "no") << " (A=\"" << tokenizer.decode_token(ta[0])
              << "\", B=\"" << tokenizer.decode_token(tb[0]) << "\")\n";
    std::cout << "top-5 overlap: " << overlap << "/5\n";
    std::cout << "max |delta|  : " << std::setprecision(4) << max_abs << "\n";

    SampleOptions greedy;
    greedy.max_new_tokens = static_cast<int>(args.get_int("n", 24));
    greedy.temperature = 0.0f;
    ra.reset();
    rb.reset();
    const std::vector<std::int32_t> ga = ra.generate(ids, greedy);
    const std::vector<std::int32_t> gb = rb.generate(ids, greedy);
    int same_prefix = 0;
    for (std::size_t i = 0; i < std::min(ga.size(), gb.size()); ++i) {
        if (ga[i] != gb[i]) break;
        ++same_prefix;
    }
    std::cout << "greedy match : " << same_prefix << "/" << ga.size() << " tokens\n";
    std::cout << "A says       : \"" << tokenizer.decode(ga) << "\"\n";
    std::cout << "B says       : \"" << tokenizer.decode(gb) << "\"\n";
    return 0;
}

int cmd_demo(const Args& args) {
    const std::string out = args.get("o", args.get("output"));
    if (out.empty()) throw VicError("demo needs -o OUT.vic");
    const ConvertStats stats =
        write_random_demo(out, static_cast<int>(args.get_int("hidden", 128)),
                          static_cast<int>(args.get_int("layers", 4)), static_cast<int>(args.get_int("heads", 4)),
                          static_cast<int>(args.get_int("kv-heads", 2)), static_cast<int>(args.get_int("ffn", 352)),
                          static_cast<int>(args.get_int("vocab", 256)),
                          static_cast<std::uint64_t>(args.get_int("seed", 1)), args.get("scheme", "q4"),
                          static_cast<int>(args.get_int("experts", 0)),
                          static_cast<int>(args.get_int("experts-per-tok", 2)));
    std::cout << "wrote " << out << " (" << human_bytes(stats.file_bytes) << ", " << fmt_count(stats.params)
              << " params, " << stats.tensor_count << " tensors)\n";
    return 0;
}


box::Limits box_limits(const Args& args) {
    box::Limits limits;
    limits.memory_bytes = args.get_int("memory-mb", 512) * 1024 * 1024;
    limits.cpus = args.get_double("cpus", 1.0);
    limits.pids = static_cast<int>(args.get_int("pids", 256));
    limits.writable_bytes = args.get_int("rw-mb", 256) * 1024 * 1024;
    limits.file_bytes = args.get_int("fs-mb", 0) * 1024 * 1024;
    return limits;
}

std::vector<std::string> box_env(const Args& args) {
    std::vector<std::string> env;
    std::string text = args.get("env");
    while (!text.empty()) {
        const std::size_t comma = text.find(',');
        const std::string item = text.substr(0, comma);
        if (!item.empty()) env.push_back(item);
        if (comma == std::string::npos) break;
        text = text.substr(comma + 1);
    }
    return env;
}

void box_usage() {
    std::cout <<
        "usage: vic box <run|build|import|images|rmi|ps|rm> ...\n"
        "\n"
        "  run IMAGE [CMD...]   run a container (root); exits with its code\n"
        "  build DIR -t TAG     build an image from DIR/CONTAINERFILE\n"
        "  import NAME DIR      register an existing rootfs directory as an image\n"
        "  images               list images\n"
        "  rmi NAME             remove an image\n"
        "  ps                   list container records\n"
        "  rm ID                remove a container record\n"
        "\n"
        "See `vic help` for the limits and namespace options, docs/BOX.md for the format.\n";
}

int cmd_box(const Args& args) {
    if (args.positional.empty() || args.positional[0] == "help") {
        box_usage();
        return args.positional.empty() ? 1 : 0;
    }
    const std::string sub = args.positional[0];
    const box::Store store;

    if (sub == "run") {
        if (args.positional.size() < 2) throw VicError("box run needs an image");
        box::Spec spec;
        spec.image = args.positional[1];
        spec.cmd.assign(args.positional.begin() + 2, args.positional.end());
        spec.limits = box_limits(args);
        spec.env = box_env(args);
        spec.workdir = args.get("workdir", "");
        spec.hostname = args.get("hostname", "vic-box");
        spec.network = args.get("net", "host") != "none";
        spec.seccomp = !args.has("no-seccomp");
        spec.keep = args.has("keep");
        const int timeout_ms = static_cast<int>(args.get_int("timeout", 0) * 1000);
        const box::Result result = box::run(spec, nullptr, timeout_ms);
        if (!result.ok()) {
            std::cerr << "vic box: " << result.error << "\n";
            return 1;
        }
        return result.exit_code;
    }
    if (sub == "build") {
        if (args.positional.size() < 2) throw VicError("box build needs a directory");
        box::BuildOptions options;
        options.tag = args.get("t", args.get("tag"));
        if (options.tag.empty()) throw VicError("box build needs -t TAG");
        options.context = args.positional[1];
        options.file = args.get("f", args.get("file"));
        options.limits = box_limits(args);
        std::string error;
        std::size_t index = 0;
        const box::ImageInfo image = box::build(
            store, options,
            [&](const box::BuildStep& step) {
                ++index;
                std::cout << "step " << index << ": " << step.instruction << " " << step.detail << "\n" << std::flush;
            },
            &error);
        if (!error.empty()) {
            std::cerr << "vic box: " << error << "\n";
            return 1;
        }
        std::cout << "built " << image.name << " (" << image.digest.substr(0, 19) << ", "
                  << human_bytes(image.bytes) << ", " << image.files << " files)\n";
        return 0;
    }
    if (sub == "import") {
        if (args.positional.size() < 3) throw VicError("box import needs NAME and a rootfs directory");
        const std::string name = args.positional[1];
        const std::string rootfs = args.positional[2];
        box::ImageInfo info;
        info.name = name;
        info.cmd = args.get("cmd").empty() ? std::vector<std::string>{"/bin/sh"} : box::split_words(args.get("cmd"));
        info.workdir = args.get("workdir", "/");
        info.env = box_env(args);
        std::string error;
        if (!store.save(info, rootfs, &error)) {
            std::cerr << "vic box: " << error << "\n";
            return 1;
        }
        box::ImageInfo stored;
        store.load(name, &stored, nullptr);
        std::cout << "imported " << name << " (" << human_bytes(stored.bytes) << ", " << stored.files << " files)\n";
        return 0;
    }
    if (sub == "images") {
        const auto images = store.images();
        if (args.has("json")) {
            json::Value out = json::Value::array_of();
            for (const auto& image : images) {
                json::Value item = json::Value::object_of();
                item.set("name", json::Value::string_of(image.name));
                item.set("created", json::Value::string_of(image.created));
                item.set("digest", json::Value::string_of(image.digest));
                item.set("bytes", json::Value::number_of(static_cast<double>(image.bytes)));
                item.set("files", json::Value::number_of(static_cast<double>(image.files)));
                item.set("workdir", json::Value::string_of(image.workdir));
                json::Value cmd = json::Value::array_of();
                for (const auto& arg : image.cmd) cmd.array.push_back(json::Value::string_of(arg));
                item.set("cmd", std::move(cmd));
                out.array.push_back(std::move(item));
            }
            std::cout << json::dump(out) << "\n";
            return 0;
        }
        if (images.empty()) {
            std::cout << "no images in " << store.home() << "\n";
            return 0;
        }
        std::cout << "NAME                 SIZE       FILES  CREATED               DIGEST\n";
        for (const auto& image : images) {
            std::printf("%-20s %-10s %5zu  %-20s %s\n", image.name.c_str(), human_bytes(image.bytes).c_str(),
                        image.files, image.created.c_str(), image.digest.substr(0, 19).c_str());
        }
        return 0;
    }
    if (sub == "rmi") {
        if (args.positional.size() < 2) throw VicError("box rmi needs an image");
        std::string error;
        for (std::size_t i = 1; i < args.positional.size(); ++i) {
            if (!store.remove(args.positional[i], &error)) {
                std::cerr << "vic box: " << error << "\n";
                return 1;
            }
            std::cout << "removed " << args.positional[i] << "\n";
        }
        return 0;
    }
    if (sub == "ps") {
        const auto containers = store.containers();
        if (containers.empty()) {
            std::cout << "no containers\n";
            return 0;
        }
        std::cout << "ID          IMAGE                STATUS   EXIT  PID    COMMAND\n";
        for (const auto& item : containers) {
            std::printf("%-11s %-20s %-8s %4d  %-6d %s\n", item.id.c_str(), item.image.c_str(), item.status.c_str(),
                        item.exit_code, item.pid, item.command.c_str());
        }
        return 0;
    }
    if (sub == "rm") {
        if (args.positional.size() < 2) throw VicError("box rm needs a container id");
        std::string error;
        for (std::size_t i = 1; i < args.positional.size(); ++i) {
            if (!store.remove_container(args.positional[i], &error)) {
                std::cerr << "vic box: " << error << "\n";
                return 1;
            }
        }
        return 0;
    }
    throw VicError("unknown box subcommand '" + sub + "'");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        usage();
        return 1;
    }
    const std::string command = argv[1];
    try {
        const Args args = parse_args(argc, argv, 2);
        if (!args.get("isa").empty()) {
            if (!ax::select_isa_by_name(args.get("isa"))) {
                throw VicError("unsupported --isa '" + args.get("isa") + "' (try scalar, avx2, avx512, vnni, auto)");
            }
        }
        if (!args.get("precision").empty()) {
            if (!ax::set_precision_by_name(args.get("precision"))) {
                throw VicError("unsupported --precision '" + args.get("precision") + "' (try int8, fp32, auto)");
            }
        }
        if (!args.get("threads").empty()) ax::set_threads(static_cast<int>(args.get_int("threads", 0)));
        if (!args.get("npu").empty()) {
            if (!ax::npu_select(args.get("npu"))) {
                throw VicError("no validated NPU backend named '" + args.get("npu") +
                               "' (try `vic ax` for the list, or the built-in cpu-vector)");
            }
        }
        if (!args.get("device").empty()) {
            if (!ax::select_device(args.get("device"))) {
                throw VicError("no usable device '" + args.get("device") +
                               "' (try `vic ax --devices` for what this machine reports)");
            }
        }
        if (command == "help" || command == "--help" || command == "-h" || args.has("help")) {
            usage();
            return 0;
        }
        if (command == "info") return cmd_info(args);
        if (command == "verify") return cmd_verify(args);
        if (command == "tokenize") return cmd_tokenize(args);
        if (command == "run") return cmd_run(args);
        if (command == "bench") return cmd_bench(args);
        if (command == "ax") {
            if (!args.positional.empty()) return cmd_ax_model(args, args.positional[0]);
            return cmd_ax(args);
        }
        if (command == "kv") return cmd_kv(args);
        if (command == "box") return cmd_box(args);
        if (command == "ui") {
            StudioOptions so;
            so.host = args.get("host", so.host);
            so.port = static_cast<int>(args.get_int("port", so.port));
            so.home = args.get("home", so.home);
            so.models_dir = args.get("models", so.models_dir);
            so.kv_quant = args.get("kv-quant", so.kv_quant);
            so.kv_group = static_cast<int>(args.get_int("kv-group", so.kv_group));
            so.quant = args.get("quant", so.quant);
            so.ctx = static_cast<int>(args.get_int("ctx", so.ctx));
            so.open_browser = args.has("open");
            so.autoload = !args.has("no-autoload");
            so.self = plat::executable_path();
            return run_studio(so);
        }
        if (command == "mcp") {
            McpOptions mo;
            mo.home = args.get("home");
            mo.models_dir = args.get("models");
            return run_mcp_stdio(mo);
        }
        if (command == "convert") return cmd_convert(args);
        if (command == "demo") return cmd_demo(args);
        if (command == "compare") return cmd_compare(args);
        if (command == "compress") return cmd_compress(args);
        if (command == "perplex") return cmd_perplex(args);
        if (command == "logits") return cmd_logits(args);
        std::cerr << "vic: unknown command '" << command << "'\n\n";
        usage();
        return 1;
    } catch (const NotAVicModelError& e) {
        std::cerr << "vic: not a .vic model: " << e.what() << "\n";
        return 2;
    } catch (const RuntimeLockError& e) {
        std::cerr << "vic: runtime lock: " << e.what() << "\n";
        return 3;
    } catch (const UnsupportedModelError& e) {
        std::cerr << "vic: unsupported model: " << e.what() << "\n";
        return 4;
    } catch (const CorruptModelError& e) {
        std::cerr << "vic: corrupt model: " << e.what() << "\n";
        return 5;
    } catch (const std::exception& e) {
        std::cerr << "vic: error: " << e.what() << "\n";
        return 1;
    }
}
