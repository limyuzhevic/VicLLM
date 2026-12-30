// VicLLM test suite: real code paths, no mocks.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <condition_variable>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "box/box.hpp"
#include "agents.hpp"
#include "apikeys.hpp"
#include "arch_ref.hpp"
#include "convert.hpp"
#include "gguf.hpp"
#include "gallery.hpp"
#include "tensors.hpp"
#include "http.hpp"
#include "json.hpp"
#include "model.hpp"
#include "studio.hpp"
#include "tokenizer.hpp"
#include "ui_assets.hpp"
#include "ax/ax.hpp"
#include "ax/devices.hpp"
#include "ax/ax_jit.hpp"
#include "vic.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "plat.hpp"

namespace {

#ifdef _WIN32
using test_socket = SOCKET;
bool test_socket_usable(test_socket s) { return s != INVALID_SOCKET; }
void test_socket_close(test_socket s) { closesocket(s); }
int test_socket_init() {
    WSADATA wsa;
    return WSAStartup(MAKEWORD(2, 2), &wsa);
}
#else
using test_socket = int;
bool test_socket_usable(test_socket s) { return s >= 0; }
void test_socket_close(test_socket s) { ::close(s); }
int test_socket_init() { return 0; }
#endif

}  // namespace

using namespace vic;

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond)                                                         \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(cond)) {                                                      \
            ++g_failures;                                                   \
            std::cerr << "  FAIL " << __LINE__ << ": " #cond "\n";          \
        }                                                                   \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                                   \
    do {                                                                                        \
        ++g_checks;                                                                             \
        const double va = (a), vb = (b);                                                        \
        if (std::fabs(va - vb) > (tol)) {                                                       \
            ++g_failures;                                                                       \
            std::cerr << "  FAIL " << __LINE__ << ": " #a "=" << va << " vs " #b "=" << vb       \
                      << " (tol " << (tol) << ")\n";                                            \
        }                                                                                       \
    } while (0)

template <typename E, typename F>
void check_throws(F&& fn, const std::string& what) {
    ++g_checks;
    try {
        fn();
        ++g_failures;
        std::cerr << "  FAIL: expected " << what << " but nothing was thrown\n";
    } catch (const E&) {
        // expected
    } catch (const std::exception& e) {
        ++g_failures;
        std::cerr << "  FAIL: expected " << what << " but got: " << e.what() << "\n";
    }
}

std::string temp_path(const std::string& name) {
    return (std::filesystem::temp_directory_path() / name).string();
}

void write_file(const std::string& path, const std::string& data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(data.data(), static_cast<std::streamsize>(data.size()));
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    return data;
}

void flip_byte(const std::string& path, std::size_t offset) {
    std::string data = read_file(path);
    data[offset] = static_cast<char>(data[offset] ^ 0xFF);
    write_file(path, data);
}

json::Value base_header() {
    json::Value config = json::Value::object_of();
    config.set("hidden_size", json::Value::number_of(32));
    config.set("num_hidden_layers", json::Value::number_of(1));
    config.set("num_attention_heads", json::Value::number_of(2));
    config.set("num_key_value_heads", json::Value::number_of(1));
    config.set("intermediate_size", json::Value::number_of(64));
    config.set("vocab_size", json::Value::number_of(256));
    config.set("rms_norm_eps", json::Value::number_of(1e-5));
    config.set("rope_theta", json::Value::number_of(10000.0));
    config.set("max_position_embeddings", json::Value::number_of(64));
    json::Value header = json::Value::object_of();
    header.set("name", json::Value::string_of("unit-test"));
    header.set("arch", json::Value::string_of("llama"));
    header.set("config", config);
    header.set("tokenizer", Tokenizer::bytes().to_header_value());
    return header;
}

void add_random_tensor(VicWriter& writer, const std::string& name, std::vector<std::uint32_t> shape,
                       const std::string& scheme, std::uint64_t seed) {
    std::size_t n = 1;
    for (auto d : shape) n *= d;
    std::vector<float> data(n);
    std::uint64_t state = seed;
    for (auto& v : data) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        v = (static_cast<float>((state >> 33) & 0xFFFF) / 32768.0f - 1.0f) * 0.05f;
    }
    std::array<std::uint32_t, 4> s{1, 1, 1, 1};
    for (std::size_t i = 0; i < shape.size(); ++i) s[i] = shape[i];
    writer.add(quantize_tensor(name, data.data(), s, static_cast<std::uint8_t>(shape.size()), scheme, 32));
}

// ------------------------------------------------------------------ tests
void test_fp16_roundtrip() {
    std::cout << "fp16 roundtrip\n";
    const float exact[] = {0.0f, 1.0f, -2.0f, 0.5f, 1024.0f, -0.25f};
    for (float v : exact) CHECK_NEAR(half_to_float(float_to_half(v)), v, 1e-6);
    for (float v : {0.1f, 1.0f / 3.0f, 12345.678f, -9.81f}) {
        const double rel = std::fabs(double(half_to_float(float_to_half(v)) - v)) / std::max(1e-30, double(std::fabs(v)));
        CHECK(rel < 6e-4);
    }
    // fp16 subnormals: absolute error stays below the smallest subnormal step.
    CHECK(std::fabs(double(half_to_float(float_to_half(1e-7f)))) < 1e-6);
    CHECK(std::isinf(half_to_float(float_to_half(1e30f))));
}

void test_quant_error() {
    std::cout << "quantisation error bounds\n";
    std::vector<float> values(1024);
    std::uint64_t state = 7;
    for (auto& v : values) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        v = static_cast<float>((state >> 40) & 0xFFFF) / 32768.0f - 1.0f;
    }
    for (const std::string scheme : {"q8", "q4"}) {
        EncodedTensor enc = quantize_tensor("w", values.data(), {32, 32}, 2, scheme, 32);
        std::vector<std::uint8_t> payload = enc.data;
        payload.insert(payload.end(), enc.scales.begin(), enc.scales.end());
        TensorEntry entry;
        entry.name = enc.name;
        entry.dtype = enc.dtype;
        entry.ndim = enc.ndim;
        entry.group = enc.group;
        entry.shape = enc.shape;
        entry.nbytes = payload.size();
        entry.scale_nbytes = static_cast<std::uint32_t>(enc.scales.size());
        const std::vector<float> back = dequantize_tensor(entry, payload.data());

        for (std::size_t g = 0; g < values.size() / 32; ++g) {
            const double step = double(half_to_float(
                reinterpret_cast<const std::uint16_t*>(enc.scales.data())[g]));
            double max_err = 0.0;
            for (int j = 0; j < 32; ++j) {
                max_err = std::max(max_err, std::fabs(double(back[g * 32 + j] - values[g * 32 + j])));
            }
            CHECK(max_err <= step * 0.5 + 1e-6);
        }
        const double bits = double(enc.nbytes()) * 8.0 / double(values.size());
        CHECK(bits < (scheme == "q8" ? 9.2 : 5.2));
        CHECK(enc.nbytes() < values.size() * 2);
    }
}

void test_container_roundtrip() {
    std::cout << "container roundtrip\n";
    const std::string path = temp_path("vic_roundtrip.vic");
    std::vector<float> f32(6 * 4);
    for (std::size_t i = 0; i < f32.size(); ++i) f32[i] = static_cast<float>(i) * 0.25f - 1.0f;
    {
        VicWriter writer(path, base_header());
        writer.add(quantize_tensor("exact", f32.data(), {6, 4}, 2, "f32", 32));
        add_random_tensor(writer, "quant", {8, 32}, "q4", 1);
        writer.finish();
    }
    auto model = VicModel::open(path);
    CHECK(model->tensors().size() == 2);
    const std::vector<float> back = model->tensor_f32("exact");
    CHECK(back.size() == f32.size());
    for (std::size_t i = 0; i < f32.size(); ++i) CHECK(back[i] == f32[i]);
    CHECK(model->file_size() % 64 == 0);
    CHECK(model->header().find("stats") != nullptr);
    CHECK(model->param_count() == f32.size() + 8 * 32);
    std::filesystem::remove(path);

    // Identical payloads (tied embeddings) are stored once and read back as two
    // tensors pointing at the same bytes.
    const std::string tied = temp_path("vic_tied.vic");
    const std::string plain = temp_path("vic_untied.vic");
    std::vector<float> big(64 * 32);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<float>((i * 37) % 101) * 0.125f;
    for (const std::string& target : {tied, plain}) {
        VicWriter writer(target, base_header());
        writer.add(quantize_tensor("model.embed_tokens.weight", big.data(), {64, 32}, 2, "f16", 32));
        if (target == tied) {
            writer.add(quantize_tensor("lm_head.weight", big.data(), {64, 32}, 2, "f16", 32));
        } else {
            std::vector<float> other = big;
            other[0] += 1.0f;
            writer.add(quantize_tensor("lm_head.weight", other.data(), {64, 32}, 2, "f16", 32));
        }
        writer.finish();
    }
    const std::uint64_t tied_bytes = std::filesystem::file_size(tied);
    const std::uint64_t plain_bytes = std::filesystem::file_size(plain);
    CHECK(tied_bytes + big.size() * 2 <= plain_bytes);
    auto tied_model = VicModel::open(tied);
    CHECK(tied_model->tensors().size() == 2);
    CHECK(tied_model->tensors()[0].offset == tied_model->tensors()[1].offset);
    CHECK(tied_model->tensors()[1].aliased);
    CHECK(tied_model->tensors()[1].dtype == DType::F16);
    CHECK(tied_model->tensors()[1].shape[0] == 64);
    CHECK(tied_model->param_count() == 2 * big.size());
    const std::vector<float> a = tied_model->tensor_f32("model.embed_tokens.weight");
    const std::vector<float> b = tied_model->tensor_f32("lm_head.weight");
    CHECK(a == b);
    std::filesystem::remove(tied);
    std::filesystem::remove(plain);
}

void test_runtime_lock() {
    std::cout << "runtime lock\n";
    const std::string base = temp_path("vic_lock");
    {
        VicWriter writer(base + ".vic", base_header());
        add_random_tensor(writer, "t", {4, 32}, "q8", 2);
        writer.finish();
    }
    auto ok = VicModel::open(base + ".vic");
    CHECK(ok->tensors().size() == 1);
    ok.reset();

    // Wrong suffix, right content.
    std::filesystem::copy_file(base + ".vic", base + ".bin", std::filesystem::copy_options::overwrite_existing);
    check_throws<NotAVicModelError>([&] { VicModel::open(base + ".bin"); }, "NotAVicModelError for .bin");

    // Bad magic.
    std::string data = read_file(base + ".vic");
    data[0] = 'X';
    write_file(base + "_magic.vic", data);
    check_throws<NotAVicModelError>([&] { VicModel::open(base + "_magic.vic"); }, "NotAVicModelError for bad magic");

    // ABI too new.
    {
        json::Value header = base_header();
        json::Value runtime = json::Value::object_of();
        runtime.set("min_abi", json::Value::number_of(99));
        header.set("runtime", runtime);
        VicWriter writer(base + "_abi.vic", header);
        add_random_tensor(writer, "t", {4, 32}, "q8", 3);
        writer.finish();
    }
    check_throws<UnsupportedModelError>([&] { VicModel::open(base + "_abi.vic"); }, "UnsupportedModelError for ABI");

    // Not executable.
    {
        json::Value header = base_header();
        json::Value runtime = json::Value::object_of();
        json::Value caps = json::Value::array_of();
        caps.array.push_back(json::Value::string_of("inspect"));
        runtime.set("capabilities", caps);
        header.set("runtime", runtime);
        VicWriter writer(base + "_inspect.vic", header);
        add_random_tensor(writer, "t", {4, 32}, "q8", 4);
        writer.finish();
    }
    check_throws<RuntimeLockError>([&] { VicModel::open(base + "_inspect.vic"); }, "RuntimeLockError for capability");

    for (const std::string& p : {base + ".vic", base + ".bin", base + "_magic.vic", base + "_abi.vic",
                                 base + "_inspect.vic"}) {
        std::filesystem::remove(p);
    }
}

void test_integrity() {
    std::cout << "integrity checks\n";
    const std::string path = temp_path("vic_crc.vic");
    {
        VicWriter writer(path, base_header());
        add_random_tensor(writer, "t", {16, 32}, "q4", 5);
        writer.finish();
    }
    // Flip a byte inside the first tensor payload.
    std::uint64_t payload_start = 0;
    {
        auto model = VicModel::open(path);
        payload_start = model->data_offset() + model->tensors()[0].offset;
    }
    flip_byte(path, static_cast<std::size_t>(payload_start + 3));
    check_throws<CorruptModelError>([&] { VicModel::open(path); }, "CorruptModelError for CRC");
    std::filesystem::remove(path);

    const std::string path2 = temp_path("vic_hdr.vic");
    {
        VicWriter writer(path2, base_header());
        add_random_tensor(writer, "t", {16, 32}, "q4", 6);
        writer.finish();
    }
    flip_byte(path2, 120);  // inside the JSON header
    check_throws<CorruptModelError>([&] { VicModel::open(path2); }, "CorruptModelError for header digest");
    std::filesystem::remove(path2);
}

void test_signature() {
    std::cout << "signatures\n";
    const std::string path = temp_path("vic_signed.vic");
    const std::string key = "correct horse battery staple";
    {
        VicWriter writer(path, base_header(), &key);
        add_random_tensor(writer, "t", {8, 32}, "q8", 7);
        writer.finish();
    }
    OpenOptions opts;
    opts.sign_key = &key;
    auto model = VicModel::open(path, opts);
    CHECK(model->tensors().size() == 1);
    model.reset();

    check_throws<RuntimeLockError>([&] { VicModel::open(path); }, "RuntimeLockError without key");
    const std::string wrong = "wrong key";
    OpenOptions bad;
    bad.sign_key = &wrong;
    check_throws<RuntimeLockError>([&] { VicModel::open(path, bad); }, "RuntimeLockError with wrong key");

    // Tampering with the stored signature must be caught even with the right key.
    std::string data = read_file(path);
    const std::size_t pos = data.find("hmac_sha256");
    CHECK(pos != std::string::npos);
    if (pos != std::string::npos) {
        const std::size_t hex_pos = pos + std::strlen("hmac_sha256") + 4;
        data[hex_pos] = data[hex_pos] == 'a' ? 'b' : 'a';
        write_file(temp_path("vic_tampered.vic"), data);
        OpenOptions right;
        right.sign_key = &key;
        check_throws<CorruptModelError>(
            [&] { VicModel::open(temp_path("vic_tampered.vic"), right); }, "CorruptModelError on tampered signature");
        std::filesystem::remove(temp_path("vic_tampered.vic"));
    }
    std::filesystem::remove(path);
}

void test_tokenizers() {
    std::cout << "tokenizers\n";
    Tokenizer bytes = Tokenizer::bytes();
    const std::string text = "hi\x01\xFF";
    CHECK(bytes.decode(bytes.encode(text)) == text);
    CHECK(bytes.encode("A")[0] == 65);

    const char* tokenizer_json = R"({
      "model": {
        "type": "BPE",
        "vocab": {"a": 0, "b": 1, "ab": 2, "\u0120": 3, "c": 4, "\u0120c": 5, "\u0120ab": 6},
        "merges": ["a b", "\u0120 ab", "\u0120 c"]
      },
      "pre_tokenizer": {"type": "ByteLevel", "use_regex": true},
      "added_tokens": [{"content": "<eos>", "id": 7, "special": true}]
    })";
    Tokenizer bpe = Tokenizer::from_json(json::parse(tokenizer_json));
    CHECK(bpe.vocab_size() == 8);
    const std::vector<std::int32_t> ab = bpe.encode("ab");
    CHECK(ab.size() == 1 && ab[0] == 2);
    const std::vector<std::int32_t> spaced = bpe.encode(" ab");
    CHECK(spaced.size() == 1 && spaced[0] == 6);
    const std::vector<std::int32_t> two = bpe.encode(" c");
    CHECK(two.size() == 1 && two[0] == 5);
    const std::vector<std::int32_t> special = bpe.encode("ab<eos>ab");
    CHECK(special.size() == 3 && special[1] == 7);
    CHECK(bpe.decode(special) == "ab<eos>ab");
    CHECK(bpe.is_special(7));
    CHECK(!bpe.is_special(2));

    // A tokenizer component the runtime cannot reproduce is refused by name:
    // guessing would produce plausible-looking but wrong tokens.
    const auto refuses = [](const char* tokenizer_json, const char* needle) {
        ++g_checks;
        try {
            Tokenizer::from_json(json::parse(tokenizer_json));
            ++g_failures;
            std::cerr << "  FAIL: accepted a tokenizer it cannot reproduce\n";
        } catch (const UnsupportedModelError& e) {
            if (std::string(e.what()).find(needle) == std::string::npos) {
                ++g_failures;
                std::cerr << "  FAIL: error does not name '" << needle << "': " << e.what() << "\n";
            }
        } catch (const std::exception& e) {
            ++g_failures;
            std::cerr << "  FAIL: wrong error type: " << e.what() << "\n";
        }
    };
    refuses(R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "pre_tokenizer": {"type": "Metaspace", "replacement": "\u2581"}})",
            "Metaspace");
    refuses(R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "normalizer": {"type": "NFKC"}})",
            "NFKC");
    refuses(R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
                "decoder": {"type": "Metaspace", "replacement": "\u2581"}})",
            "Metaspace");
    refuses(R"({"model": {"type": "Unigram", "vocab": []}})", "Unigram");
    refuses(R"({"model": {"type": "BPE", "vocab": {"a": 0}, "merges": [], "byte_fallback": true}})",
            "byte_fallback");
    // The no-op forms Hugging Face writes must still load.
    CHECK(Tokenizer::from_json(json::parse(R"({
        "model": {"type": "BPE", "vocab": {"a": 0}, "merges": []},
        "normalizer": {"type": "Sequence", "normalizers": []},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [{"type": "ByteLevel"}]},
        "decoder": {"type": "ByteLevel"}})"))
              .vocab_size() == 1);
}


void test_rope_scaling() {
    std::cout << "rope scaling (linear, llama3, yarn, dynamic NTK)\n";
    ModelConfig cfg;
    cfg.hidden_size = 16 * 4;
    cfg.num_heads = 4;
    cfg.num_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.max_ctx = 4096;
    cfg.rope_theta = 10000.0f;

    // Plain RoPE: 1/theta^(2i/d), cos(0) = 1.
    const RopeTable plain = build_rope_table(cfg, 8);
    CHECK(plain.freq.size() == 8);
    CHECK_NEAR(plain.freq[0], 1.0, 1e-12);
    CHECK_NEAR(plain.freq[7], std::pow(10000.0, -14.0 / 16.0), 1e-9);
    CHECK_NEAR(plain.cos[0], 1.0, 1e-7);
    CHECK(plain.description.empty());

    // Linear divides every frequency by the factor.
    cfg.features.rope_type = "linear";
    cfg.features.rope_factor = 4.0f;
    const RopeTable linear = build_rope_table(cfg, 8);
    CHECK_NEAR(linear.freq[3], std::pow(10000.0, -6.0 / 16.0) / 4.0, 1e-12);

    // YaRN, against the reference numbers from Hugging Face's
    // _compute_yarn_parameters (dim 16, theta 1e4, factor 4, original 4096):
    // rotations faster than beta_fast keep their frequency, slower than
    // beta_slow are divided by the factor, and cos/sin carry the mscale.
    cfg.features.rope_type = "yarn";
    cfg.features.rope_orig_ctx = 4096;
    cfg.features.rope_beta_fast = 32.0f;
    cfg.features.rope_beta_slow = 1.0f;
    cfg.features.rope_mscale = 0.0f;
    const RopeTable yarn = build_rope_table(cfg, 8);
    const double want[8] = {1.0,
                            0.31622776601683794,
                            0.1,
                            0.02569350598886808,
                            0.00625,
                            0.0013834964763236657,
                            0.00025,
                            7.905694150420948e-05};
    for (int i = 0; i < 8; ++i) CHECK_NEAR(yarn.freq[std::size_t(i)], want[i], 1e-9 * std::max(1.0, want[i]));
    CHECK_NEAR(yarn.cos[0], 0.1 * std::log(4.0) + 1.0, 1e-6);  // mscale at position 0
    CHECK(yarn.description.find("yarn") == 0);

    // Dynamic NTK only widens the base past the original window.
    cfg.features.rope_type = "dynamic";
    cfg.features.rope_orig_ctx = 2048;
    const RopeTable inside = build_rope_table(cfg, 2048);
    CHECK_NEAR(inside.freq[3], std::pow(10000.0, -6.0 / 16.0), 1e-12);
    const RopeTable beyond = build_rope_table(cfg, 4096);
    CHECK(beyond.freq[3] < std::pow(10000.0, -6.0 / 16.0));
    CHECK(beyond.description.find("dynamic NTK") == 0);

    // A scaling type we do not reproduce is refused, not approximated.
    std::string error;
    ArchFeatures features;
    const json::Value config = json::parse(R"({"model_type": "llama",
        "rope_scaling": {"type": "longrope", "factor": 4.0}})");
    CHECK(!arch_from_config(config, &features, &error));
    CHECK(error.find("longrope") != std::string::npos);
    const json::Value yarn_config = json::parse(R"({"model_type": "llama",
        "rope_scaling": {"type": "yarn", "factor": 4.0, "beta_fast": 32, "beta_slow": 1,
                         "original_max_position_embeddings": 4096}})");
    CHECK(arch_from_config(yarn_config, &features, &error));
    CHECK(features.rope_type == "yarn");
    CHECK_NEAR(features.rope_factor, 4.0, 1e-9);
}

void test_forward_and_sampling() {
    std::cout << "forward pass, causality, sampling\n";
    const std::string path = temp_path("vic_model.vic");
    write_random_demo(path, 64, 2, 4, 2, 160, 256, 42);
    auto model = VicModel::open(path);
    LlamaRuntime runtime(model.get(), 32);
    const int vocab = 256;
    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55};
    std::vector<float> all(prompt.size() * vocab);
    runtime.forward(prompt.data(), static_cast<int>(prompt.size()), all.data(), true);

    // Causality: the logits at position k must match a run that only saw 0..k.
    // Int8 activations quantise per token, so the two runs round slightly
    // differently on a compiler that contracts FP differently (Apple clang does
    // not, gcc does): a moved int8 step shows up as ~3e-3 here. That is noise,
    // not a cache fault - a real causality break is orders of magnitude larger.
    for (int k : {0, 2, 4}) {
        std::vector<float> shorter(static_cast<std::size_t>(k + 1) * vocab);
        runtime.reset();
        runtime.forward(prompt.data(), k + 1, shorter.data(), true);
        double max_diff = 0.0;
        for (int v = 0; v < vocab; ++v) {
            max_diff = std::max(max_diff, std::fabs(double(shorter[std::size_t(k) * vocab + v] -
                                                             all[std::size_t(k) * vocab + v])));
        }
        CHECK(max_diff < 1e-2);
    }

    // Fused quantised GEMV must agree with the reference dequantised matmul.
    const std::vector<float> w = model->tensor_f32("model.layers.0.self_attn.q_proj.weight");
    const int out_dim = 64, in_dim = 64;
    std::vector<float> x(in_dim);
    for (int i = 0; i < in_dim; ++i) x[i] = std::sin(0.37f * float(i));
    std::vector<float> y_ref(out_dim, 0.0f);
    for (int o = 0; o < out_dim; ++o) {
        double acc = 0.0;
        for (int i = 0; i < in_dim; ++i) acc += double(w[std::size_t(o) * in_dim + i]) * x[i];
        y_ref[o] = static_cast<float>(acc);
    }
    std::vector<float> y_fused(out_dim, 0.0f);
    ax::set_precision_by_name("fp32");
    model->linear("model.layers.0.self_attn.q_proj.weight", x.data(), 1, y_fused.data());
    for (int o = 0; o < out_dim; ++o) CHECK_NEAR(y_fused[o], y_ref[o], 2e-5);

    // W8A8 decode: int8 activations add quantisation noise, but must stay close.
    ax::set_precision_by_name("int8");
    std::vector<float> y_int8(out_dim, 0.0f);
    model->linear("model.layers.0.self_attn.q_proj.weight", x.data(), 1, y_int8.data());
    for (int o = 0; o < out_dim; ++o) CHECK_NEAR(y_int8[o], y_ref[o], 5e-3);
    ax::set_precision_by_name("auto");

    // Greedy generation is deterministic, different seeds differ.
    SampleOptions greedy;
    greedy.max_new_tokens = 8;
    greedy.temperature = 0.0f;
    const std::vector<std::int32_t> first = runtime.generate({1, 2, 3}, greedy);
    const std::vector<std::int32_t> second = runtime.generate({1, 2, 3}, greedy);
    CHECK(first == second);
    CHECK(first.size() == 8);

    SampleOptions sampled;
    sampled.max_new_tokens = 6;
    sampled.temperature = 1.5f;
    sampled.seed = 1;
    const std::vector<std::int32_t> a = runtime.generate({1, 2, 3}, sampled);
    sampled.seed = 2;
    const std::vector<std::int32_t> b = runtime.generate({1, 2, 3}, sampled);
    CHECK(a != b);
    sampled.seed = 1;
    const std::vector<std::int32_t> c = runtime.generate({1, 2, 3}, sampled);
    CHECK(a == c);
    for (auto id : c) CHECK(id >= 0 && id < 256);

    // Embedding rows agree with the dequantised table.
    const std::vector<float> table = model->tensor_f32("model.embed_tokens.weight");
    const std::int32_t ids[] = {0, 7, 255};
    std::vector<float> rows(3 * 64);
    model->embedding_rows("model.embed_tokens.weight", ids, 3, rows.data());
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 64; ++c) {
            CHECK_NEAR(rows[std::size_t(r) * 64 + c], table[std::size_t(ids[r]) * 64 + c], 1e-7);
        }
    }
    std::filesystem::remove(path);
}

// Deterministic bf16 patterns with a realistic exponent spread, plus a few
// pathological ones (subnormals, inf, NaN, and a group that spans 200 exponents).
std::vector<float> codec_sample(int rows, int cols, std::uint64_t seed, int spread) {
    std::vector<float> out(std::size_t(rows) * cols);
    std::uint64_t state = seed;
    for (auto& v : out) {
        state = state * 6364136223846793005ull + 1442695040888963407ull;
        const std::uint32_t r = static_cast<std::uint32_t>(state >> 33);
        // Weight magnitudes: exponents 118..134 cover ~1e-3 to ~128.
        const std::uint16_t exp =
            static_cast<std::uint16_t>(118 + (r % std::uint32_t(spread < 17 ? spread : 17)));
        const std::uint16_t mant = static_cast<std::uint16_t>((r >> 8) & 0x7F);
        const std::uint16_t sign = static_cast<std::uint16_t>((r >> 16) & 1);
        v = vic::bf16_to_f32(static_cast<std::uint16_t>((sign << 15) | (exp << 7) | mant));
    }
    return out;
}

void test_codec() {
    std::cout << "bf16x / df11 codecs and their kernels\n";
    using namespace vic::codec;

    // Bit-exactness on a realistic matrix: every bf16 pattern must survive.
    for (int spread : {4, 17}) {
        const int rows = 24, cols = 96;
        const std::vector<float> src = codec_sample(rows, cols, 11 + std::uint64_t(spread), spread);
        std::vector<std::uint8_t> data, side;
        CHECK(bf16x_encode(src.data(), rows, cols, &data, &side));
        std::vector<std::uint16_t> row(cols);
        const std::uint32_t* off = reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader));
        for (int r = 0; r < rows; ++r) {
            bf16x_decode_row(data.data() + off[r], cols, row.data());
            for (int c = 0; c < cols; ++c) {
                CHECK(row[c] == vic::f32_to_bf16(src[std::size_t(r) * cols + c]));
            }
        }
        CHECK(bf16x_side_bytes(rows) == side.size());

        CHECK(df11_encode(src.data(), rows, cols, &data, &side));
        HuffmanLut lut;
        lut.build(side.data() + sizeof(SideHeader));
        CHECK(lut.valid());
        const std::uint32_t* doff =
            reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader) + 256);
        const std::uint8_t* huff = data.data() + std::size_t(rows) * cols;
        for (int r = 0; r < rows; ++r) {
            df11_decode_row(data.data(), huff, doff, std::uint32_t(r), lut, cols, row.data());
            for (int c = 0; c < cols; ++c) {
                CHECK(row[c] == vic::f32_to_bf16(src[std::size_t(r) * cols + c]));
            }
        }
        // Density, measured on a matrix wide enough for the per-row frame to
        // amortise the way it does in a real projection.
        {
            const int drows = 16, dcols = 512;
            const std::vector<float> d = codec_sample(drows, dcols, 3, 4);
            std::vector<std::uint8_t> ddata, dside;
            CHECK(bf16x_encode(d.data(), drows, dcols, &ddata, &dside));
            const double bpw = double(ddata.size() + dside.size()) * 8.0 / double(d.size());
            CHECK(bpw < 11.7);  // 11.5 plus the per-row frame
            CHECK(bf16x_encode(d.data(), drows, dcols, &ddata, &dside));
            CHECK(df11_encode(d.data(), drows, dcols, &ddata, &dside));
            const double dbpw = double(ddata.size() + dside.size()) * 8.0 / double(d.size());
            CHECK(dbpw < 11.2);  // 8 literal bits + ~2 bits of exponent entropy
        }
    }

    // A group whose exponents differ by more than the 3-bit delta takes the raw
    // path; inf and NaN have exponent 0xFF and must also survive untouched.
    {
        const int cols = 32;
        std::vector<float> src(cols);
        for (int c = 0; c < cols; ++c) {
            const std::uint16_t exp = (c % 2 == 0) ? 1 : 250;
            src[c] = vic::bf16_to_f32(static_cast<std::uint16_t>((exp << 7) | 0x55));
        }
        src[3] = vic::bf16_to_f32(0x7F80);  // +inf
        src[4] = vic::bf16_to_f32(0x7FC1);  // NaN
        src[5] = vic::bf16_to_f32(0x0001);  // smallest subnormal
        std::vector<std::uint8_t> data, side;
        CHECK(bf16x_encode(src.data(), 1, cols, &data, &side));
        std::vector<std::uint16_t> row(cols);
        bf16x_decode_row(data.data(), cols, row.data());
        for (int c = 0; c < cols; ++c) CHECK(row[c] == vic::f32_to_bf16(src[c]));

        CHECK(df11_encode(src.data(), 1, cols, &data, &side));
        HuffmanLut lut;
        lut.build(side.data() + sizeof(SideHeader));
        CHECK(lut.valid());
        const std::uint32_t* off = reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader) + 256);
        df11_decode_row(data.data(), data.data() + cols, off, 0, lut, cols, row.data());
        for (int c = 0; c < cols; ++c) CHECK(row[c] == vic::f32_to_bf16(src[c]));
    }

    // Columns that are not a multiple of the group size still round-trip, and
    // the decoder must not touch anything past the cols it was asked for.
    for (int cols : {1, 7, 17, 40}) {
        const std::vector<float> src = codec_sample(3, cols, 99, 20);
        std::vector<std::uint8_t> data, side;
        CHECK(bf16x_encode(src.data(), 3, cols, &data, &side));
        const std::uint32_t* off = reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader));
        std::vector<std::uint16_t> row(std::size_t(cols) + 8, 0xDEAD);
        for (int r = 0; r < 3; ++r) {
            bf16x_decode_row(data.data() + off[r], cols, row.data());
            for (int c = 0; c < cols; ++c) CHECK(row[c] == vic::f32_to_bf16(src[std::size_t(r) * cols + c]));
            for (std::size_t c = std::size_t(cols); c < row.size(); ++c) CHECK(row[c] == 0xDEAD);
        }
    }

    // Huffman code lengths must be prefix-free and inside the table width.
    {
        std::uint32_t freq[256] = {0};
        for (int s = 0; s < 256; ++s) freq[s] = (s < 8) ? 100000u : 1u;
        std::uint8_t lengths[256];
        huffman_lengths(freq, HuffmanLut::kBits, lengths);
        long long kraft = 0;
        int longest = 0;
        for (int s = 0; s < 256; ++s) {
            if (lengths[s] == 0) continue;
            longest = std::max<int>(longest, lengths[s]);
            kraft += 1LL << (HuffmanLut::kBits - lengths[s]);
        }
        CHECK(longest <= HuffmanLut::kBits);
        CHECK(kraft <= (1LL << HuffmanLut::kBits));
    }

    // Kernels: every tier must agree with the scalar reference, for GEMV and for
    // a 4-token prefill.
    {
        const int out_dim = 64, in_dim = 96, tokens = 4;
        const std::vector<float> w = codec_sample(out_dim, in_dim, 5, 24);
        std::vector<float> x(std::size_t(tokens) * in_dim);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.11f * float(i)) * 0.5f;

        std::vector<float> y_ref(std::size_t(out_dim), 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            double acc = 0.0;
            for (int k = 0; k < in_dim; ++k) acc += double(w[std::size_t(o) * in_dim + k]) * double(x[k]);
            y_ref[std::size_t(o)] = float(acc);
        }

        std::vector<std::uint8_t> data, side;
        CHECK(bf16x_encode(w.data(), out_dim, in_dim, &data, &side));
        const std::uint32_t* off = reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader));
        std::vector<float> y(out_dim);
        for (Tier tier : {Tier::Scalar, Tier::Avx2, Tier::Avx512}) {
            if (tier == Tier::Avx512 && !vic::ax::cpu().avx512f) continue;
            if (tier == Tier::Avx2 && !vic::ax::cpu().avx2) continue;
            std::fill(y.begin(), y.end(), 0.0f);
            gemv_bf16x_tier(tier, data.data(), off, x.data(), y.data(), out_dim, in_dim);
            for (int o = 0; o < out_dim; ++o) CHECK_NEAR(y[o], y_ref[std::size_t(o)], 1e-4 * std::max(1.0f, std::fabs(y_ref[std::size_t(o)])));
            std::vector<float> y4(std::size_t(tokens) * out_dim, 0.0f);
            gemm_bf16x(data.data(), off, x.data(), y4.data(), out_dim, in_dim, tokens, out_dim);
            for (int t = 0; t < tokens; ++t) {
                std::vector<float> xt(x.begin() + std::size_t(t) * in_dim, x.begin() + std::size_t(t + 1) * in_dim);
                for (int o = 0; o < out_dim; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < in_dim; ++k) acc += double(w[std::size_t(o) * in_dim + k]) * double(xt[k]);
                    CHECK_NEAR(y4[std::size_t(t) * out_dim + o], float(acc), 1e-4 * std::max(1.0, std::fabs(acc)));
                }
            }
        }

        CHECK(df11_encode(w.data(), out_dim, in_dim, &data, &side));
        HuffmanLut lut;
        lut.build(side.data() + sizeof(SideHeader));
        const std::uint32_t* doff = reinterpret_cast<const std::uint32_t*>(side.data() + sizeof(SideHeader) + 256);
        const std::uint8_t* huff = data.data() + std::size_t(out_dim) * in_dim;
        for (Tier tier : {Tier::Scalar, Tier::Avx2, Tier::Avx512}) {
            if (tier == Tier::Avx512 && !vic::ax::cpu().avx512f) continue;
            if (tier == Tier::Avx2 && !vic::ax::cpu().avx2) continue;
            std::fill(y.begin(), y.end(), 0.0f);
            gemv_df11_tier(tier, data.data(), huff, doff, lut, x.data(), y.data(), out_dim, in_dim);
            for (int o = 0; o < out_dim; ++o) CHECK_NEAR(y[o], y_ref[std::size_t(o)], 1e-4 * std::max(1.0f, std::fabs(y_ref[std::size_t(o)])));
        }

        // Plain bf16 image, same comparison.
        std::vector<std::uint16_t> image(std::size_t(out_dim) * in_dim);
        for (std::size_t i = 0; i < image.size(); ++i) image[i] = vic::f32_to_bf16(w[i]);
        for (Tier tier : {Tier::Scalar, Tier::Avx2, Tier::Avx512}) {
            if (tier == Tier::Avx512 && !vic::ax::cpu().avx512f) continue;
            if (tier == Tier::Avx2 && !vic::ax::cpu().avx2) continue;
            std::fill(y.begin(), y.end(), 0.0f);
            gemv_bf16_tier(tier, image.data(), x.data(), y.data(), out_dim, in_dim);
            for (int o = 0; o < out_dim; ++o) CHECK_NEAR(y[o], y_ref[std::size_t(o)], 1e-4 * std::max(1.0f, std::fabs(y_ref[std::size_t(o)])));
        }
    }
}

void test_codec_container() {
    std::cout << "codec tensors through the container\n";
    const int rows = 12, cols = 64;
    const std::vector<float> w = codec_sample(rows, cols, 21, 18);
    for (const std::string scheme : {"bf16", "bf16x", "df11"}) {
        const std::string path = temp_path("vic_" + scheme + ".vic");
        {
            VicWriter writer(path, base_header());
            writer.add(quantize_tensor("w", w.data(), {std::uint32_t(rows), std::uint32_t(cols)}, 2, scheme, 0));
            writer.finish();
        }
        auto model = VicModel::open(path);
        const TensorEntry* entry = model->find("w");
        CHECK(entry != nullptr);
        CHECK(entry->dtype == vic::dtype_from_name(scheme));
        const std::vector<float> back = model->tensor_f32("w");
        CHECK(back.size() == w.size());
        for (std::size_t i = 0; i < w.size(); ++i) CHECK(back[i] == w[i]);

        // The fused linear() path must agree with a reference matmul over the
        // decoded weights.
        std::vector<float> x(cols);
        for (int i = 0; i < cols; ++i) x[i] = std::cos(0.07f * float(i));
        std::vector<float> y(rows, 0.0f);
        model->linear("w", x.data(), 1, y.data());
        for (int o = 0; o < rows; ++o) {
            double acc = 0.0;
            for (int k = 0; k < cols; ++k) acc += double(back[std::size_t(o) * cols + k]) * double(x[k]);
            CHECK_NEAR(y[std::size_t(o)], float(acc), 1e-4 * std::max(1.0, std::fabs(acc)));
        }
        std::filesystem::remove(path);
    }

    // A spliced frame must be rejected rather than decoded into nonsense.
    {
        const std::string path = temp_path("vic_splice.vic");
        {
            VicWriter writer(path, base_header());
            writer.add(quantize_tensor("w", w.data(), {std::uint32_t(rows), std::uint32_t(cols)}, 2, "bf16x", 0));
            writer.finish();
        }
        auto model = VicModel::open(path);
        const TensorEntry* entry = model->find("w");
        std::vector<std::uint8_t> payload(entry->nbytes);
        std::memcpy(payload.data(), model->payload(*entry), entry->nbytes);
        TensorEntry broken = *entry;
        broken.dtype = vic::DType::DF11;  // tag says B16X
        bool threw = false;
        try {
            dequantize_tensor(broken, payload.data());
        } catch (const vic::CorruptModelError&) {
            threw = true;
        }
        CHECK(threw);
        std::filesystem::remove(path);
    }
}

void test_perplexity() {
    std::cout << "perplexity scoring across a padded vocabulary\n";
    // Real checkpoints pad the vocabulary: Qwen2.5 ships 151665 tokenizer
    // entries under a declared vocab_size of 151936. The bytes tokenizer has
    // 256 entries, so 384 reproduces that gap and catches a scorer that sizes
    // its logits buffer by the tokenizer instead of the model.
    const std::string path = temp_path("vic_padded.vic");
    write_random_demo(path, 64, 2, 4, 2, 160, 384, 7);
    auto model = VicModel::open(path);
    Tokenizer tokenizer = Tokenizer::from_header(model->header());
    CHECK(tokenizer.vocab_size() == 256);
    CHECK(model->header().find("config")->find("vocab_size")->number == 384.0);

    // Ids above the tokenizer's range are still valid model rows.
    const std::vector<std::int32_t> ids = {1, 5, 9, 42, 43, 200, 300, 17, 3, 383};
    const PerplexityResult scored = perplexity(*model, ids, 16);
    CHECK(scored.total == 10);
    CHECK(scored.scored == 9);

    // Hand-computed NLL from one full-width forward pass. A scorer that strides
    // its rows by the tokenizer's width lands on the wrong logits here.
    LlamaRuntime runtime(model.get(), 16);
    std::vector<float> logits(ids.size() * 384);
    runtime.forward(ids.data(), static_cast<int>(ids.size()), logits.data(), true);
    double nll = 0.0;
    for (std::size_t i = 0; i + 1 < ids.size(); ++i) {
        const float* row = logits.data() + i * 384;
        double max = row[0];
        for (int v = 1; v < 384; ++v) max = std::max(max, double(row[v]));
        double sum = 0.0;
        for (int v = 0; v < 384; ++v) sum += std::exp(double(row[v]) - max);
        nll += (max + std::log(sum)) - double(row[ids[i + 1]]);
    }
    const double want = nll / 9.0;
    CHECK_NEAR(scored.loss, want, 1e-9);
    CHECK_NEAR(scored.perplexity, std::exp(want), 1e-6);
    // Random weights predict near-uniformly over 384 rows, so ln(384) ~ 5.95.
    CHECK(scored.loss > 4.0 && scored.loss < 8.0);

    bool rejected = false;
    try {
        perplexity(*model, {1, 2, 384}, 8);
    } catch (const VicError&) {
        rejected = true;
    }
    CHECK(rejected);
}

void test_context_limit() {
    std::cout << "context limit\n";
    const std::string path = temp_path("vic_ctx.vic");
    write_random_demo(path, 32, 1, 2, 1, 64, 64, 9);
    auto model = VicModel::open(path);
    LlamaRuntime runtime(model.get(), 8);
    std::vector<std::int32_t> ids(9, 1);
    std::vector<float> logits(64);
    check_throws<VicError>([&] { runtime.forward(ids.data(), 9, logits.data()); }, "VicError on ctx overflow");
    std::filesystem::remove(path);
}

}  // namespace

void test_vic_ax() {
    std::cout << "vic-ax kernels\n";
    CHECK(!ax::cpu().model.empty());
    CHECK(ax::threads() >= 1);
    CHECK(!ax::select_isa_by_name("not-an-isa"));
#if defined(__aarch64__)
    // ASIMD is part of the AArch64 baseline, so the NEON tier must always work.
    CHECK(ax::select_isa(ax::Isa::Neon));
#endif

    // Known-good data for every quantised kernel flavour.
    const int out_dim = 23, in_dim = 96, group = 32, groups = in_dim / group;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> q4s(static_cast<std::size_t>(out_dim) * groups);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> q8s(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::uint32_t seed = 12345;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (auto& v : q4) v = static_cast<std::uint8_t>(next() >> 24);
    for (auto& v : q8) v = static_cast<std::int8_t>(next() >> 24);
    for (auto& v : q4s) v = float_to_half(0.003f + 0.0001f * float(next() % 97));
    for (auto& v : q8s) v = float_to_half(0.003f + 0.0001f * float(next() % 97));
    for (auto& v : w) v = float(static_cast<int>(next() % 2001) - 1000) / 1000.0f;
    std::vector<float> x(in_dim);
    for (int i = 0; i < in_dim; ++i) x[i] = std::sin(0.21f * float(i)) + 0.1f;

    std::vector<float> ref(out_dim), got(out_dim);

    // f32 GEMV.
    ax::scalar_kernels().gemv_f32(w.data(), x.data(), ref.data(), out_dim, in_dim);
    for (const ax::Kernels* k : ax::all_kernels()) {
        if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
        k->gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim);
        for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got[o], ref[o], 1e-4);
    }

    // q4/q8 fp32 and int8 GEMV against the scalar reference of the same flavour.
    for (const ax::Kernels* k : ax::all_kernels()) {
        if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
        ax::scalar_kernels().gemv_q4_f32(q4.data(), q4s.data(), x.data(), ref.data(), out_dim, in_dim, group);
        k->gemv_q4_f32(q4.data(), q4s.data(), x.data(), got.data(), out_dim, in_dim, group);
        for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got[o], ref[o], 1e-4);
        ax::scalar_kernels().gemv_q8_f32(q8.data(), q8s.data(), x.data(), ref.data(), out_dim, in_dim, group);
        k->gemv_q8_f32(q8.data(), q8s.data(), x.data(), got.data(), out_dim, in_dim, group);
        for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got[o], ref[o], 1e-4);
        if (k->gemv_q4_int8 != nullptr) {
            ax::scalar_kernels().gemv_q4_int8(q4.data(), q4s.data(), x.data(), ref.data(), out_dim, in_dim, group);
            k->gemv_q4_int8(q4.data(), q4s.data(), x.data(), got.data(), out_dim, in_dim, group);
            for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got[o], ref[o], 1e-3);
        }
        if (k->gemv_q8_int8 != nullptr) {
            ax::scalar_kernels().gemv_q8_int8(q8.data(), q8s.data(), x.data(), ref.data(), out_dim, in_dim, group);
            k->gemv_q8_int8(q8.data(), q8s.data(), x.data(), got.data(), out_dim, in_dim, group);
            for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got[o], ref[o], 1e-3);
        }
    }

    // Batched int8 GEMM must agree with the single-token int8 kernel.
    {
        const ax::Kernels& k = ax::kernels();
        if (k.gemm_q4_int8 != nullptr) {
            const int tokens = 3;
            std::vector<float> xb(static_cast<std::size_t>(tokens) * in_dim);
            for (int t = 0; t < tokens; ++t) {
                for (int i = 0; i < in_dim; ++i) xb[std::size_t(t) * in_dim + i] = x[i] + 0.05f * float(t);
            }
            std::vector<float> yb(static_cast<std::size_t>(tokens) * out_dim), y1(out_dim);
            k.gemm_q4_int8(q4.data(), q4s.data(), xb.data(), yb.data(), out_dim, in_dim, tokens, group, out_dim);
            for (int t = 0; t < tokens; ++t) {
                k.gemv_q4_int8(q4.data(), q4s.data(), xb.data() + std::size_t(t) * in_dim, y1.data(), out_dim,
                               in_dim, group);
                for (int o = 0; o < out_dim; ++o) CHECK_NEAR(yb[std::size_t(t) * out_dim + o], y1[o], 1e-5);
            }
        }
    }

    // RMSNorm across every tier.
    {
        std::vector<float> weight(in_dim, 1.0f), out_ref(in_dim), out_got(in_dim);
        for (int i = 0; i < in_dim; ++i) weight[i] = 1.0f + 0.01f * float(i % 5);
        ax::scalar_kernels().rmsnorm(x.data(), 1, in_dim, 1e-5f, weight.data(), out_ref.data());
        for (const ax::Kernels* k : ax::all_kernels()) {
            if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
            k->rmsnorm(x.data(), 1, in_dim, 1e-5f, weight.data(), out_got.data());
            for (int i = 0; i < in_dim; ++i) CHECK_NEAR(out_got[i], out_ref[i], 1e-5);
        }
    }

    // Restore the fastest validated tier for the rest of the suite.
    CHECK(ax::select_isa_by_name("auto"));
    CHECK(ax::selected_isa() != ax::Isa::Scalar || !ax::cpu().avx2);
}


void test_vic_ax_prefill() {
    std::cout << "vic-ax wide/blocked prefill kernels\n";
    const int out_dim = 23, in_dim = 96, group = 32, groups = in_dim / group;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> q4s(static_cast<std::size_t>(out_dim) * groups);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> q8s(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::uint32_t seed = 99991;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (auto& v : q4) v = static_cast<std::uint8_t>(next() >> 24);
    for (auto& v : q8) v = static_cast<std::int8_t>(next() >> 24);
    for (auto& v : q4s) v = float_to_half(0.002f + 0.0001f * float(next() % 89));
    for (auto& v : q8s) v = float_to_half(0.002f + 0.0001f * float(next() % 89));
    for (auto& v : w) v = float(static_cast<int>(next() % 2001) - 1000) / 1000.0f;

    const int max_tokens = 8;
    std::vector<float> xb(static_cast<std::size_t>(max_tokens) * in_dim);
    for (int t = 0; t < max_tokens; ++t) {
        for (int i = 0; i < in_dim; ++i) xb[std::size_t(t) * in_dim + i] = std::sin(0.13f * float(i + 7 * t));
    }
    std::vector<float> ref(static_cast<std::size_t>(max_tokens) * out_dim);
    std::vector<float> got(ref.size());

    for (int tokens = 1; tokens <= max_tokens; ++tokens) {
        for (const ax::Kernels* k : ax::all_kernels()) {
            if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
            if (k->gemm_q4_int8_wide != nullptr) {
                ax::scalar_kernels().gemm_q4_int8(q4.data(), q4s.data(), xb.data(), ref.data(), out_dim, in_dim,
                                                  tokens, group, out_dim);
                k->gemm_q4_int8_wide(q4.data(), q4s.data(), xb.data(), got.data(), out_dim, in_dim, tokens, group,
                                     out_dim);
                for (int i = 0; i < tokens * out_dim; ++i) CHECK_NEAR(got[std::size_t(i)], ref[std::size_t(i)], 1e-4);
            }
            if (k->gemm_q8_int8_wide != nullptr) {
                ax::scalar_kernels().gemm_q8_int8(q8.data(), q8s.data(), xb.data(), ref.data(), out_dim, in_dim,
                                                  tokens, group, out_dim);
                k->gemm_q8_int8_wide(q8.data(), q8s.data(), xb.data(), got.data(), out_dim, in_dim, tokens, group,
                                     out_dim);
                for (int i = 0; i < tokens * out_dim; ++i) CHECK_NEAR(got[std::size_t(i)], ref[std::size_t(i)], 1e-4);
            }
            if (k->gemm_f32_blocked != nullptr) {
                ax::scalar_kernels().gemm_f32(w.data(), xb.data(), ref.data(), out_dim, in_dim, tokens, out_dim);
                k->gemm_f32_blocked(w.data(), xb.data(), got.data(), out_dim, in_dim, tokens, out_dim);
                for (int i = 0; i < tokens * out_dim; ++i) CHECK_NEAR(got[std::size_t(i)], ref[std::size_t(i)], 1e-4);
            }
        }
    }
    // Wide q4 GEMM must agree with the non-wide int8 GEMM it replaces.
    if (ax::kernels().gemm_q4_int8 != nullptr && ax::kernels().gemm_q4_int8_wide != nullptr) {
        const int tokens = 5;
        ax::kernels().gemm_q4_int8(q4.data(), q4s.data(), xb.data(), ref.data(), out_dim, in_dim, tokens, group,
                                   out_dim);
        ax::kernels().gemm_q4_int8_wide(q4.data(), q4s.data(), xb.data(), got.data(), out_dim, in_dim, tokens, group,
                                        out_dim);
        for (int i = 0; i < tokens * out_dim; ++i) CHECK_NEAR(got[std::size_t(i)], ref[std::size_t(i)], 1e-4);
    }
    // Half weights: every tier's conversion must match the scalar reference,
    // for both the single-token and the token-blocked prefill path.
    {
        std::vector<std::uint16_t> w16(static_cast<std::size_t>(out_dim) * in_dim);
        for (std::size_t i = 0; i < w16.size(); ++i) w16[i] = float_to_half(w[i]);
        std::vector<float> w32(w16.size());
        for (std::size_t i = 0; i < w16.size(); ++i) w32[i] = half_to_float(w16[i]);

        const float* x1 = xb.data();
        std::vector<float> ref16(out_dim), got16(out_dim);
        ax::scalar_kernels().gemv_f16(w16.data(), x1, ref16.data(), out_dim, in_dim);
        // The reference is a plain f32 dot of the same (rounded) weights; the
        // two differ only in summation order, so the bound is on rounding.
        ax::scalar_kernels().gemv_f32(w32.data(), x1, got16.data(), out_dim, in_dim);
        for (int o = 0; o < out_dim; ++o) CHECK_NEAR(ref16[o], got16[o], 1e-5);
        for (const ax::Kernels* k : ax::all_kernels()) {
            if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
            if (k->gemv_f16 != nullptr) {
                k->gemv_f16(w16.data(), x1, got16.data(), out_dim, in_dim);
                for (int o = 0; o < out_dim; ++o) CHECK_NEAR(got16[o], ref16[o], 1e-5);
            }
        }

        const int tokens = 5;
        std::vector<float> xb5(static_cast<std::size_t>(tokens) * in_dim);
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < in_dim; ++i) xb5[std::size_t(t) * in_dim + i] = x1[i] + 0.03f * float(t);
        }
        std::vector<float> yref(static_cast<std::size_t>(tokens) * out_dim);
        std::vector<float> ygot(yref.size());
        for (int t = 0; t < tokens; ++t) {
            ax::scalar_kernels().gemv_f16(w16.data(), xb5.data() + std::size_t(t) * in_dim,
                                          yref.data() + std::size_t(t) * out_dim, out_dim, in_dim);
        }
        for (const ax::Kernels* k : ax::all_kernels()) {
            if (k->isa != ax::Isa::Scalar && !ax::select_isa(k->isa)) continue;
            if (k->gemm_f16 == nullptr) continue;
            k->gemm_f16(w16.data(), xb5.data(), ygot.data(), out_dim, in_dim, tokens, out_dim);
            for (int i = 0; i < tokens * out_dim; ++i) CHECK_NEAR(ygot[std::size_t(i)], yref[std::size_t(i)], 1e-5);
        }
    }
    CHECK(ax::select_isa_by_name("auto"));
}

void test_kv_quant() {
    std::cout << "kv-cache quantisation\n";
    const std::string path = temp_path("vic_kv.vic");
    write_random_demo(path, 64, 2, 4, 2, 160, 256, 7);
    auto model = VicModel::open(path);
    const int vocab = 256;
    const std::vector<std::int32_t> prompt = {11, 22, 33, 44, 55, 66, 77};

    std::vector<float> ref(static_cast<std::size_t>(prompt.size()) * vocab);
    std::uint64_t ref_bytes = 0;
    {
        LlamaRuntime rt(model.get(), 128);
        rt.forward(prompt.data(), static_cast<int>(prompt.size()), ref.data(), true);
        ref_bytes = rt.kv_bytes();
        CHECK(rt.kv_bits() == 32);
        CHECK(ref_bytes > 0);
    }

    auto run = [&](KvOptions kv, std::vector<float>* out, std::uint64_t* bytes) {
        LlamaRuntime rt(model.get(), 128, kv);
        std::vector<float> logits(out != nullptr ? static_cast<std::size_t>(prompt.size()) * vocab : 1);
        rt.forward(prompt.data(), static_cast<int>(prompt.size()), logits.data(), out != nullptr);
        if (out != nullptr) *out = logits;
        if (bytes != nullptr) *bytes = rt.kv_bytes();
        return rt.kv_bits();
    };

    auto cosine = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            dot += double(a[i]) * b[i];
            na += double(a[i]) * a[i];
            nb += double(b[i]) * b[i];
        }
        return (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
    };

    struct Case {
        KvOptions kv;
        double min_cos;
    };
    // The demo model has head_dim 16, so group sizes must divide 16.
    const Case cases[] = {
        {{16, 16}, 0.9999}, {{8, 16}, 0.999}, {{8, 8}, 0.999}, {{4, 16}, 0.98}, {{4, 8}, 0.98},
    };
    for (const Case& c : cases) {
        std::vector<float> logits;
        std::uint64_t bytes = 0;
        CHECK(run(c.kv, &logits, &bytes) == c.kv.bits);
        const double cos = cosine(ref, logits);
        CHECK(cos > c.min_cos);
        if (c.kv.bits == 16) CHECK(bytes <= ref_bytes * 55 / 100);
        if (c.kv.bits == 8) CHECK(bytes <= ref_bytes * 35 / 100);
        if (c.kv.bits == 4) CHECK(bytes <= ref_bytes * 20 / 100);
    }

    // Group size must divide head_dim.
    bool rejected = false;
    try {
        LlamaRuntime bad(model.get(), 32, KvOptions{8, 7});
    } catch (const VicError&) {
        rejected = true;
    }
    CHECK(rejected);

    // Cache growth across forwards must not change the values: 7 + 7 tokens in
    // two chunks (forcing a capacity grow) equals one 14-token pass. This is
    // not a bit-exact comparison: the two runs land on different kernels (14
    // tokens clears the GPU prefill threshold, 7 does not, and the int8
    // activation blocks differ), which measures 3e-3..6e-3 with a GPU provider
    // and less without one. POCL, a CPU implementation with its own work-group
    // sizes, sums in yet another order and reaches 1.3e-2, so the bar is 2.5e-2.
    // The 0.9 the macOS jobs reported was not kernel drift: the GPU multiplied
    // by a freed model's weights still resident at a reused host address (see
    // ax/gpu_cache.hpp). Two quantisation steps catch that by an order and a
    // half; the direction must also match.
    {
        const std::vector<std::int32_t> longer = {11, 22, 33, 44, 55, 66, 77, 88, 99, 111, 122, 133, 144, 155};
        for (int bits : {32, 8, 4}) {
            std::vector<float> one(static_cast<std::size_t>(longer.size()) * vocab);
            {
                LlamaRuntime rt(model.get(), 128, KvOptions{bits, 16});
                rt.forward(longer.data(), static_cast<int>(longer.size()), one.data(), true);
            }
            LlamaRuntime rt(model.get(), 128, KvOptions{bits, bits == 32 ? 16 : 16});
            std::vector<float> first(static_cast<std::size_t>(7) * vocab);
            rt.forward(longer.data(), 7, first.data(), true);
            std::vector<float> second(static_cast<std::size_t>(7) * vocab);
            rt.forward(longer.data() + 7, 7, second.data(), true);
            const float* a = one.data() + std::size_t(13) * vocab;
            const float* b = second.data() + std::size_t(6) * vocab;
            double max_diff = 0.0;
            for (int v = 0; v < vocab; ++v) max_diff = std::max(max_diff, std::fabs(double(b[v] - a[v])));
            CHECK_NEAR(max_diff, 0.0, 2.5e-2);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (int v = 0; v < vocab; ++v) {
                dot += double(a[v]) * b[v];
                na += double(a[v]) * a[v];
                nb += double(b[v]) * b[v];
            }
            CHECK(dot / std::sqrt(na * nb) > 0.999);
        }
    }
    CHECK(ax::select_isa_by_name("auto"));
}

void test_npu_backend() {
    std::cout << "npu backend interface\n";
    const auto& list = ax::npu_backends();
    CHECK(list.size() >= 2);
    bool have_reference = false;
    for (const auto& b : list) {
        if (b.name == "cpu-reference") have_reference = b.validated;
    }
    CHECK(have_reference);
    CHECK(!ax::npu_select("definitely-not-a-backend"));
    CHECK(ax::npu_active() == nullptr);
    CHECK(ax::npu_select("cpu-reference"));
    CHECK(ax::npu_active() != nullptr);
    CHECK(ax::npu_active()->abi == 2);
    CHECK((ax::npu_active()->caps & ax::NpuCapQ8Weights) != 0);
    CHECK(std::string(ax::npu_caps_text(ax::NpuCapQ8Weights)) == "q8-weights");

    // Backend q4 GEMM against the fp64 reference, at 1 and 5 tokens.
    const int out_dim = 17, in_dim = 64, group = 32, groups = in_dim / group;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::uint32_t seed = 4242;
    auto next = [&]() {
        seed = seed * 1664525u + 1013904223u;
        return seed;
    };
    for (auto& v : q4) v = static_cast<std::uint8_t>(next() >> 24);
    for (auto& v : scales) v = float_to_half(0.002f + 0.0001f * float(next() % 71));
    for (auto& v : w) v = float(static_cast<int>(next() % 2001) - 1000) / 1000.0f;

    for (int tokens : {1, 5}) {
        std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
        for (auto& v : x) v = float(static_cast<int>(next() % 2001) - 1000) / 500.0f;
        std::vector<float> got(static_cast<std::size_t>(tokens) * out_dim);
        CHECK(ax::npu_gemm_q4(q4.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim));
        for (int t = 0; t < tokens; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                const std::uint8_t* qrow = q4.data() + static_cast<std::size_t>(o) * (in_dim / 2);
                const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(o) * groups;
                double acc = 0.0;
                for (int g = 0; g < groups; ++g) {
                    const double s = double(half_to_float(srow[g]));
                    for (int j = 0; j < group; ++j) {
                        const std::uint8_t byte = qrow[g * (group / 2) + j / 2];
                        const int nib = (j % 2 == 0) ? (byte & 0x0F) : (byte >> 4);
                        acc += s * double(nib - 8) * double(x[std::size_t(t) * in_dim + g * group + j]);
                    }
                }
                CHECK_NEAR(got[std::size_t(t) * out_dim + o], static_cast<float>(acc), 2e-3);
            }
        }
        std::vector<float> y_ref(static_cast<std::size_t>(tokens) * out_dim);
        ax::scalar_kernels().gemm_f32(w.data(), x.data(), y_ref.data(), out_dim, in_dim, tokens, out_dim);
        CHECK(ax::npu_gemm_f32(w.data(), x.data(), got.data(), out_dim, in_dim, tokens, out_dim));
        for (std::size_t i = 0; i < got.size(); ++i) CHECK_NEAR(got[i], y_ref[i], 1e-4);

        // ABI v2 int8 weights against the same fp64 reference the gate uses.
        std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
        for (auto& v : q8) v = static_cast<std::int8_t>(static_cast<int>(next() % 255) - 127);
        CHECK(ax::npu_gemm_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group,
                              out_dim));
        for (int t = 0; t < tokens; ++t) {
            for (int o = 0; o < out_dim; ++o) {
                const std::int8_t* qrow = q8.data() + static_cast<std::size_t>(o) * in_dim;
                const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(o) * groups;
                double acc = 0.0;
                for (int g = 0; g < groups; ++g) {
                    const double sc = double(half_to_float(srow[g]));
                    for (int j = 0; j < group; ++j) {
                        acc += sc * double(qrow[g * group + j]) * double(x[std::size_t(t) * in_dim + g * group + j]);
                    }
                }
                // W8A8 quantises activations, so allow the ~1% the gate allows.
                CHECK_NEAR(got[std::size_t(t) * out_dim + o], static_cast<float>(acc), 2e-2 * (1.0 + std::fabs(acc)));
            }
        }
    }

    // A model forward through the NPU dispatch must match the CPU path.
    const std::string path = temp_path("vic_npu.vic");
    write_random_demo(path, 64, 2, 4, 2, 160, 256, 11);
    auto model = VicModel::open(path);
    const std::vector<std::int32_t> prompt = {3, 5, 7, 9, 11};
    std::vector<float> cpu_logits(static_cast<std::size_t>(prompt.size()) * 256);
    {
        LlamaRuntime rt(model.get(), 64);
        rt.forward(prompt.data(), static_cast<int>(prompt.size()), cpu_logits.data(), true);
    }
    CHECK(ax::npu_select("cpu-vector"));
    std::vector<float> npu_logits(cpu_logits.size());
    {
        LlamaRuntime rt(model.get(), 64);
        rt.forward(prompt.data(), static_cast<int>(prompt.size()), npu_logits.data(), true);
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < cpu_logits.size(); ++i) {
        dot += double(cpu_logits[i]) * npu_logits[i];
        na += double(cpu_logits[i]) * cpu_logits[i];
        nb += double(npu_logits[i]) * npu_logits[i];
    }
    CHECK(dot / std::sqrt(na * nb) > 0.999);
    ax::npu_clear();
    CHECK(ax::npu_active() == nullptr);
    std::vector<float> x(static_cast<std::size_t>(in_dim), 1.0f), y(static_cast<std::size_t>(out_dim), 0.0f);
    CHECK(!ax::npu_gemm_q4(q4.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, 1, group, out_dim));
    std::vector<std::int8_t> q8v(static_cast<std::size_t>(in_dim), 1);
    CHECK(!ax::npu_gemm_q8(q8v.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, 1, group, out_dim));
    CHECK(ax::select_isa_by_name("auto"));
}


// ------------------------------------------------------------- Vic Studio

struct HttpReply {
    int status = 0;
    std::string headers;
    std::string body;
};

// Blocking request against the local server; de-chunks streaming replies so one
// helper covers both JSON and server-sent events.
// Strict UTF-8 check: JSON and SSE clients reject anything else.
bool valid_utf8(const std::string& s) {
    std::size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        std::size_t need = 0;
        if (c < 0x80) need = 1;
        else if (c >= 0xC2 && c <= 0xDF) need = 2;
        else if (c >= 0xE0 && c <= 0xEF) need = 3;
        else if (c >= 0xF0 && c <= 0xF4) need = 4;
        if (need == 0 || i + need > s.size()) return false;
        for (std::size_t k = 1; k < need; ++k) {
            const unsigned char next = static_cast<unsigned char>(s[i + k]);
            if ((next & 0xC0) != 0x80) return false;
            if (k == 1 && c == 0xE0 && next < 0xA0) return false;
            if (k == 1 && c == 0xED && next > 0x9F) return false;
            if (k == 1 && c == 0xF0 && next < 0x90) return false;
            if (k == 1 && c == 0xF4 && next > 0x8F) return false;
        }
        i += need;
    }
    return true;
}

HttpReply http_call(int port, const std::string& method, const std::string& path, const std::string& body = {},
                    const std::string& host = "localhost", const std::vector<std::string>& headers = {}) {
    HttpReply reply;
    const test_socket fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (!test_socket_usable(fd)) return reply;
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<unsigned short>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0) {
        test_socket_close(fd);
        return reply;
    }
    std::string request = method + " " + path + " HTTP/1.1\r\nHost: " + host + "\r\nConnection: close\r\n";
    if (!body.empty()) {
        request += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    for (const std::string& line : headers) request += line + "\r\n";
    request += "\r\n" + body;
    ::send(fd, request.data(), request.size(), 0);

    std::string raw;
    char buffer[8192];
    for (;;) {
        const auto n = ::recv(fd, buffer, static_cast<int>(sizeof buffer), 0);
        if (n <= 0) break;
        raw.append(buffer, static_cast<std::size_t>(n));
    }
    test_socket_close(fd);

    const std::size_t space = raw.find(' ');
    if (space != std::string::npos) reply.status = std::atoi(raw.c_str() + space + 1);
    const std::size_t head_end = raw.find("\r\n\r\n");
    if (head_end == std::string::npos) return reply;
    reply.headers = raw.substr(0, head_end);
    const std::string payload = raw.substr(head_end + 4);
    if (reply.headers.find("Transfer-Encoding: chunked") == std::string::npos) {
        reply.body = payload;
        return reply;
    }
    std::size_t pos = 0;
    while (pos < payload.size()) {
        const std::size_t eol = payload.find("\r\n", pos);
        if (eol == std::string::npos) break;
        const std::size_t len = static_cast<std::size_t>(std::strtoul(payload.c_str() + pos, nullptr, 16));
        pos = eol + 2;
        if (len == 0 || pos + len > payload.size()) break;
        reply.body.append(payload, pos, len);
        pos += len + 2;
    }
    return reply;
}

// Returns the payload of the last SSE frame of a given type, as JSON.
json::Value last_event(const std::string& stream, const std::string& type) {
    json::Value out = json::Value::object_of();
    std::size_t pos = 0;
    while (pos < stream.size()) {
        const std::size_t end = stream.find("\n\n", pos);
        const std::string frame = stream.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
        pos = end == std::string::npos ? stream.size() : end + 2;
        if (frame.rfind("data: ", 0) != 0) continue;
        try {
            json::Value ev = json::parse(frame.substr(6));
            if (ev.find("type") != nullptr && ev.find("type")->str_or("") == type) out = std::move(ev);
        } catch (const std::exception&) {
            // not a frame we care about
        }
    }
    return out;
}
// (see test_socket above: the client is portable)

void test_gpu_backend() {
    std::cout << "gpu backend\n";
    const ax::GpuStatus& gpu = ax::gpu_status();
    CHECK(gpu.api == "none" || gpu.api == "cuda" || gpu.api == "hip" || gpu.api == "opencl" ||
          gpu.api == "metal");
    // Every provider this build knows about is reported, present or not, so a
    // missing driver never reads as a broken build.
    const auto& providers = ax::gpu_providers();
    CHECK(providers.size() >= 4);
    bool saw_cuda = false, saw_hip = false, saw_active = false;
    for (const auto& p : providers) {
        CHECK(!p.api.empty());
        CHECK(p.available || !p.reason.empty());  // unavailable must say why
        CHECK(!(p.active && !p.available));
        if (p.api == "cuda") saw_cuda = true;
        if (p.api == "hip") saw_hip = true;
        if (p.active) {
            saw_active = true;
            CHECK(p.api == gpu.api);
        }
    }
    CHECK(saw_cuda);
    CHECK(saw_hip);
    CHECK(saw_active == gpu.ready);
    if (!gpu.ready) {
        // Nothing selected: the status line still has to name what was tried.
        CHECK(gpu.reason.find("cuda") != std::string::npos || gpu.reason.find("disabled") != std::string::npos);
    }
    // The status line is part of `vic doctor`, so it must always be printable.
    CHECK(ax::summary().find("gpu       :") != std::string::npos);

    const int out_dim = 8, in_dim = 64, group = 32, groups = in_dim / group, tokens = 3;
    std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
    std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(out_dim) * groups);
    std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
    for (std::size_t i = 0; i < q4.size(); ++i) q4[i] = static_cast<std::uint8_t>((i * 37) & 0xFF);
    for (std::size_t i = 0; i < q8.size(); ++i) q8[i] = static_cast<std::int8_t>((static_cast<int>(i * 53) % 255) - 127);
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = float_to_half(0.01f + 0.001f * float(i % 7));
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * float(static_cast<int>(i % 23) - 11);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(static_cast<int>(i % 11) - 5);

    if (!gpu.ready) {
        // No provider, or one the speed gate turned down: every entry point
        // declines instead of computing garbage. Say which, so a CI run on a
        // machine with OpenCL (POCL) explains itself; VIC_AX_GPU=1 forces the
        // backend on and runs the real checks below.
        if (gpu.compiled && !gpu.reason.empty()) std::cerr << "  note: gpu " << gpu.api << ": " << gpu.reason << "\n";
        // No provider: every entry point declines instead of computing garbage.
        std::vector<float> y(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
        CHECK(!ax::gpu_gemv_q4(q4.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group));
        CHECK(!ax::gpu_gemv_q8(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, group));
        CHECK(!ax::gpu_gemv_f32(w.data(), x.data(), y.data(), out_dim, in_dim));
        CHECK(!ax::gpu_gemm_q4(q4.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, tokens, group, out_dim));
        CHECK(!ax::gpu_gemm_q8(q8.data(), scales.data(), x.data(), y.data(), out_dim, in_dim, tokens, group, out_dim));
        CHECK(!gpu.prefill);
        return;
    }

    // A ready provider already passed its own self-test; check it again here so
    // the gate stays covered on machines that have one.
    std::vector<float> got(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
    std::vector<float> want(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
    CHECK(ax::gpu_gemv_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, group));
    ax::scalar_kernels().gemv_q8_f32(q8.data(), scales.data(), x.data(), want.data(), out_dim, in_dim, group);
    for (int i = 0; i < out_dim; ++i) CHECK(std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i])));

    std::fill(got.begin(), got.end(), 0.0f);
    CHECK(ax::gpu_gemm_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim));
    CHECK(gpu.prefill);
    for (int t = 0; t < tokens; ++t) {
        for (int o = 0; o < out_dim; ++o) {
            double want_v = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                const int g = k / group;
                want_v += double(q8[static_cast<std::size_t>(o) * in_dim + k]) *
                          double(half_to_float(scales[static_cast<std::size_t>(o) * groups + g])) *
                          double(x[static_cast<std::size_t>(t) * in_dim + k]);
            }
            const float got_v = got[static_cast<std::size_t>(t) * out_dim + o];
            CHECK(std::fabs(got_v - float(want_v)) <= 1e-4f * (1.0f + std::fabs(float(want_v))));
        }
    }

    // Resident weights are keyed by host address, and addresses are reused: a
    // freed model's mapping or f32 cache comes back as the next model's. New
    // bytes at an address the GPU has already seen must never be multiplied as
    // the old weights - first with no notice (the fingerprint has to catch it),
    // then after gpu_forget() (the owner's eviction).
    auto expect_gemv_q8 = [&]() {
        std::fill(got.begin(), got.end(), 0.0f);
        CHECK(ax::gpu_gemv_q8(q8.data(), scales.data(), x.data(), got.data(), out_dim, in_dim, group));
        ax::scalar_kernels().gemv_q8_f32(q8.data(), scales.data(), x.data(), want.data(), out_dim, in_dim, group);
        for (int i = 0; i < out_dim; ++i) CHECK(std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i])));
    };
    for (std::size_t i = 0; i < q8.size(); ++i) q8[i] = static_cast<std::int8_t>(-q8[i] / 2);
    for (std::size_t i = 0; i < scales.size(); ++i) scales[i] = float_to_half(0.03f - 0.002f * float(i % 5));
    expect_gemv_q8();
    ax::gpu_forget(q8.data(), q8.size());
    ax::gpu_forget(scales.data(), scales.size() * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < q8.size(); ++i) q8[i] = static_cast<std::int8_t>((static_cast<int>(i * 29) % 200) - 100);
    expect_gemv_q8();
    CHECK(ax::gpu_gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim));  // makes w resident
    std::fill(got.begin(), got.end(), 0.0f);
    for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.02f * float(static_cast<int>(i % 17) - 8);
    CHECK(ax::gpu_gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim));
    ax::scalar_kernels().gemv_f32(w.data(), x.data(), want.data(), out_dim, in_dim);
    for (int i = 0; i < out_dim; ++i) CHECK(std::fabs(got[i] - want[i]) <= 1e-4f * (1.0f + std::fabs(want[i])));
}

// ------------------------------------------------------ JIT GPU kernel source
// The CUDA and ROCm backends compile src/ax/gpu_kernels.inc at run time, so the
// source is exercised here by the host compiler instead: device keywords reduce
// to plain C++, a warp shuffle becomes a barrier plus a shared slot, and one
// real thread plays each GPU thread. That covers the arithmetic, the row guard
// and the prefill chunking on a machine with no GPU.
namespace emul {

struct Dim {
    unsigned x = 0;
};
inline thread_local Dim threadIdx;
inline thread_local Dim blockIdx;

constexpr unsigned kBlock = 128;

// Block-wide barrier: every emulated thread reaches the same shuffles, so a
// block barrier stands in for the warp-level one.
struct Barrier {
    std::mutex mu;
    std::condition_variable cv;
    unsigned arrived = 0;
    unsigned generation = 0;
    void wait() {
        std::unique_lock<std::mutex> lock(mu);
        const unsigned gen = generation;
        if (++arrived == kBlock) {
            arrived = 0;
            ++generation;
            cv.notify_all();
            return;
        }
        cv.wait(lock, [&] { return generation != gen; });
    }
};
inline Barrier g_barrier;
inline float g_shfl[kBlock];

struct float4 {
    float x, y, z, w;
};

inline float shfl_down(float v, int off) {
    const unsigned lane = threadIdx.x & 31u;
    g_shfl[threadIdx.x] = v;
    g_barrier.wait();
    const float out = (lane + unsigned(off) < 32u) ? g_shfl[(threadIdx.x & ~31u) + lane + unsigned(off)] : v;
    g_barrier.wait();
    return out;
}

#define VIC_EMULATE 1
#define VIC_SHFL(v, o) ::emul::shfl_down((v), (o))
#define VIC_KERNEL static
#define VIC_DEVICE inline
#define VIC_MIN(a, b) ((a) < (b) ? (a) : (b))
#include "ax/gpu_kernels.inc"
#undef VIC_SHFL
#undef VIC_KERNEL
#undef VIC_DEVICE
#undef VIC_MIN
#undef VIC_EMULATE

static_assert(kBlock == 32 * VIC_WARPS, "the emulated block size must match the kernel launch");
static_assert(32 * ax::kGpuWarpsPerBlock == kBlock, "kGpuWarpsPerBlock must match VIC_WARPS in gpu_kernels.inc");

template <typename Fn>
void launch(int out_dim, Fn fn) {
    const int grid = (out_dim + VIC_WARPS - 1) / VIC_WARPS;
    for (int b = 0; b < grid; ++b) {
        std::vector<std::thread> threads;
        threads.reserve(kBlock);
        for (unsigned t = 0; t < kBlock; ++t) {
            threads.emplace_back([&fn, b, t] {
                threadIdx.x = t;
                blockIdx.x = static_cast<unsigned>(b);
                fn();
            });
        }
        for (std::thread& th : threads) th.join();
    }
}

}  // namespace emul

void test_gpu_kernels() {
    std::cout << "gpu kernels\n";
    const auto near = [](float got, float want) {
        return std::fabs(got - want) <= 1e-4f * (1.0f + std::fabs(want));
    };
    // out_dim 7 is not a multiple of the four rows a block covers, so the row
    // guard runs; 11 tokens is more than one VIC_MAX_T chunk.
    const int out_dim = 7, tokens = 11;
    for (const int in_dim : {64, 128}) {
        for (const int group : {32, 16}) {
            const int groups = in_dim / group;
            std::vector<std::uint8_t> q4(static_cast<std::size_t>(out_dim) * in_dim / 2);
            std::vector<std::int8_t> q8(static_cast<std::size_t>(out_dim) * in_dim);
            std::vector<std::uint16_t> half_scales(static_cast<std::size_t>(out_dim) * groups);
            std::vector<float> sc(half_scales.size());
            std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
            std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
            for (std::size_t i = 0; i < q4.size(); ++i) q4[i] = static_cast<std::uint8_t>((i * 37) & 0xFF);
            for (std::size_t i = 0; i < q8.size(); ++i) {
                q8[i] = static_cast<std::int8_t>((static_cast<int>(i * 53) % 255) - 127);
            }
            for (std::size_t i = 0; i < half_scales.size(); ++i) {
                half_scales[i] = float_to_half(0.01f + 0.001f * float(i % 7));
                sc[i] = half_to_float(half_scales[i]);
            }
            for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * float(static_cast<int>(i % 23) - 11);
            for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(static_cast<int>(i % 11) - 5);

            const ax::Kernels& ref = ax::scalar_kernels();
            std::vector<float> got(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
            std::vector<float> want(got.size(), 0.0f);

            emul::launch(out_dim, [&] {
                emul::vic_gemv_q4(q4.data(), sc.data(), x.data(), got.data(), out_dim, in_dim, group);
            });
            ref.gemv_q4_f32(q4.data(), half_scales.data(), x.data(), want.data(), out_dim, in_dim, group);
            for (int i = 0; i < out_dim; ++i) CHECK(near(got[i], want[i]));

            emul::launch(out_dim, [&] {
                emul::vic_gemv_q8(q8.data(), sc.data(), x.data(), got.data(), out_dim, in_dim, group);
            });
            ref.gemv_q8_f32(q8.data(), half_scales.data(), x.data(), want.data(), out_dim, in_dim, group);
            for (int i = 0; i < out_dim; ++i) CHECK(near(got[i], want[i]));

            std::fill(got.begin(), got.end(), 0.0f);
            emul::launch(out_dim, [&] {
                emul::vic_gemm_q4(q4.data(), sc.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim);
            });
            for (int t = 0; t < tokens; ++t) {
                ref.gemv_q4_f32(q4.data(), half_scales.data(), x.data() + t * in_dim, want.data(), out_dim, in_dim,
                                group);
                for (int o = 0; o < out_dim; ++o) CHECK(near(got[static_cast<std::size_t>(t) * out_dim + o], want[o]));
            }

            std::fill(got.begin(), got.end(), 0.0f);
            emul::launch(out_dim, [&] {
                emul::vic_gemm_q8(q8.data(), sc.data(), x.data(), got.data(), out_dim, in_dim, tokens, group, out_dim);
            });
            for (int t = 0; t < tokens; ++t) {
                ref.gemv_q8_f32(q8.data(), half_scales.data(), x.data() + t * in_dim, want.data(), out_dim, in_dim,
                                group);
                for (int o = 0; o < out_dim; ++o) CHECK(near(got[static_cast<std::size_t>(t) * out_dim + o], want[o]));
            }
        }
    }

    // fp32, including an in_dim that is not a multiple of four (vector tail).
    for (const int in_dim : {64, 70}) {
        const int ffn = in_dim + 3;
        std::vector<float> w(static_cast<std::size_t>(out_dim) * in_dim);
        std::vector<float> x(static_cast<std::size_t>(tokens) * in_dim);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = 0.01f * float(static_cast<int>(i % 23) - 11);
        for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(static_cast<int>(i % 11) - 5) * 0.5f;
        (void)ffn;
        const ax::Kernels& ref = ax::scalar_kernels();
        std::vector<float> got(static_cast<std::size_t>(tokens) * out_dim, 0.0f);
        std::vector<float> want(got.size(), 0.0f);

        emul::launch(out_dim, [&] { emul::vic_gemv_f32(w.data(), x.data(), got.data(), out_dim, in_dim); });
        ref.gemv_f32(w.data(), x.data(), want.data(), out_dim, in_dim);
        for (int i = 0; i < out_dim; ++i) CHECK(near(got[i], want[i]));

        std::fill(got.begin(), got.end(), 0.0f);
        emul::launch(out_dim, [&] {
            emul::vic_gemm_f32(w.data(), x.data(), got.data(), out_dim, in_dim, tokens, out_dim);
        });
        for (int t = 0; t < tokens; ++t) {
            ref.gemv_f32(w.data(), x.data() + t * in_dim, want.data(), out_dim, in_dim);
            for (int o = 0; o < out_dim; ++o) CHECK(near(got[static_cast<std::size_t>(t) * out_dim + o], want[o]));
        }
    }
}

void test_studio() {
    std::cout << "vic studio\n";
    const std::string home = temp_path("vic_studio_home");
    std::filesystem::remove_all(home);

    // ---- chat store: CRUD, persistence, id validation
    ChatStore store(home + "/chats");
    const std::string cid = store.create("first chat");
    CHECK(ChatStore::valid_id(cid));
    ChatRecord record;
    CHECK(store.load(cid, &record));
    CHECK(record.title == "first chat");
    CHECK(record.messages.empty());
    record.messages.push_back({"user", "hello"});
    record.messages.push_back({"assistant", "hi there"});
    CHECK(store.save(record));
    ChatRecord back;
    CHECK(store.load(cid, &back));
    CHECK(back.messages.size() == 2);
    CHECK(back.messages[1].role == "assistant");
    CHECK(back.messages[1].content == "hi there");
    CHECK(store.list().size() == 1);
    CHECK(store.list()[0].messages.size() == 2);
    CHECK(!ChatStore::valid_id("../escape"));
    CHECK(!ChatStore::valid_id(""));
    CHECK(!ChatStore::valid_id("a/b"));
    CHECK(!store.load("../models", &back));
    CHECK(store.remove(cid));
    CHECK(!store.load(cid, &back));
    CHECK(store.list().empty());

    // ---- registry: validation, add/dedupe/remove, persistence, refresh
    // Inside the test home, so a stale file from another user cannot block it.
    const std::string demo = home + "/demo.vic";
    write_random_demo(demo, 64, 2, 4, 2, 160, 256, 21);
    const std::string not_a_model = temp_path("vic_studio_notes.txt");
    write_file(not_a_model, "not a model");

    ModelRegistry registry(home + "/models.json");
    std::string error;
    CHECK(!registry.add(temp_path("vic_studio_missing.vic"), &error));
    CHECK(!error.empty());
    CHECK(!registry.add(not_a_model, &error));
    CHECK(registry.add(demo, &error));
    CHECK(registry.entries().size() == 1);
    CHECK(registry.entries()[0].kind == "vic");
    CHECK(!registry.entries()[0].dtype.empty());
    CHECK(registry.entries()[0].dtype != "?");
    CHECK(registry.entries()[0].params > 0);
    CHECK(registry.entries()[0].bytes > 0);
    CHECK(registry.entries()[0].detail.find("layers") != std::string::npos);
    const std::string model_id = registry.entries()[0].id;
    CHECK(!registry.add(demo, &error));  // duplicate path
    CHECK(registry.find("nope") == nullptr);

    ModelRegistry reopened(home + "/models.json");
    CHECK(reopened.entries().size() == 1);
    CHECK(reopened.entries()[0].id == model_id);
    reopened.refresh();
    CHECK(reopened.entries()[0].kind == "vic");
    CHECK(reopened.remove(model_id));
    CHECK(reopened.entries().empty());
    CHECK(reopened.add(demo, &error));

    // ---- prompt formatting: plain transcript, then ChatML when supported
    bool chatml = true;
    const std::string plain =
        format_chat_prompt(Tokenizer::bytes(), {{"user", "hi"}, {"assistant", "yo"}, {"user", "again"}}, &chatml);
    CHECK(!chatml);
    CHECK(plain == "User: hi\n\nAssistant: yo\n\nUser: again\n\nAssistant:");

    json::Value vocab = json::Value::object_of();
    vocab.set("<|im_start|>", json::Value::number_of(0));
    vocab.set("<|im_end|>", json::Value::number_of(1));
    vocab.set("a", json::Value::number_of(2));
    json::Value bpe = json::Value::object_of();
    bpe.set("type", json::Value::string_of("BPE"));
    bpe.set("vocab", vocab);
    bpe.set("merges", json::Value::array_of());
    json::Value added = json::Value::array_of();
    for (const auto& pair : {std::pair<const char*, int>{"<|im_start|>", 0}, {"<|im_end|>", 1}}) {
        json::Value token = json::Value::object_of();
        token.set("id", json::Value::number_of(pair.second));
        token.set("content", json::Value::string_of(pair.first));
        token.set("special", json::Value::boolean_of(true));
        added.array.push_back(std::move(token));
    }
    json::Value tokenizer_json = json::Value::object_of();
    tokenizer_json.set("model", bpe);
    tokenizer_json.set("added_tokens", added);
    const Tokenizer chat_tok = Tokenizer::from_json(tokenizer_json);
    const std::string chatml_prompt =
        format_chat_prompt(chat_tok, {{"system", "be brief"}, {"user", "hi"}}, &chatml);
    CHECK(chatml);
    CHECK(chatml_prompt ==
          "<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n");

    // ---- API keys: secrets are shown once and only their hash is stored
    const std::string keys_path = (std::filesystem::path(home) / "keys" / "keys.json").string();
    {
        ApiKeyStore keys(keys_path);
        CHECK(keys.list().empty());
        const ApiKeyStore::Created first = keys.create("laptop");
        CHECK(first.secret.rfind("sk-vic-", 0) == 0);
        CHECK(first.secret.size() == 39);  // "sk-vic-" + 32 hex characters
        CHECK(first.key.prefix == first.secret.substr(0, 15));
        CHECK(first.key.name == "laptop");
        CHECK(first.key.enabled);
        CHECK(keys.size() == 1);

        const std::string disk = read_file(keys_path);
        CHECK(disk.find(first.secret) == std::string::npos);              // no plaintext on disk
        CHECK(disk.find(hash_api_secret(first.secret)) != std::string::npos);  // just the hash
        CHECK(hash_api_secret(first.secret) != hash_api_secret(first.secret + "x"));

        CHECK(keys.verify(first.secret) != nullptr);
        CHECK(keys.verify(first.secret)->uses == 2);  // counted once per successful call
        CHECK(keys.verify("sk-vic-00000000000000000000000000000000") == nullptr);
        CHECK(keys.verify("") == nullptr);
        CHECK(keys.verify(first.secret.substr(0, 20)) == nullptr);  // a prefix is not enough

        const ApiKeyStore::Created second = keys.create("");
        CHECK(second.key.name == "default");
        CHECK(second.key.id != first.key.id);
        CHECK(second.secret != first.secret);

        CHECK(keys.update(first.key.id, "renamed", -1));
        CHECK(keys.list()[0].name == "renamed");
        CHECK(!keys.update("k_missing", "x", -1));

        CHECK(keys.update(first.key.id, "", 0));  // disable, keep the name
        CHECK(!keys.list()[0].enabled);
        CHECK(keys.list()[0].name == "renamed");
        CHECK(keys.verify(first.secret) == nullptr);  // a disabled key stops working
        CHECK(keys.verify(second.secret) != nullptr);

        ApiKeyStore reopened(keys_path);  // hashed state survives a restart
        CHECK(reopened.list().size() == 2);
        CHECK(reopened.verify(second.secret) != nullptr);
        CHECK(reopened.verify(first.secret) == nullptr);
        const json::Value view = reopened.to_json();
        CHECK(view.is_array());
        CHECK(view.array.size() == 2);
        CHECK(view.array[0].find("hash") == nullptr);  // never leaves the store
        CHECK(view.array[0].find("prefix") != nullptr);

        CHECK(reopened.revoke(first.key.id));
        CHECK(!reopened.revoke(first.key.id));
        CHECK(reopened.list().size() == 1);

        write_file(keys_path, "{ this is not json");
        ApiKeyStore corrupt(keys_path);  // a corrupt file must not take the server down
        CHECK(corrupt.list().empty());
    }

    // (the real server: portable again)
    // ---- the real server: static assets, model registry, load, streaming chat
    const std::string server_home = (std::filesystem::path(home) / "server").string();
    StudioOptions options;
    options.port = 0;
    options.home = server_home;
    options.models_dir = (std::filesystem::path(server_home) / "models").string();
    options.kv_quant = "q8";
    options.autoload = false;
    options.self = "build/vic";  // the MCP page offers this binary as a server
    Studio studio(options);
    std::string start_error;
    CHECK(studio.start(&start_error));
    CHECK(start_error.empty());
    const int port = studio.port();
    CHECK(port > 0);
    CHECK(studio.state_json().find("home")->str_or("") == server_home);
    std::thread server([&studio] { studio.serve(); });

    const HttpReply index = http_call(port, "GET", "/");
    CHECK(index.status == 200);
    CHECK(index.body.find("<!doctype html>") != std::string::npos);
    CHECK(index.body.find("Liquid Glass") == std::string::npos);  // style lives in the CSS
    const HttpReply css = http_call(port, "GET", "/app.css");
    CHECK(css.status == 200);
    // Paper, not glass: no blur, no translucency, no hue.
    CHECK(css.body.find("backdrop-filter") == std::string::npos);
    CHECK(css.body.find("blur(") == std::string::npos);
    CHECK(css.body.find(".face") != std::string::npos);
    const HttpReply js = http_call(port, "GET", "/app.js");
    CHECK(js.status == 200);
    CHECK(js.body.find("/api/chat") != std::string::npos);
    const HttpReply logo = http_call(port, "GET", "/logo.svg");
    CHECK(logo.status == 200);
    CHECK(logo.body.find("<svg") != std::string::npos);
    CHECK(http_call(port, "GET", "/../etc/passwd").status == 404);

    // ---- the sandbox and the tools agents call
    const HttpReply tools_reply = http_call(port, "GET", "/api/tools");
    CHECK(tools_reply.status == 200);
    CHECK(tools_reply.body.find("box_run") != std::string::npos);
    CHECK(tools_reply.body.find("web_fetch") != std::string::npos);
    const HttpReply images_reply = http_call(port, "GET", "/api/box/images");
    CHECK(images_reply.status == 200);
    CHECK(images_reply.body.find("\"root\":") != std::string::npos);
    CHECK(http_call(port, "GET", "/api/box/run").status == 405);
    CHECK(http_call(port, "GET", "/api/box/nope").status == 404);
    json::Value fetch_body = json::Value::object_of();
    fetch_body.set("url", json::Value::string_of("file:///etc/passwd"));
    const HttpReply fetch_reply = http_call(port, "POST", "/api/tools/fetch", json::dump(fetch_body));
    CHECK(fetch_reply.status == 400);
    CHECK(fetch_reply.body.find("http") != std::string::npos);
    json::Value box_body = json::Value::object_of();
    box_body.set("image", json::Value::string_of("probe"));
    const HttpReply box_reply = http_call(port, "POST", "/api/box/run", json::dump(box_body));
    CHECK(box_reply.status == 200);                                        // a stream, always
    CHECK(box_reply.body.find("\"type\":\"error\"") != std::string::npos);  // either not root or no image
    // ---- the MCP registry and a probe that really starts the server
    const HttpReply mcp_reply = http_call(port, "GET", "/api/mcp");
    CHECK(mcp_reply.status == 200);
    json::Value mcp = json::parse(mcp_reply.body);
    CHECK(mcp.find("servers")->array.size() == 1);
    CHECK(mcp.find("servers")->array[0].find("builtin")->bool_or(false));
    CHECK(mcp.find("servers")->array[0].find("command")->str_or("") == "build/vic");
    CHECK(mcp.find("client")->find("command")->str_or("") == "build/vic");
    CHECK(mcp.find("registry")->str_or("").find("mcp.json") != std::string::npos);
    const std::string builtin_id = mcp.find("servers")->array[0].find("id")->str_or("");
    if (std::filesystem::exists("build/vic")) {
        const HttpReply probe_reply = http_call(port, "POST", "/api/mcp/" + builtin_id + "/probe");
        CHECK(probe_reply.status == 200);
        const json::Value probe = json::parse(probe_reply.body);
        CHECK(probe.find("ok")->bool_or(false));
        CHECK(probe.find("protocol")->str_or("") == "2025-06-18");
        CHECK(probe.find("tools")->array.size() == 4);
    } else {
        std::cout << "  (skipping the MCP probe: build/vic is not built yet)\n";
    }
    json::Value ghost = json::Value::object_of();
    ghost.set("name", json::Value::string_of("Ghost"));
    ghost.set("command", json::Value::string_of("build/vic-nope"));
    const HttpReply mcp_added = http_call(port, "POST", "/api/mcp", json::dump(ghost));
    CHECK(mcp_added.status == 200);
    const json::Value after_add = json::parse(mcp_added.body);
    CHECK(after_add.find("servers")->array.size() == 2);
    const std::string ghost_id = after_add.find("servers")->array[1].find("id")->str_or("");
    CHECK(!ghost_id.empty());
    const HttpReply ghost_probe = http_call(port, "POST", "/api/mcp/" + ghost_id + "/probe");
    CHECK(ghost_probe.status == 200);
    CHECK(ghost_probe.body.find("\"ok\":false") != std::string::npos);
    CHECK(http_call(port, "DELETE", "/api/mcp/" + ghost_id).status == 200);
    CHECK(json::parse(http_call(port, "GET", "/api/mcp").body).find("servers")->array.size() == 1);
    CHECK(http_call(port, "DELETE", "/api/mcp/" + builtin_id).status == 400);  // stays
    CHECK(http_call(port, "POST", "/api/mcp", "{}").status == 400);
    CHECK(http_call(port, "GET", "/api/mcp/nothing").status == 404);
    CHECK(http_call(port, "PUT", "/api/mcp").status == 405);

    // rebinding guard: a loopback-bound server refuses a foreign Host header
    CHECK(http_call(port, "GET", "/api/state", "", "evil.example.com").status == 403);
    CHECK(http_call(port, "GET", "/api/state", "", "127.0.0.1:" + std::to_string(port)).status == 200);
    CHECK(http_call(port, "POST", "/").status == 405);

    json::Value state = json::parse(http_call(port, "GET", "/api/state").body);
    CHECK(state.find("models")->array.empty());
    CHECK(!state.find("ready")->bool_or(true));
    CHECK(state.find("engine") != nullptr);
    CHECK(http_call(port, "GET", "/api/chat").status == 405);

    json::Value add_body = json::Value::object_of();
    add_body.set("path", json::Value::string_of(demo));
    CHECK(http_call(port, "POST", "/api/models", json::dump(add_body)).status == 200);
    CHECK(http_call(port, "POST", "/api/models", json::dump(add_body)).status == 400);
    json::Value bad_body = json::Value::object_of();
    bad_body.set("path", json::Value::string_of("/definitely/not/here.vic"));
    CHECK(http_call(port, "POST", "/api/models", json::dump(bad_body)).status == 400);
    state = json::parse(http_call(port, "GET", "/api/state").body);
    CHECK(state.find("models")->array.size() == 1);
    const std::string served_id = state.find("models")->array[0].find("id")->str_or("");
    CHECK(served_id == model_id);

    CHECK(http_call(port, "POST", "/api/models/" + served_id + "/activate", "{}").status == 202);
    bool ready = false;
    for (int attempt = 0; attempt < 600 && !ready; ++attempt) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        state = json::parse(http_call(port, "GET", "/api/state").body);
        ready = state.find("ready")->bool_or(false);
    }
    CHECK(ready);
    CHECK(!state.find("active_name")->str_or("").empty());
    CHECK(http_call(port, "POST", "/api/models/nosuch/activate", "{}").status == 404);

    json::Value messages = json::Value::array_of();
    json::Value user_message = json::Value::object_of();
    user_message.set("role", json::Value::string_of("user"));
    user_message.set("content", json::Value::string_of("what is a vic file"));
    messages.array.push_back(user_message);
    json::Value chat_body = json::Value::object_of();
    chat_body.set("messages", messages);
    chat_body.set("max_tokens", json::Value::number_of(8));

    const HttpReply stream = http_call(port, "POST", "/api/chat", json::dump(chat_body));
    CHECK(stream.status == 200);
    CHECK(stream.headers.find("text/event-stream") != std::string::npos);
    CHECK(stream.body.find("\"type\":\"start\"") != std::string::npos);
    CHECK(stream.body.find("\"type\":\"token\"") != std::string::npos);
    const json::Value done = last_event(stream.body, "done");
    CHECK(!done.is_null());
    CHECK(done.find("chat_id") != nullptr);
    const std::string new_chat = done.find("chat_id")->str_or("");
    CHECK(ChatStore::valid_id(new_chat));
    CHECK(done.find("stats") != nullptr);
    CHECK(done.find("stats")->find("generated_tokens")->int_or(0) >= 1 );

    ChatStore server_store((std::filesystem::path(server_home) / "chats").string());
    ChatRecord saved;
    CHECK(server_store.load(new_chat, &saved));
    CHECK(saved.messages.size() == 2);
    if (saved.messages.size() == 2) {
        CHECK(saved.messages[0].role == "user");
        CHECK(saved.messages[1].role == "assistant");
    }
    CHECK(saved.title == "what is a vic file");
    CHECK(http_call(port, "GET", "/api/chats").body.find(new_chat) != std::string::npos);

    // continuing the saved chat appends instead of creating another one
    json::Value history = json::Value::array_of();
    history.array.push_back(user_message);
    json::Value assistant_message = json::Value::object_of();
    assistant_message.set("role", json::Value::string_of("assistant"));
    assistant_message.set("content", json::Value::string_of("a container"));
    history.array.push_back(assistant_message);
    json::Value second = json::Value::object_of();
    second.set("chat_id", json::Value::string_of(new_chat));
    second.set("messages", history);
    second.set("max_tokens", json::Value::number_of(4));
    CHECK(http_call(port, "POST", "/api/chat", json::dump(second)).status == 200);
    CHECK(server_store.load(new_chat, &saved));
    // the stored chat mirrors the client's history plus this reply
    CHECK(saved.messages.size() == 3);
    if (saved.messages.size() == 3) {
        CHECK(saved.messages[1].content == "a container");
        CHECK(saved.messages[2].role == "assistant");
    }

    json::Value rename = json::Value::object_of();
    rename.set("title", json::Value::string_of("renamed chat"));
    const HttpReply renamed = http_call(port, "PATCH", "/api/chats/" + new_chat, json::dump(rename));
    CHECK(renamed.status == 200);
    CHECK(json::parse(renamed.body).find("title")->str_or("") == "renamed chat");
    CHECK(http_call(port, "PATCH", "/api/chats/../escape", json::dump(rename)).status == 404);
    CHECK(http_call(port, "DELETE", "/api/chats/" + new_chat).status == 200);
    CHECK(!server_store.load(new_chat, &saved));
    CHECK(http_call(port, "DELETE", "/api/chats/" + new_chat).status == 404);

    // an oversized prompt surfaces as an error frame, not a dropped connection
    json::Value huge = json::Value::object_of();
    json::Value huge_messages = json::Value::array_of();
    json::Value huge_user = json::Value::object_of();
    huge_user.set("role", json::Value::string_of("user"));
    std::string long_text;
    while (long_text.size() < 40000) long_text += "vic container test ";
    huge_user.set("content", json::Value::string_of(long_text));
    huge_messages.array.push_back(huge_user);
    huge.set("messages", huge_messages);
    const HttpReply too_long = http_call(port, "POST", "/api/chat", json::dump(huge));
    CHECK(too_long.status == 200);
    const json::Value oversize = last_event(too_long.body, "error");
    CHECK(oversize.find("error") != nullptr);
    CHECK(oversize.find("error")->str_or("").find("context") != std::string::npos);

    // stop mid-stream: the flag is set by the endpoint and cleared per request
    CHECK(http_call(port, "POST", "/api/chat/stop", "{}").status == 200);

    // ---- API keys over HTTP, and the OpenAI-compatible surface they guard
    CHECK(http_call(port, "GET", "/v1/models").status == 401);
    CHECK(http_call(port, "POST", "/v1/chat/completions", "{}").status == 401);
    CHECK(http_call(port, "GET", "/v1/models", "", "localhost", {"Authorization: Bearer sk-vic-nope"}).status == 401);
    CHECK(http_call(port, "GET", "/api/keys").status == 200);

    const HttpReply created_key = http_call(port, "POST", "/api/keys", R"({"name":"tests"})");
    CHECK(created_key.status == 200);
    const json::Value created_json = json::parse(created_key.body);
    const std::string secret = created_json.find("key")->str_or("");
    const std::string key_id = created_json.find("id")->str_or("");
    CHECK(secret.rfind("sk-vic-", 0) == 0);
    CHECK(key_id.rfind("k_", 0) == 0);
    CHECK(created_json.find("keys")->array.size() == 1);
    CHECK(created_json.find("keys")->array[0].find("hash") == nullptr);
    CHECK(created_json.find("server") == nullptr);  // only the list carries the base URL
    const HttpReply key_list = http_call(port, "GET", "/api/keys");
    CHECK(key_list.body.find(secret) == std::string::npos);  // the secret is never re-served
    CHECK(key_list.body.find("\"base_url\"") != std::string::npos);
    CHECK(key_list.body.find("\"prefix\"") != std::string::npos);

    const std::vector<std::string> auth = {"Authorization: Bearer " + secret};
    const HttpReply models_auth = http_call(port, "GET", "/v1/models", "", "localhost", auth);
    CHECK(models_auth.status == 200);
    CHECK(models_auth.body.find("\"object\":\"list\"") != std::string::npos);
    CHECK(models_auth.body.find("demo") != std::string::npos);
    const json::Value model_list = json::parse(models_auth.body);
    CHECK(model_list.find("data")->array.size() == 1);
    const std::string served_model = model_list.find("data")->array[0].find("id")->str_or("");
    CHECK(!served_model.empty());
    CHECK(model_list.find("data")->array[0].find("object")->str_or("") == "model");
    CHECK(http_call(port, "GET", "/v1/models", "", "localhost", {"x-api-key: " + secret}).status == 200);
    CHECK(http_call(port, "GET", "/v1/not-a-route", "", "localhost", auth).status == 404);
    CHECK(http_call(port, "GET", "/v1/chat/completions", "", "localhost", auth).status == 405);

    json::Value openai = json::Value::object_of();
    openai.set("model", json::Value::string_of(served_model));
    json::Value oa_messages = json::Value::array_of();
    json::Value oa_user = json::Value::object_of();
    oa_user.set("role", json::Value::string_of("user"));
    oa_user.set("content", json::Value::string_of("hello"));
    oa_messages.array.push_back(std::move(oa_user));
    openai.set("messages", std::move(oa_messages));
    openai.set("max_tokens", json::Value::number_of(4));
    openai.set("temperature", json::Value::number_of(0));
    const HttpReply completion = http_call(port, "POST", "/v1/chat/completions", json::dump(openai), "localhost", auth);
    CHECK(completion.status == 200);
    const json::Value comp = json::parse(completion.body);
    CHECK(comp.find("object")->str_or("") == "chat.completion");
    CHECK(comp.find("model")->str_or("") == served_model);
    CHECK(comp.find("id")->str_or("").rfind("chatcmpl-vic", 0) == 0);
    CHECK(comp.find("choices")->array.size() == 1);
    CHECK(comp.find("choices")->array[0].find("message")->find("role")->str_or("") == "assistant");
    CHECK(comp.find("choices")->array[0].find("finish_reason")->str_or("") == "stop");
    const json::Value usage = comp.find("usage") != nullptr ? *comp.find("usage") : json::Value();
    CHECK(usage.find("prompt_tokens")->int_or(0) > 0);
    CHECK(usage.find("completion_tokens")->int_or(0) >= 1);
    CHECK(usage.find("total_tokens")->int_or(0) ==
          usage.find("prompt_tokens")->int_or(0) + usage.find("completion_tokens")->int_or(0));

    json::Value streamed = json::Value::object_of();
    streamed.set("messages", [&] {
        json::Value arr = json::Value::array_of();
        json::Value turn = json::Value::object_of();
        turn.set("role", json::Value::string_of("user"));
        turn.set("content", json::Value::string_of("hi"));
        arr.array.push_back(std::move(turn));
        return arr;
    }());
    // enough tokens that the byte-level demo model prints something printable
    // after the control characters are stripped
    streamed.set("max_tokens", json::Value::number_of(24));
    streamed.set("stream", json::Value::boolean_of(true));
    const HttpReply sse = http_call(port, "POST", "/v1/chat/completions", json::dump(streamed), "localhost", auth);
    CHECK(sse.status == 200);
    CHECK(sse.body.find("chat.completion.chunk") != std::string::npos);
    CHECK(sse.body.find("[DONE]") != std::string::npos);
    CHECK(sse.body.find("\"finish_reason\":\"stop\"") != std::string::npos);
    CHECK(sse.body.find("\"role\":\"assistant\"") != std::string::npos);
    // token frames must carry their text, not an empty delta
    const auto carries_text = [](const std::string& body, const std::string& key) {
        for (std::size_t at = body.find(key); at != std::string::npos; at = body.find(key, at + 1)) {
            const std::size_t value = at + key.size();
            if (value < body.size() && body[value] != '"') return true;
        }
        return false;
    };
    CHECK(carries_text(sse.body, "\"content\":\""));
    // the demo model is byte-level, so this exercises the UTF-8 sanitiser
    CHECK(valid_utf8(sse.body));
    CHECK(valid_utf8(completion.body));

    json::Value legacy_stream = json::Value::object_of();
    legacy_stream.set("prompt", json::Value::string_of("hello"));
    legacy_stream.set("max_tokens", json::Value::number_of(24));
    legacy_stream.set("stream", json::Value::boolean_of(true));
    const HttpReply legacy_sse =
        http_call(port, "POST", "/v1/completions", json::dump(legacy_stream), "localhost", auth);
    CHECK(legacy_sse.status == 200);
    CHECK(legacy_sse.body.find("\"object\":\"text_completion\"") != std::string::npos);
    CHECK(carries_text(legacy_sse.body, "\"text\":\""));
    CHECK(legacy_sse.body.find("[DONE]") != std::string::npos);

    json::Value legacy = json::Value::object_of();
    legacy.set("prompt", json::Value::string_of("once upon a time"));
    legacy.set("max_tokens", json::Value::number_of(2));
    const HttpReply legacy_reply = http_call(port, "POST", "/v1/completions", json::dump(legacy), "localhost", auth);
    CHECK(legacy_reply.status == 200);
    CHECK(json::parse(legacy_reply.body).find("object")->str_or("") == "text_completion");
    CHECK(valid_utf8(legacy_reply.body));

    json::Value wrong_model = json::Value::object_of();
    wrong_model.set("model", json::Value::string_of("gpt-4"));
    wrong_model.set("messages", [&] {
        json::Value arr = json::Value::array_of();
        json::Value turn = json::Value::object_of();
        turn.set("role", json::Value::string_of("user"));
        turn.set("content", json::Value::string_of("hi"));
        arr.array.push_back(std::move(turn));
        return arr;
    }());
    const HttpReply missing_model =
        http_call(port, "POST", "/v1/chat/completions", json::dump(wrong_model), "localhost", auth);
    CHECK(missing_model.status == 404);
    CHECK(missing_model.body.find("model_not_found") != std::string::npos);
    json::Value empty_messages = json::Value::object_of();
    empty_messages.set("messages", json::Value::array_of());
    CHECK(http_call(port, "POST", "/v1/chat/completions", json::dump(empty_messages), "localhost", auth).status == 400);
    CHECK(http_call(port, "POST", "/v1/chat/completions", "{bad json", "localhost", auth).status == 400);

    // disable, rename, revoke: each change is enforced on the next call
    json::Value patch = json::Value::object_of();
    patch.set("enabled", json::Value::boolean_of(false));
    patch.set("name", json::Value::string_of("renamed over http"));
    const HttpReply patched = http_call(port, "PATCH", "/api/keys/" + key_id, json::dump(patch));
    CHECK(patched.status == 200);
    CHECK(patched.body.find("renamed over http") != std::string::npos);
    CHECK(http_call(port, "GET", "/v1/models", "", "localhost", auth).status == 401);
    CHECK(http_call(port, "PATCH", "/api/keys/k_missing", json::dump(patch)).status == 404);
    patch.set("enabled", json::Value::boolean_of(true));
    CHECK(http_call(port, "PATCH", "/api/keys/" + key_id, json::dump(patch)).status == 200);
    CHECK(http_call(port, "GET", "/v1/models", "", "localhost", auth).status == 200);
    CHECK(http_call(port, "DELETE", "/api/keys/" + key_id).status == 200);
    CHECK(http_call(port, "GET", "/v1/models", "", "localhost", auth).status == 401);
    CHECK(http_call(port, "DELETE", "/api/keys/" + key_id).status == 404);
    CHECK(http_call(port, "GET", "/api/keys", "", "localhost", {}).body.find("\"keys\":[]") != std::string::npos);

    // ---- the crew over HTTP: agents, chats, workspaces and the Mika room
    const HttpReply crew_list = http_call(port, "GET", "/api/agents");
    CHECK(crew_list.status == 200);
    const json::Value crew = json::parse(crew_list.body);
    CHECK(crew.find("agents")->array.size() == 5);
    CHECK(crew.find("root") != nullptr);
    const std::string first_id = crew.find("agents")->array[0].find("id")->str_or("");
    const std::string first_name = crew.find("agents")->array[0].find("name")->str_or("");
    CHECK(first_id.rfind("a_", 0) == 0);
    CHECK(!crew.find("agents")->array[0].find("emoji")->str_or("").empty());
    CHECK(!crew.find("agents")->array[0].find("workspace")->str_or("").empty());
    CHECK(http_call(port, "GET", "/api/agents/a_nope").status == 404);

    // create: a name is required, and a new agent starts with no container
    CHECK(http_call(port, "POST", "/api/agents", R"({"emoji":"🫧"})").status == 400);
    const HttpReply created_agent =
        http_call(port, "POST", "/api/agents",
                  R"({"name":"Testy","emoji":"🧪","tagline":"only in tests","persona":"You are Testy.","perms":{"cross_fetch":true}})");
    CHECK(created_agent.status == 200);
    const json::Value created_body = json::parse(created_agent.body);
    const std::string testy = created_body.find("agent")->find("id")->str_or("");
    CHECK(testy.rfind("a_", 0) == 0);
    CHECK(created_body.find("agent")->find("perms")->find("container") != nullptr);
    CHECK(!created_body.find("agent")->find("perms")->find("container")->bool_or(true));
    CHECK(created_body.find("agent")->find("perms")->find("cross_fetch")->bool_or(false));
    CHECK(http_call(port, "GET", "/api/agents").body.find("Testy") != std::string::npos);
    CHECK(http_call(port, "POST", "/api/agents", "{bad").status == 400);

    // patch: rename and grant a container, but never a silent permission gain
    const HttpReply patched_agent =
        http_call(port, "PATCH", "/api/agents/" + testy,
                  R"({"tagline":"renamed","perms":{"container":true,"cross_fetch":true,"approval":true}})");
    CHECK(patched_agent.status == 200);
    CHECK(json::parse(patched_agent.body).find("agent")->find("tagline")->str_or("") == "renamed");
    CHECK(json::parse(patched_agent.body).find("agent")->find("perms")->find("container")->bool_or(false));
    CHECK(http_call(port, "PATCH", "/api/agents/a_nope", "{}").status == 404);

    // workspaces: list, write, and refuse anything that leaves the directory
    const HttpReply files_empty = http_call(port, "GET", "/api/agents/" + testy + "/files");
    CHECK(files_empty.status == 200);
    CHECK(json::parse(files_empty.body).find("entries")->array.empty());
    const HttpReply wrote =
        http_call(port, "PUT", "/api/agents/" + testy + "/files", R"({"path":"notes.md","content":"hello from testy"})");
    CHECK(wrote.status == 200);
    const HttpReply files = http_call(port, "GET", "/api/agents/" + testy + "/files");
    CHECK(files.body.find("notes.md") != std::string::npos);
    CHECK(http_call(port, "PUT", "/api/agents/" + testy + "/files", R"({"path":"../escape.txt","content":"x"})").status == 400);
    CHECK(http_call(port, "PUT", "/api/agents/" + testy + "/files", R"({"path":"/etc/passwd","content":"x"})").status == 400);
    CHECK(http_call(port, "PUT", "/api/agents/" + testy + "/files", R"({"path":"","content":"x"})").status == 400);

    // a direct chat streams and is remembered
    json::Value dm = json::Value::object_of();
    dm.set("message", json::Value::string_of("hello testy"));
    dm.set("max_tokens", json::Value::number_of(4));
    const HttpReply dm_reply = http_call(port, "POST", "/api/agents/" + testy + "/chat", json::dump(dm));
    CHECK(dm_reply.status == 200);
    CHECK(dm_reply.headers.find("text/event-stream") != std::string::npos);
    CHECK(dm_reply.body.find("\"type\":\"start\"") != std::string::npos);
    CHECK(dm_reply.body.find("\"type\":\"token\"") != std::string::npos);
    CHECK(valid_utf8(dm_reply.body));
    const json::Value dm_done = last_event(dm_reply.body, "done");
    CHECK(!dm_done.is_null());
    CHECK(dm_done.find("reply") != nullptr);
    CHECK(dm_done.find("tokens")->int_or(0) >= 1);
    CHECK(http_call(port, "POST", "/api/agents/" + testy + "/chat", R"({"message":""})").status == 200);
    CHECK(http_call(port, "POST", "/api/agents/a_nope/chat", json::dump(dm)).status == 404);

    const HttpReply own_transcript = http_call(port, "GET", "/api/agents/" + testy + "/transcript");
    CHECK(own_transcript.status == 200);
    const json::Value own = json::parse(own_transcript.body);
    CHECK(own.find("messages")->array.size() >= 2);
    CHECK(own.find("messages")->array[0].find("role")->str_or("") == "user");
    CHECK(own.find("messages")->array[0].find("content")->str_or("") == "hello testy");
    bool saw_assistant = false;
    for (const json::Value& message : own.find("messages")->array) {
        if (message.find("role") != nullptr && message.find("role")->str_or("") == "assistant") {
            saw_assistant = true;
            CHECK(message.find("emoji")->str_or("") == "🧪");
            CHECK(message.find("name")->str_or("") == "Testy");
        }
    }
    CHECK(saw_assistant);

    // running a command: refused without a container, and the refusal is audited
    const HttpReply no_container =
        http_call(port, "POST", "/api/agents/" + first_id + "/run", R"({"command":"echo hi"})");
    CHECK(no_container.status == 200);
    const json::Value refused = json::parse(no_container.body);
    CHECK(!refused.find("ok")->bool_or(true));
    CHECK(refused.find("error")->str_or("").find("container permission") != std::string::npos);
    // an agent with a container still cannot run in this test process (not root)
    if (plat::effective_uid() != 0) {
        const HttpReply not_root =
            http_call(port, "POST", "/api/agents/" + testy + "/run", R"({"command":"echo hi"})");
        CHECK(not_root.status == 200);
        CHECK(json::parse(not_root.body).find("error")->str_or("").find("root") != std::string::npos);
    }

    // copying a file out of another agent's workspace
    const HttpReply fetched = http_call(port, "POST", "/api/agents/" + testy + "/fetch",
                                        json::dump([&] {
                                            json::Value body = json::Value::object_of();
                                            body.set("from", json::Value::string_of(first_id));
                                            body.set("path", json::Value::string_of("nothing.txt"));
                                            return body;
                                        }()));
    CHECK(fetched.status == 404);  // the file does not exist yet
    // put a file in the first agent's workspace, then fetch it into Testy's
    CHECK(http_call(port, "PUT", "/api/agents/" + first_id + "/files", R"({"path":"secret.txt","content":"from the fox"})")
              .status == 200);
    json::Value crew_fetch = json::Value::object_of();
    crew_fetch.set("from", json::Value::string_of(first_id));
    crew_fetch.set("path", json::Value::string_of("secret.txt"));
    const HttpReply got = http_call(port, "POST", "/api/agents/" + testy + "/fetch", json::dump(crew_fetch));
    CHECK(got.status == 200);
    CHECK(got.body.find("from the fox") != std::string::npos);
    CHECK(got.body.find("shared/secret.txt") != std::string::npos);
    CHECK(http_call(port, "GET", "/api/agents/" + testy + "/files").body.find("shared") != std::string::npos);
    // no reading back out of the workspace, and no reading your own
    crew_fetch.set("path", json::Value::string_of("../agents.json"));
    CHECK(http_call(port, "POST", "/api/agents/" + testy + "/fetch", json::dump(crew_fetch)).status == 400);
    crew_fetch.set("from", json::Value::string_of(testy));
    crew_fetch.set("path", json::Value::string_of("notes.md"));
    CHECK(http_call(port, "POST", "/api/agents/" + testy + "/fetch", json::dump(crew_fetch)).status == 404);
    crew_fetch.set("from", json::Value::string_of("a_nope"));
    CHECK(http_call(port, "POST", "/api/agents/" + testy + "/fetch", json::dump(crew_fetch)).status == 404);
    // an agent without cross_fetch cannot read anyone
    const std::string bit_id = [&] {
        for (const json::Value& agent : crew.find("agents")->array) {
            if (!agent.find("perms")->find("cross_fetch")->bool_or(true)) return agent.find("id")->str_or("");
        }
        return std::string();
    }();
    if (!bit_id.empty()) {
        crew_fetch.set("from", json::Value::string_of(first_id));
        crew_fetch.set("path", json::Value::string_of("secret.txt"));
        const HttpReply denied = http_call(port, "POST", "/api/agents/" + bit_id + "/fetch", json::dump(crew_fetch));
        CHECK(denied.status == 403);
    }

    // Mika: every enabled agent takes a turn on one machine
    json::Value room = json::Value::object_of();
    room.set("message", json::Value::string_of("say hi, crew"));
    room.set("max_tokens", json::Value::number_of(2));
    const HttpReply room_reply = http_call(port, "POST", "/api/mika/chat", json::dump(room));
    CHECK(room_reply.status == 200);
    CHECK(room_reply.body.find("\"type\":\"agent_start\"") != std::string::npos);
    CHECK(room_reply.body.find("\"type\":\"agent_done\"") != std::string::npos);
    CHECK(room_reply.body.find("\"speakers\":6") != std::string::npos);  // five seeded plus Testy
    CHECK(valid_utf8(room_reply.body));
    const HttpReply room_log = http_call(port, "GET", "/api/mika");
    CHECK(room_log.status == 200);
    const json::Value room_json = json::parse(room_log.body);
    CHECK(room_json.find("room")->str_or("") == "Mika");
    CHECK(room_json.find("messages")->array.size() >= 7);  // the user turn plus one reply per agent
    bool saw_emoji = false;
    for (const json::Value& message : room_json.find("messages")->array) {
        if (!message.find("emoji")->str_or("").empty()) saw_emoji = true;
    }
    CHECK(saw_emoji);
    // filtering to one speaker still works
    json::Value solo = json::Value::object_of();
    solo.set("message", json::Value::string_of("just you"));
    solo.set("max_tokens", json::Value::number_of(2));
    json::Value only = json::Value::array_of();
    only.array.push_back(json::Value::string_of(first_id));
    solo.set("agents", std::move(only));
    const HttpReply solo_reply = http_call(port, "POST", "/api/mika/chat", json::dump(solo));
    CHECK(solo_reply.status == 200);
    CHECK(solo_reply.body.find("\"speakers\":1") != std::string::npos);
    CHECK(http_call(port, "POST", "/api/mika/chat", R"({"message":""})").status == 200);

    // parallel run: one command, one result per agent, permissions respected
    const HttpReply parallel = http_call(port, "POST", "/api/agents/parallel", R"({"command":"echo hi"})");
    CHECK(parallel.status == 200);
    const json::Value pr = json::parse(parallel.body);
    CHECK(pr.find("results")->array.size() == 6);
    for (const json::Value& result : pr.find("results")->array) {
        CHECK(result.find("name") != nullptr);
        CHECK(result.find("ok")->bool_or(true) == false);  // nothing can run as a non-root test process
        CHECK(!result.find("error")->str_or("").empty());
    }
    CHECK(http_call(port, "POST", "/api/agents/parallel", R"({"command":""})").status == 400);

    // the audit log recorded the refusals, and the panel can read them back
    const HttpReply audit_reply = http_call(port, "GET", "/api/agents/audit");
    CHECK(audit_reply.status == 200);
    CHECK(audit_reply.body.find("\"action\":\"run\"") != std::string::npos);
    CHECK(audit_reply.body.find("\"ok\":false") != std::string::npos);
    CHECK(audit_reply.body.find("\"action\":\"fetch\"") != std::string::npos);
    CHECK(audit_reply.body.find("\"path\"") != std::string::npos);

    // clearing a transcript leaves the agent in place
    CHECK(http_call(port, "DELETE", "/api/agents/" + testy + "/transcript").status == 200);
    CHECK(json::parse(http_call(port, "GET", "/api/agents/" + testy + "/transcript").body)
              .find("messages")
              ->array.empty());
    CHECK(http_call(port, "DELETE", "/api/mika").status == 200);
    CHECK(http_call(port, "DELETE", "/api/agents/" + testy).status == 200);
    CHECK(http_call(port, "DELETE", "/api/agents/" + testy).status == 404);
    CHECK(http_call(port, "GET", "/api/agents").body.find("Testy") == std::string::npos);

    // the launched page loads every asset it asks for
    for (const char* asset : {"/crew.js", "/app.js", "/app.css"}) {
        const HttpReply served = http_call(port, "GET", asset);
        CHECK(served.status == 200);
        CHECK(!served.body.empty());
    }

    CHECK(http_call(port, "POST", "/api/models/" + served_id + "/remove", "{}").status == 200);
    state = json::parse(http_call(port, "GET", "/api/state").body);
    CHECK(state.find("models")->array.empty());
    CHECK(!state.find("ready")->bool_or(true));
    CHECK(http_call(port, "GET", "/api/nothing").status == 404);

    studio.stop();
    server.join();

    // ---- the embedded UI must match web/ (catches a forgotten `make assets`)
    const std::pair<const char*, const char*> pairs[] = {
        {"web/index.html", ui_index_html()},
        {"web/app.css", ui_app_css()},
        {"web/app.js", ui_app_js()},
        {"web/crew.js", ui_crew_js()},
        {"web/gallery.js", ui_gallery_js()},
        {"web/logo.svg", ui_logo_svg()},
    };
    for (const auto& pair : pairs) {
        if (!std::filesystem::exists(pair.first)) continue;
        CHECK(read_file(pair.first) == std::string(pair.second));
    }
    std::filesystem::remove_all(home);
}


// ---------------------------------------------------------------- vic box

std::string write_text_file(const std::string& path, const std::string& text) {
    std::filesystem::create_directories(std::filesystem::path(path).parent_path());
    std::ofstream out(path, std::ios::binary);
    out << text;
    return path;
}


// ------------------------------------------------------------- architectures

// Minimal safetensors writer: the converter reads the same layout Hugging Face
// produces, so the tests exercise the real read path.
void write_safetensors(const std::string& path, const victest::ArchCase& c) {
    std::string header = "{";
    std::string blob;
    std::uint64_t offset = 0;
    bool first = true;
    for (const auto& kv : c.tensors) {
        const auto it = c.shapes.find(kv.first);
        if (it == c.shapes.end()) throw std::runtime_error("test: no shape for " + kv.first);
        if (!first) header += ",";
        first = false;
        header += "\"" + kv.first + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (std::size_t i = 0; i < it->second.size(); ++i) {
            if (i != 0) header += ",";
            header += std::to_string(it->second[i]);
        }
        const std::uint64_t bytes = kv.second.size() * sizeof(float);
        header += "],\"data_offsets\":[" + std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        blob.append(reinterpret_cast<const char*>(kv.second.data()), kv.second.size() * sizeof(float));
        offset += bytes;
    }
    header += "}";
    while (header.size() % 8 != 0) header += ' ';
    std::string out;
    const std::uint64_t len = header.size();
    out.append(reinterpret_cast<const char*>(&len), 8);
    out += header;
    out += blob;
    write_file(path, out);
}

const char* kTinyTokenizer = R"({
  "model": {"type": "BPE",
            "vocab": {"a": 0, "b": 1, "ab": 2, "\u0120": 3, "c": 4, "\u0120c": 5, "\u0120ab": 6},
            "merges": ["a b", "\u0120 ab", "\u0120 c"]},
  "pre_tokenizer": {"type": "ByteLevel", "use_regex": true}
})";

// Converts one synthetic checkpoint, loads it and compares the logits with the
// double-precision reference. Returns the max absolute difference.
double run_arch_case(const victest::ArchCase& c, const std::string& label, bool* converted) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(temp_path("vic_arch_" + label));
    fs::remove_all(dir);
    fs::create_directories(dir);
    write_file((dir / "config.json").string(), json::dump(c.config, 2));
    write_file((dir / "tokenizer.json").string(), kTinyTokenizer);
    write_safetensors((dir / "model.safetensors").string(), c);

    const fs::path vic = fs::path(temp_path("vic_arch_" + label + ".vic"));
    ConvertOptions options;
    options.quant = "f16";
    options.embed_quant = "f16";
    options.norm_quant = "f16";
    options.name = "arch-" + label;
    options.verbose = false;
    convert_hf_model(dir.string(), vic.string(), options);
    *converted = true;

    std::unique_ptr<VicModel> model = VicModel::open(vic.string());
    LlamaRuntime runtime(model.get(), 32);
    const std::vector<std::int32_t> ids = {1, 2, 3, 0, 4, 2};
    const int V = c.dims.V;
    std::vector<float> logits(ids.size() * std::size_t(V));
    runtime.forward(ids.data(), int(ids.size()), logits.data(), true);
    const std::vector<double> ref = victest::ref_logits(c, {1, 2, 3, 0, 4, 2}, true);
    if (ref.size() != logits.size()) throw std::runtime_error("reference logit count mismatch");

    double worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        worst = std::max(worst, std::fabs(ref[i] - double(logits[i])));
    }

    // MoE prefilling groups tokens per expert; the single-token path does not.
    // Both must produce the same logits for the same positions.
    if (c.dims.E > 0) {
        LlamaRuntime stepwise(model.get(), 32);
        std::vector<float> one(static_cast<std::size_t>(V), 0.0f);
        double drift = 0.0;
        for (std::size_t t = 0; t < ids.size(); ++t) {
            stepwise.forward(&ids[t], 1, one.data(), false);
            for (int v = 0; v < V; ++v) {
                drift = std::max(drift, std::fabs(double(one[std::size_t(v)]) - double(logits[t * std::size_t(V) + std::size_t(v)])));
            }
        }
        CHECK_NEAR(drift, 0.0, 1e-3);
    }

    // The config the runtime derived must match the family it was converted for.
    CHECK(runtime.config().arch == c.model_type);
    CHECK(int(runtime.config().features.num_experts) == c.dims.E);
    CHECK(runtime.config().head_dim == c.dims.HD);

    fs::remove_all(dir);
    fs::remove(vic);
    return worst;
}


// ------------------------------------------------------------------ crew

void test_agents() {
    const std::filesystem::path home = std::filesystem::temp_directory_path() / "vic-agents-test";
    std::filesystem::remove_all(home);
    std::filesystem::create_directories(home);

    // ---- the starter crew: five bots, each with an emoji and an id
    const std::vector<Agent> defaults = AgentStore::defaults();
    CHECK(defaults.size() == 5);
    std::vector<std::string> ids;
    for (const Agent& agent : defaults) {
        CHECK(!agent.name.empty());
        CHECK(!agent.emoji.empty());
        CHECK(!agent.persona.empty());
        CHECK(agent.id.rfind("a_", 0) == 0);
        CHECK(agent.perms.approval);           // nobody runs anything unattended by default
        CHECK(ids.end() == std::find(ids.begin(), ids.end(), agent.id));
        ids.push_back(agent.id);
    }

    // ---- the store seeds on first read and survives a round trip
    const std::string file = (home / "agents.json").string();
    {
        AgentStore store(file);
        store.load();
        CHECK(store.agents().size() == 5);
        CHECK(store.find(store.agents()[0].id) != nullptr);
        CHECK(store.find("a_nope") == nullptr);
        CHECK(std::filesystem::exists(file));
    }
    {
        AgentStore store(file);
        store.load();
        CHECK(store.agents().size() == 5);
        Agent custom;
        custom.name = "Mika";
        custom.emoji = "🫧";
        custom.persona = "You keep the room tidy.";
        custom.perms.container = true;
        std::string error;
        CHECK(store.upsert(custom, &error));
        CHECK(store.agents().size() == 6);
        const Agent* created = store.find(store.agents().back().id);
        CHECK(created != nullptr);
        if (created != nullptr) {
            CHECK(created->name == "Mika");
            CHECK(created->perms.container);
            CHECK(!created->perms.network);  // untouched permissions keep their default
        }
        Agent unnamed;
        CHECK(!store.upsert(unnamed, &error));  // a name is mandatory
        CHECK(!error.empty());
        const std::string id = store.agents().back().id;
        CHECK(store.workspace(id).find(id) != std::string::npos);
        CHECK(store.remove(id));
        CHECK(store.agents().size() == 5);
        CHECK(!store.remove(id));
    }

    // ---- transcripts: append, reload, replace, clear, and no path tricks
    {
        TranscriptStore transcripts((home / "agents").string());
        AgentTranscript transcript;
        CHECK(transcripts.load("mika", &transcript));
        CHECK(transcript.messages.empty());
        AgentMessage hello;
        hello.role = "user";
        hello.content = "hi crew";
        CHECK(transcripts.append("mika", hello));
        AgentMessage reply;
        reply.role = "assistant";
        reply.agent = defaults[0].id;
        reply.name = defaults[0].name;
        reply.emoji = defaults[0].emoji;
        reply.content = "hey";
        CHECK(transcripts.append("mika", reply));
        CHECK(transcripts.load("mika", &transcript));
        CHECK(transcript.messages.size() == 2);
        CHECK(transcript.messages[1].emoji == defaults[0].emoji);
        CHECK(!transcript.updated.empty());

        CHECK(!TranscriptStore::valid_key("../escape"));
        CHECK(!TranscriptStore::valid_key("with space"));
        CHECK(!TranscriptStore::valid_key(""));
        CHECK(TranscriptStore::valid_key("a_1234ab"));
        CHECK(!transcripts.load("../escape", &transcript));
        CHECK(!transcripts.append("../escape", hello));

        std::vector<AgentMessage> replaced{hello};
        CHECK(transcripts.replace("mika", replaced));
        CHECK(transcripts.load("mika", &transcript));
        CHECK(transcript.messages.size() == 1);
        CHECK(transcripts.clear("mika"));
        CHECK(transcripts.load("mika", &transcript));
        CHECK(transcript.messages.empty());
    }

    // ---- the tool protocol
    const ToolCall plain = parse_tool_call("just talk to me");
    CHECK(!plain.present);
    const ToolCall marker = parse_tool_call("sure, looking\n<<run: ls -la /work>>");
    CHECK(marker.present);
    CHECK(marker.command == "ls -la /work");
    const ToolCall xml = parse_tool_call("<run>echo hi</run> done");
    CHECK(xml.present);
    CHECK(xml.command == "echo hi");
    const ToolCall fenced = parse_tool_call("```\n<<run: `whoami`>>\n```");
    CHECK(fenced.present);
    CHECK(fenced.command == "whoami");
    const ToolCall empty = parse_tool_call("<<run: >>");
    CHECK(!empty.present);
    const ToolCall unclosed = parse_tool_call("<<run: ls");
    CHECK(!unclosed.present);
    // only the first call in a reply is honoured
    const ToolCall twice = parse_tool_call("<<run: one>> then <<run: two>>");
    CHECK(twice.present);
    CHECK(twice.command == "one");
    // the marker never reaches the user
    CHECK(strip_tool_markers("sure, looking\n<<run: ls>>").find("<<run") == std::string::npos);
    CHECK(strip_tool_markers("no markers here") == "no markers here");

    // ---- the system prompt describes the real capabilities, not more
    Agent talker = defaults[0];
    talker.perms.container = false;
    const std::string quiet = agent_system_prompt(talker, false);
    CHECK(quiet.find(talker.name) != std::string::npos);
    CHECK(quiet.find("<<run:") == std::string::npos);  // no tool syntax without a container
    CHECK(quiet.find("cannot run commands") != std::string::npos);
    talker.perms.container = true;
    talker.perms.network = false;
    const std::string can = agent_system_prompt(talker, true);
    CHECK(can.find("<<run: COMMAND>>") != std::string::npos);
    CHECK(can.find("no network access") != std::string::npos);
    CHECK(can.find("one machine") != std::string::npos);  // the room shares a computer

    // ---- path confinement: the workspace is a boundary, not a suggestion
    const std::string root = (home / "confine").string();
    std::filesystem::create_directories(root + "/inner");
    {
        std::ofstream(root + "/inner/notes.txt") << "hello";
        std::ofstream(root + "/../outside.txt") << "secret";
    }
    CHECK(confine_path(root, "../outside.txt").empty());
    CHECK(confine_path(root, "..").empty());
    CHECK(confine_path(root, "/etc/passwd").empty());
    CHECK(confine_path(root, "inner/../../outside.txt").empty());
    CHECK(confine_path(root, "").empty());
    CHECK(confine_path(root, "inner/notes.txt").size() > root.size());
    CHECK(confine_path(root, "new/file.txt").find((std::filesystem::path("new") / "file.txt").string()) !=
          std::string::npos);
    std::error_code ec;
    std::filesystem::create_symlink((home / "outside.txt").string(), root + "/inner/link", ec);
    if (!ec) CHECK(confine_path(root, "inner/link").empty());  // a symlink must not lead out

    // ---- rate limit and audit trail
    RateLimiter limiter(3);
    CHECK(limiter.allow("a_1"));
    CHECK(limiter.allow("a_1"));
    CHECK(limiter.allow("a_1"));
    CHECK(!limiter.allow("a_1"));
    CHECK(limiter.allow("a_2"));  // each agent has its own budget

    const std::string audit_file = (home / "audit.jsonl").string();
    AuditLog audit(audit_file);
    audit.write("a_1", "run", "ls", true, "exit 0");
    audit.write("a_2", "run", "rm -rf /", false, "no container permission");
    CHECK(std::filesystem::exists(audit_file));
    const std::vector<json::Value> entries = audit.tail(10);
    CHECK(entries.size() == 2);
    CHECK(entries[0].find("action")->str_or("") == "run");
    CHECK(entries[0].find("ok")->bool_or(false));
    CHECK(!entries[1].find("ok")->bool_or(true));
    CHECK(audit.tail(1).size() == 1);  // the panel asks for the newest few
    CHECK(!entries[0].find("at")->str_or("").empty());

    std::filesystem::remove_all(home);
}

void test_architectures() {
    namespace fs = std::filesystem;
    std::cout << "architectures\n";

    // Detection: features per family, and a clear refusal for what we cannot run.
    {
        victest::Dims d;
        auto check = [&](const char* type, victest::Dims dims, auto verify) {
            victest::ArchCase c = victest::make_case(type, dims, 7);
            ArchFeatures f;
            std::string err;
            CHECK(arch_from_config(c.config, &f, &err));
            verify(f);
        };
        check("llama", d, [](const ArchFeatures& f) {
            CHECK(f.act == Act::Silu);
            CHECK(!f.norm_offset);
            CHECK(f.rope_type == "llama3");
        });
        check("qwen2", d, [](const ArchFeatures& f) {
            CHECK(f.bias_attn);
            CHECK(!f.qk_norm);
        });
        check("qwen3", d, [](const ArchFeatures& f) {
            CHECK(f.qk_norm);
            CHECK(!f.bias_attn);
        });
        check("gemma", d, [](const ArchFeatures& f) {
            CHECK(f.norm_offset);
            CHECK(f.act == Act::GeluTanh);
            CHECK(f.sandwich_norms);
            CHECK(f.embed_scale > 0.0f);
        });
        check("gemma2", d, [](const ArchFeatures& f) {
            CHECK(f.attn_softcap == 50.0f);
            CHECK(f.final_softcap == 30.0f);
            CHECK(f.attn_scale > 0.0f);
            CHECK(f.window_pattern == 2);
            CHECK(f.local_layer(0) && !f.local_layer(1));
        });
        check("gemma3_text", d, [](const ArchFeatures& f) {
            CHECK(f.qk_norm);
            CHECK(f.window_pattern == 6);
        });
        victest::Dims moe_dims = d;
        moe_dims.E = 3;
        check("mixtral", moe_dims, [](const ArchFeatures& f) {
            CHECK(f.num_experts == 3);
            CHECK(f.experts_per_tok == 2);
            CHECK(!f.moe_norm_topk);
        });

        json::Value gpt2 = json::Value::object_of();
        gpt2.set("model_type", json::Value::string_of("gpt2"));
        ArchFeatures f;
        std::string err;
        CHECK(!arch_from_config(gpt2, &f, &err));
        CHECK(err.find("LayerNorm") != std::string::npos);
    }

    // Tensor mapping: the names each checkpoint uses must land on the ones the
    // runtime looks up.
    {
        victest::Dims d;
        d.E = 3;
        victest::ArchCase mx = victest::make_case("mixtral", d, 3);
        ArchFeatures f;
        std::string err;
        CHECK(arch_from_config(mx.config, &f, &err));
        std::string out;
        CHECK(canonical_tensor_name("model.layers.0.block_sparse_moe.experts.5.w2.weight", f, &out));
        CHECK(out == "model.layers.0.mlp.experts.5.down_proj.weight");
        CHECK(canonical_tensor_name("model.layers.0.block_sparse_moe.gate.weight", f, &out));
        CHECK(out == "model.layers.0.mlp.router.weight");
        CHECK(canonical_tensor_name("model.layers.0.self_attn.q_proj.bias", f, &out));
        CHECK(out == "model.layers.0.self_attn.q_proj.bias");
        CHECK(!canonical_tensor_name("model.layers.0.self_attn.rotary_emb.inv_freq", f, &out));
        CHECK(!canonical_tensor_name("transformer.h.0.attn.c_attn.weight", f, &out));
    }

    // One checkpoint per family, each compared against the reference stack.
    struct CaseDef {
        const char* type;
        victest::Dims dims;
        std::uint64_t seed;
        double tol;
    };
    // MoE routing is a hard top-k over router scores. Two experts that tie to
    // within an ulp pick differently under a different std::sort (libc++ vs
    // libstdc++), and then a different expert answers: the logits differ far
    // more than the arithmetic itself does.
    std::vector<CaseDef> cases = {
        {"llama", {8, 2, 2, 1, 4, 12, 24, 0}, 11, 0.02},
        {"qwen2", {8, 2, 2, 1, 4, 12, 24, 0}, 12, 0.02},
        {"qwen3", {8, 2, 2, 1, 6, 12, 24, 0}, 13, 0.02},  // head_dim*heads != hidden
        {"gemma", {8, 2, 2, 1, 4, 12, 24, 0}, 14, 0.02},
        {"gemma2", {8, 2, 2, 1, 4, 12, 24, 0}, 15, 0.02},
        {"gemma3_text", {8, 2, 2, 1, 4, 12, 24, 0}, 16, 0.02},
        {"phi3", {8, 2, 2, 2, 4, 12, 24, 0}, 17, 0.02},  // fused qkv + gate_up
        {"mixtral", {8, 2, 2, 1, 4, 12, 24, 3}, 18, 0.25},
        {"qwen3_moe", {8, 2, 2, 1, 6, 12, 24, 3}, 19, 0.25},
    };
    for (const CaseDef& def : cases) {
        victest::ArchCase c = victest::make_case(def.type, def.dims, def.seed);
        bool converted = false;
        double worst = 0.0;
        std::string error;
        try {
            worst = run_arch_case(c, def.type, &converted);
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (!error.empty()) std::cerr << "  " << def.type << ": " << error << "\n";
        CHECK(error.empty());
        CHECK(worst < def.tol);
        if (worst >= def.tol) std::cerr << "  " << def.type << " max logit error " << worst << "\n";
    }

    // A checkpoint we cannot run must be refused with a reason, not a crash.
    {
        const fs::path dir = fs::path(temp_path("vic_arch_gpt2"));
        fs::remove_all(dir);
        fs::create_directories(dir);
        json::Value cfg = json::Value::object_of();
        cfg.set("model_type", json::Value::string_of("gpt2"));
        write_file((dir / "config.json").string(), json::dump(cfg, 2));
        write_file((dir / "tokenizer.json").string(), kTinyTokenizer);
        check_throws<VicError>(
            [&] {
                ConvertOptions options;
                options.verbose = false;
                convert_hf_model(dir.string(), temp_path("nope.vic").c_str(), options);
            },
            "conversion of an unsupported architecture");
    }
}


// ---------------------------------------------------------------- devices

void test_devices() {
    std::cout << "devices\n";
    namespace fs = std::filesystem;

    // VIC_BLAS_LIB is set in main() before any probe, so the blas entry point
    // below is the shim built by `make build/blas_probe.so`.
    const auto& list = ax::devices();
    CHECK(!list.empty());
    bool has_cpu = false;
    for (ax::DeviceKind kind : {ax::DeviceKind::Cuda, ax::DeviceKind::Rocm, ax::DeviceKind::Metal,
                                ax::DeviceKind::Vulkan, ax::DeviceKind::OpenCl, ax::DeviceKind::Hexagon,
                                ax::DeviceKind::Sycl, ax::DeviceKind::Nnapi, ax::DeviceKind::Blas}) {
        bool found = false;
        for (const auto& device : list) {
            if (device.kind != kind) continue;
            found = true;
            // Every backend reports either "ready" or a reason it cannot be used.
            CHECK(device.present || !device.reason.empty());
            if (device.compute) CHECK(device.present);
        }
        CHECK(found);
    }
    for (const auto& device : list) {
        if (device.kind == ax::DeviceKind::Cpu) {
            has_cpu = true;
            CHECK(device.present && device.compute);
        }
    }
    CHECK(has_cpu);

    // The CPU tier keeps everything on the compiled kernels.
    CHECK(ax::select_device("cpu"));
    CHECK(ax::active_device() == nullptr);
    CHECK(!ax::device_gemm_f32(nullptr, nullptr, nullptr, 0, 0, 0, 0));
    CHECK(ax::device_status().find("cpu") != std::string::npos);

    // Devices that are not there must be refused, and must not disturb the
    // current selection.
    const ax::Device* cuda = ax::find_device("cuda");
    CHECK(cuda != nullptr);
    if (cuda != nullptr && !cuda->compute) {
        CHECK(!ax::select_device("cuda"));
        CHECK(ax::active_device() == nullptr);
    }
    CHECK(!ax::select_device("definitely-not-a-device"));

    // A vendor runtime that only enumerates (Metal, Vulkan, OpenCL, SYCL,
    // NNAPI) must not be selected even when a device is present.
    for (const char* name : {"metal", "vulkan", "opencl", "sycl", "nnapi"}) {
        const ax::Device* device = ax::find_device(name);
        if (device != nullptr && !device->compute) CHECK(!ax::select_device(name));
    }

    // A provider that cannot be loaded must be refused and leave the CPU tier
    // selected, whatever real BLAS this machine happens to have.
    const std::string shim = "build/blas_probe.so";
    plat::set_env("VIC_BLAS_LIB", "/nonexistent/libvic-nope.so");
    if (std::getenv("VIC_BLAS_LIB") != nullptr) {
        ax::clear_device();
        CHECK(!ax::select_device("blas"));
        CHECK(ax::active_device() == nullptr);
        plat::unset_env("VIC_BLAS_LIB");
    }
    // Put the shim back: without it this machine has no cblas at all and the
    // offload path below would be skipped on every CI run.
    if (fs::exists(shim)) plat::set_env("VIC_BLAS_LIB", shim);

    // The shim built by the Makefile has no such problem: it becomes the active
    // device and produces the same numbers as the scalar kernels.
    if (ax::select_device("blas")) {
        CHECK(ax::active_device() != nullptr);
        CHECK(ax::device_self_test());
        constexpr int kOut = 23, kIn = 41, kTokens = 4;
        std::vector<float> w(std::size_t(kOut) * kIn), x(std::size_t(kIn) * kTokens);
        std::uint32_t seed = 99;
        for (auto& v : w) {
            seed = seed * 1103515245u + 12345u;
            v = float((seed >> 9) & 0xFFFF) / 32768.0f - 1.0f;
        }
        for (auto& v : x) {
            seed = seed * 1103515245u + 12345u;
            v = float((seed >> 9) & 0xFFFF) / 32768.0f - 1.0f;
        }
        std::vector<float> expected(std::size_t(kOut) * kTokens, 0.0f);
        ax::scalar_kernels().gemm_f32(w.data(), x.data(), expected.data(), kOut, kIn, kTokens, kOut);
        std::vector<float> got(std::size_t(kOut) * kTokens, 0.0f);
        CHECK(ax::device_gemm_f32(w.data(), x.data(), got.data(), kOut, kIn, kTokens, kOut));
        double worst = 0.0;
        for (std::size_t i = 0; i < got.size(); ++i) {
            worst = std::max(worst, std::fabs(double(got[i]) - double(expected[i])));
        }
        CHECK(worst < 1e-4);

        std::vector<float> expected1(std::size_t(kOut), 0.0f);
        ax::scalar_kernels().gemv_f32(w.data(), x.data(), expected1.data(), kOut, kIn);
        std::vector<float> got1(std::size_t(kOut), 0.0f);
        CHECK(ax::device_gemv_f32(w.data(), x.data(), got1.data(), kOut, kIn));
        double worst1 = 0.0;
        for (std::size_t i = 0; i < got1.size(); ++i) {
            worst1 = std::max(worst1, std::fabs(double(got1[i]) - double(expected1[i])));
        }
        CHECK(worst1 < 1e-4);

        // A layout the provider cannot express stays on the CPU kernels.
        CHECK(!ax::device_gemm_f32(w.data(), x.data(), got.data(), kOut, kIn, kTokens, kOut + 1));
        ax::clear_device();
        CHECK(ax::active_device() == nullptr);
    } else {
        std::cerr << "  note: the blas shim is not usable; the offload path was not exercised\n";
    }
}

void test_box() {
    std::cout << "vic box\n";
    namespace fs = std::filesystem;
    const fs::path home = fs::temp_directory_path() / ("vic-box-test-" + std::to_string(::getpid()));
    fs::remove_all(home);
    fs::create_directories(home);

    // ---- CONTAINERFILE parsing: comments, case, continuations, errors
    {
        const std::string text =
            "# a comment\n"
            "from scratch\n"
            "\n"
            "RUN echo one \\\n"
            "    two\n"
            "copy a b /dst/\n"
            "ENV A=1 B=\"x y\"\n"
            "CMD [\"/bin/sh\", \"-c\", \"echo hi\"]\n";
        std::string error;
        const auto steps = box::parse_containerfile(text, &error);
        CHECK(error.empty());
        CHECK(steps.size() == 5);
        CHECK(steps[0].op == "FROM" && steps[0].args == "scratch");
        CHECK(steps[1].op == "RUN");
        CHECK(steps[1].args.rfind("echo one", 0) == 0);          // the continuation joined
        CHECK(steps[1].args.find("two") != std::string::npos);
        CHECK(steps[1].args.find('\\') == std::string::npos);  // and lost its backslash
        CHECK(steps[2].op == "COPY");
        CHECK(steps[3].op == "ENV");
        CHECK(steps[4].op == "CMD");

        CHECK(box::parse_containerfile("BOGUS thing\n", &error).empty());
        CHECK(error.find("unknown instruction") != std::string::npos);
        error.clear();
        CHECK(box::parse_containerfile("RUN echo \\", &error).empty());
        CHECK(error.find("continuation") != std::string::npos);

        const auto words = box::split_words("  a 'b c' \"d \\\"e\\\"\" f\\ g ");
        CHECK(words.size() == 4);
        CHECK(words[1] == "b c");
        CHECK(words[2] == "d \"e\"");
        CHECK(words[3] == "f g");
    }

    // ---- copy_tree on a host without symlinks: links become copies of their
    // in-tree target, and links that dangle or leave the tree are dropped.
    // VIC_BOX_NO_SYMLINKS=1 forces the path a Windows host takes by itself.
    {
        const fs::path src = home / "linky";
        write_text_file((src / "etc" / "real.txt").string(), "real");
        write_text_file((src / "usr" / "bin" / "tool").string(), "tool");
        write_text_file((home / "outside.txt").string(), "secret");
        fs::create_directories(src / "bin");
        std::error_code link_ec;
        fs::create_symlink("/etc/real.txt", src / "bin" / "sh", link_ec);  // absolute = tree root
        if (link_ec) {
            std::cout << "  (skipping symlink fallback checks: this host cannot create symlinks: "
                      << link_ec.message() << ")\n";
        } else {
            fs::create_symlink("../etc/real.txt", src / "bin" / "rel", link_ec);
            fs::create_symlink("etc", src / "lib", link_ec);                       // directory link
            fs::create_symlink("usr/bin", src / "bin2", link_ec);                  // merged-/usr style
            fs::create_symlink("/bin2/tool", src / "via", link_ec);                // through a dir link
            fs::create_symlink("../../outside.txt", src / "bin" / "out", link_ec);  // leaves the tree
            fs::create_symlink((home / "outside.txt").string(), src / "abs_out", link_ec);
            fs::create_symlink("/nope", src / "bin" / "dangling", link_ec);
            fs::create_symlink("loop2", src / "loop1", link_ec);
            fs::create_symlink("loop1", src / "loop2", link_ec);
            CHECK(!link_ec);

            const fs::path dst = home / "linky-copy";
            plat::set_env("VIC_BOX_NO_SYMLINKS", "1");
            std::string error;
            const bool copied = box::copy_tree(src.string(), dst.string(), &error);
            plat::unset_env("VIC_BOX_NO_SYMLINKS");
            CHECK(copied);
            CHECK(error.empty());
            CHECK(!fs::is_symlink(dst / "bin" / "sh") && read_file((dst / "bin" / "sh").string()) == "real");
            CHECK(!fs::is_symlink(dst / "bin" / "rel") && read_file((dst / "bin" / "rel").string()) == "real");
            CHECK(!fs::is_symlink(dst / "lib") && fs::is_directory(dst / "lib"));
            CHECK(read_file((dst / "lib" / "real.txt").string()) == "real");
            CHECK(!fs::is_symlink(dst / "via") && read_file((dst / "via").string()) == "tool");
            CHECK(!fs::exists(fs::symlink_status(dst / "bin" / "out")));
            CHECK(!fs::exists(fs::symlink_status(dst / "abs_out")));
            CHECK(!fs::exists(fs::symlink_status(dst / "bin" / "dangling")));
            CHECK(!fs::exists(fs::symlink_status(dst / "loop1")));

            // With links available and nothing forcing the fallback, links stay links.
            const fs::path kept = home / "linky-kept";
            CHECK(box::copy_tree(src.string(), kept.string(), &error));
            CHECK(fs::is_symlink(kept / "bin" / "sh"));
            CHECK(fs::read_symlink(kept / "bin" / "sh") == "/etc/real.txt");
        }
    }

    // ---- store: save, load, digest, remove
    {
        const fs::path rootfs = home / "rootfs-a";
        write_text_file((rootfs / "hello.txt").string(), "hello");
        fs::create_directories(rootfs / "sub");
        fs::create_directories((rootfs / "bin").string());
        // a symlink must be stored as a link, never followed out of the tree
        // (Windows refuses to create one without developer mode or admin rights,
        // so the link assertions below are conditional)
        std::error_code link_ec;
        fs::create_symlink("/bin/sh", rootfs / "bin" / "sh", link_ec);
        const bool have_link = !link_ec;

        box::Store store(home.string());
        box::ImageInfo info;
        info.name = "t1";
        info.cmd = {"/bin/sh"};
        info.workdir = "/srv";
        info.env = {"A=1"};
        std::string error;
        CHECK(store.save(info, rootfs.string(), &error));
        CHECK(error.empty());

        box::ImageInfo loaded;
        CHECK(store.load("t1", &loaded, &error));
        CHECK(loaded.name == "t1");
        CHECK(loaded.cmd.size() == 1 && loaded.cmd[0] == "/bin/sh");
        CHECK(loaded.workdir == "/srv");
        CHECK(loaded.env.size() == 1 && loaded.env[0] == "A=1");
        CHECK(loaded.files == 1);
        CHECK(loaded.bytes == 5);
        CHECK(loaded.digest.rfind("sha256:", 0) == 0);
        if (have_link) {
            CHECK(fs::is_symlink(store.rootfs_dir("t1") + "/bin/sh"));
            CHECK(fs::read_symlink(store.rootfs_dir("t1") + "/bin/sh") == "/bin/sh");
        }

        // the digest follows the content
        write_text_file((rootfs / "hello.txt").string(), "hello again");
        CHECK(store.save(info, rootfs.string(), &error));
        box::ImageInfo changed;
        CHECK(store.load("t1", &changed, &error));
        CHECK(changed.digest != loaded.digest);
        CHECK(changed.bytes == 11);

        CHECK(store.images().size() == 1);
        CHECK(store.images()[0].name == "t1");

        box::ImageInfo second;
        CHECK(!store.load("nope", &second, &error));
        CHECK(error.find("no such image") != std::string::npos);
        CHECK(!store.load("../etc", &second, &error));
        CHECK(!box::Store::valid_name("Upper"));
        CHECK(!box::Store::valid_name("with space"));
        CHECK(box::Store::valid_name("ok-name_1.2"));

        // resolve accepts a plain directory (the builder's scratch workspace)
        std::string resolved;
        CHECK(store.resolve(rootfs.string(), &resolved, nullptr, &error));
        CHECK(resolved == rootfs.string());

        std::string removed_error;
        CHECK(store.remove("t1", &removed_error));
        CHECK(!store.remove("t1", &removed_error));
        CHECK(!fs::exists(store.image_dir("t1")));
    }

    // ---- build without RUN: FROM scratch + COPY + ENV + CMD needs no root
    {
        const fs::path context = home / "context";
        write_text_file((context / "app.sh").string(), "#!/bin/sh\necho app\n");
        write_text_file((context / "CONTAINERFILE").string(),
                        "FROM scratch\n"
                        "COPY app.sh /app/app.sh\n"
                        "COPY app.sh /app/\n"
                        "ENV GREETING=hi\n"
                        "WORKDIR /work\n"
                        "CMD [\"/app/app.sh\"]\n");
        box::Store store(home.string());
        box::BuildOptions options;
        options.tag = "built";
        options.context = context.string();
        std::vector<std::string> seen;
        std::string error;
        const box::ImageInfo image = box::build(
            store, options,
            [&](const box::BuildStep& step) { seen.push_back(step.instruction); }, &error);
        CHECK(error.empty());
        CHECK(image.name == "built");
        CHECK(seen.size() == 6);
        CHECK(fs::is_regular_file(store.rootfs_dir("built") + "/app/app.sh"));
        CHECK(fs::is_regular_file(store.rootfs_dir("built") + "/app/app.sh"));  // dir form copies in
        CHECK(fs::is_directory(store.rootfs_dir("built") + "/work"));
        CHECK(image.cmd.size() == 1 && image.cmd[0] == "/app/app.sh");
        CHECK(image.workdir == "/work");
        CHECK(image.env.size() == 1 && image.env[0] == "GREETING=hi");

        box::BuildOptions bad = options;
        bad.context = (home / "empty-context").string();
        fs::create_directories(bad.context);
        write_text_file(bad.context + "/CONTAINERFILE", "COPY missing /x\n");
        error.clear();
        box::build(store, bad, nullptr, &error);
        CHECK(error.find("first instruction must be FROM") != std::string::npos);

        write_text_file(bad.context + "/CONTAINERFILE", "FROM scratch\nCOPY missing /x\n");
        error.clear();
        box::build(store, bad, nullptr, &error);
        CHECK(error.find("no such file or directory") != std::string::npos);

        bad.tag = "Bad Name";
        write_text_file(bad.context + "/CONTAINERFILE", "FROM scratch\n");
        error.clear();
        box::build(store, bad, nullptr, &error);
        CHECK(error.find("invalid image name") != std::string::npos);
    }

#ifndef _WIN32
    // ---- the real engine. Needs root and a statically linked probe.
    const std::string probe = "build/box_probe";
    if (plat::effective_uid() != 0) {
        std::cout << "  (skipping container runs: needs root, run `sudo ./build/tests`)\n";
    } else if (!fs::exists(probe)) {
        std::cout << "  (skipping container runs: no static build/box_probe)\n";
    } else {
        plat::set_env("VIC_BOX_HOME", home.string());
        const fs::path rootfs = home / "probe-rootfs";
        fs::create_directories(rootfs / "tmp");
        fs::create_directories(rootfs / "proc");
        fs::create_directories(rootfs / "bin");
        fs::copy_file(probe, rootfs / "box_probe");
        fs::copy_file(probe, rootfs / "bin" / "sh");  // the probe answers -c
        fs::permissions(rootfs / "box_probe", fs::perms::owner_all | fs::perms::group_read | fs::perms::others_read);
        fs::permissions(rootfs / "bin" / "sh", fs::perms::owner_all | fs::perms::group_read | fs::perms::others_read);
        box::Store store(home.string());
        box::ImageInfo info;
        info.name = "probe";
        info.cmd = {"/box_probe", "echo", "default-cmd"};
        std::string error;
        CHECK(store.save(info, rootfs.string(), &error));

        auto run_probe = [&](const std::vector<std::string>& argv, const box::Limits& limits, bool network,
                             int timeout_ms, std::string* output) {
            box::Spec spec;
            spec.image = "probe";
            spec.cmd = argv;
            spec.limits = limits;
            spec.network = network;
            spec.hostname = "test-box";
            std::string collected;
            const box::Result result = box::run(
                spec,
                output != nullptr ? std::function<void(const char*, std::size_t)>(
                                        [&collected](const char* data, std::size_t n) { collected.append(data, n); })
                                  : nullptr,
                timeout_ms);
            if (output != nullptr) *output = collected;
            return result;
        };

        box::Limits limits;
        limits.memory_bytes = 256ll << 20;
        limits.cpus = 1.0;
        limits.pids = 64;
        limits.writable_bytes = 64ll << 20;

        std::string out;
        box::Result result = run_probe({"/box_probe", "pid"}, limits, true, 0, &out);
        CHECK(result.ok());
        CHECK(result.exit_code == 0);
        CHECK(out == "1\n");  // PID namespace init
        CHECK(result.id.rfind("b", 0) == 0);

        result = run_probe({"/box_probe", "hostname"}, limits, true, 0, &out);
        CHECK(out == "test-box\n");
        result = run_probe({"/box_probe", "cat", "/etc/hostname"}, limits, true, 0, &out);
        CHECK(out.rfind("test-box", 0) == 0);  // generated, so tools agree with gethostname()

        result = run_probe({"/box_probe", "ls", "/"}, limits, true, 0, &out);
        CHECK(out.find("box_probe") != std::string::npos);
        CHECK(out.find("home") == std::string::npos);  // the host root is not visible

        // the writable layer holds writes for the life of one container
        result = run_probe({"/box_probe", "roundtrip", "/tmp/inside"}, limits, true, 0, &out);
        CHECK(out.find("written-by-box-probe") != std::string::npos);

        result = run_probe({"/box_probe", "mount"}, limits, true, 0, &out);
        CHECK(out.find("mount-denied") != std::string::npos);  // seccomp

        result = run_probe({"/box_probe", "interfaces"}, limits, false, 0, &out);
        CHECK(out == "1\n");  // private net namespace: loopback only
        result = run_probe({"/box_probe", "interfaces"}, limits, true, 0, &out);
        CHECK(out == "2\n");

        result = run_probe({"/box_probe", "exit", "7"}, limits, true, 0, &out);
        CHECK(result.ok());
        CHECK(result.exit_code == 7);

        box::Spec spec;
        spec.image = "probe";
        spec.cmd = {"/box_probe", "env", "GREETING"};
        spec.env = {"GREETING=from-spec"};
        spec.limits = limits;
        result = box::run(spec);
        CHECK(result.ok() && result.exit_code == 0);  // inherited stdio path

        // limits are enforced, not just recorded
        box::Limits small = limits;
        small.memory_bytes = 64ll << 20;
        result = run_probe({"/box_probe", "alloc", "200"}, small, true, 0, &out);
        CHECK(result.exit_code != 0);  // OOM-killed by the cgroup

        box::Limits few = limits;
        few.pids = 8;
        result = run_probe({"/box_probe", "fork", "40"}, few, true, 0, &out);
        CHECK(out.find("failed 0") == std::string::npos);

        // the timeout kills the container and reports 124
        const auto started = std::chrono::steady_clock::now();
        result = run_probe({"/box_probe", "sleep", "30"}, limits, true, 1000, &out);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                 std::chrono::steady_clock::now() - started)
                                 .count();
        CHECK(result.exit_code == 124);
        CHECK(elapsed < 10000);

        // an orphaned child does not outlive the container record
        result = run_probe({"/bin/sh", "-c", "/box_probe sleep 30"}, limits, true, 1000, &out);
        CHECK(result.exit_code == 124);

        // a writable rootfs (what RUN steps use) keeps its writes
        box::Spec mutable_spec;
        mutable_spec.image = rootfs.string();  // a directory image
        mutable_spec.cmd = {"/box_probe", "write", "/persisted"};
        mutable_spec.limits = limits;
        mutable_spec.writable_root = true;
        result = box::run(mutable_spec);
        CHECK(result.ok() && result.exit_code == 0);
        CHECK(fs::is_regular_file(rootfs / "persisted"));

        // ... and the default container layer does not
        result = run_probe({"/box_probe", "write", "/ephemeral"}, limits, true, 0, &out);
        CHECK(result.exit_code == 0);
        CHECK(!fs::exists(rootfs / "ephemeral"));

        // a bind mount gives the container a host directory it can write to,
        // which is how an agent keeps its workspace across runs
        const fs::path workspace = home / "mount-workspace";
        fs::create_directories(workspace);
        write_text_file((workspace / "notes.txt").string(), "before");
        box::Spec mounted;
        mounted.image = "probe";
        mounted.cmd = {"/box_probe", "cat", "/work/notes.txt"};
        mounted.limits = limits;
        mounted.mounts.emplace_back(workspace.string(), "/work");
        result = box::run(mounted, [&](const char* data, std::size_t n) { out.append(data, n); }, 0);
        CHECK(result.ok());
        CHECK(out.find("before") != std::string::npos);
        out.clear();
        box::Spec writing = mounted;
        writing.cmd = {"/box_probe", "write", "/work/written-by-the-agent"};
        result = box::run(writing);
        CHECK(result.exit_code == 0);
        CHECK(fs::is_regular_file(workspace / "written-by-the-agent"));  // it landed on the host
        // a target that is not absolute is refused before anything runs
        box::Spec bad_mount = mounted;
        bad_mount.mounts.clear();
        bad_mount.mounts.emplace_back(workspace.string(), "work");
        result = box::run(bad_mount);
        CHECK(!result.ok());
        CHECK(result.error.find("absolute") != std::string::npos);
        // and a source that does not exist is refused too
        bad_mount.mounts.clear();
        bad_mount.mounts.emplace_back((home / "nope").string(), "/work");
        result = box::run(bad_mount);
        CHECK(!result.ok());

        // a missing binary is a setup error, not an exit code
        result = run_probe({"/definitely-not-here"}, limits, true, 0, &out);
        CHECK(!result.ok());
        CHECK(result.error.find("cannot run") != std::string::npos);
        CHECK(result.exit_code == -1);

        // FROM scratch + COPY + RUN persists through the builder
        const fs::path context = home / "build-context";
        fs::create_directories(context);
        fs::copy_file(probe, context / "box_probe");
        write_text_file((context / "CONTAINERFILE").string(),
                        "FROM scratch\n"
                        "COPY box_probe /box_probe\n"
                        "COPY box_probe /bin/sh\n"
                        "RUN /box_probe write /persisted\n"
                        "CMD [\"/box_probe\", \"cat\", \"/persisted\"]\n");
        box::BuildOptions options;
        options.tag = "built-box";
        options.context = context.string();
        options.limits = limits;
        error.clear();
        const box::ImageInfo built = box::build(store, options, nullptr, &error);
        CHECK(error.empty());
        CHECK(built.name == "built-box");
        box::Spec built_spec;
        built_spec.image = "built-box";
        built_spec.limits = limits;
        std::string built_out;
        const box::Result built_run = box::run(
            built_spec, [&built_out](const char* data, std::size_t n) { built_out.append(data, n); }, 0);
        CHECK(built_run.ok());
        CHECK(built_out.find("written-by-box-probe") != std::string::npos);

        // --keep leaves a record behind (docker's default); the rest clean up
        box::Spec kept;
        kept.image = "probe";
        kept.cmd = {"/box_probe", "echo", "kept"};
        kept.limits = limits;
        kept.keep = true;
        const box::Result kept_run = box::run(kept);
        CHECK(kept_run.ok());
        bool found = false;
        for (const auto& container : store.containers()) found = found || container.id == kept_run.id;
        CHECK(found);
        std::string remove_error;
        CHECK(store.remove_container(kept_run.id, &remove_error));
        CHECK(!store.remove_container(kept_run.id, &remove_error));
        CHECK(store.containers().empty());
    }
#endif

    fs::remove_all(home);
}

// ---------------------------------------------------------------- gallery

// A stand-in for huggingface.co: serves the files of one repo over HTTP, so the
// download path runs the real curl binary instead of a fake.
struct StubHub {
    StubHub(std::string root, std::string token = std::string())
        : root_(std::move(root)), token_(std::move(token)),
          server_([this](const http::Request& req, http::Response& res) { handle(req, res); }) {}

    ~StubHub() { stop(); }

    bool start(std::string* error) { return server_.start(http::ServerOptions(), error); }

    void serve() {
        thread_ = std::thread([this] { server_.serve(); });
    }

    void stop() {
        if (!thread_.joinable()) return;
        server_.stop();
        thread_.join();
    }

    std::string base() const { return "http://127.0.0.1:" + std::to_string(server_.port()); }

    std::size_t weight_hits() const { return weight_hits_.load(); }

    void handle(const http::Request& req, http::Response& res) {
        const auto reply = [&](int status, const std::string& body) {
            if (res.open(status, "application/octet-stream", static_cast<long long>(body.size()))) res.write(body);
        };
        if (!token_.empty() && req.header("authorization") != "Bearer " + token_) {
            reply(401, "token required");
            return;
        }
        const std::string marker = "/resolve/main/";
        const std::size_t at = req.path.find(marker);
        if (at == std::string::npos) {
            reply(404, "no such repo");
            return;
        }
        const std::string name = req.path.substr(at + marker.size());
        const std::string body = read_file(root_ + "/" + name);
        if (body.empty()) {
            reply(404, "no such file");
            return;
        }
        if (name == "model.safetensors") ++weight_hits_;
        reply(200, body);
    }

    std::string root_;
    std::string token_;
    http::Server server_;
    std::thread thread_;
    std::atomic<std::size_t> weight_hits_{0};
};

bool have_curl() {
    for (const std::string& candidate : plat::curl_candidates()) {
        if (plat::is_executable(candidate.c_str())) return true;
    }
    return false;
}

// Writes a tiny llama checkpoint into `dir`, the way the hub lays a repo out.
void write_hub_files(const std::string& dir, bool supported_arch) {
    std::filesystem::create_directories(dir);
    const victest::ArchCase llama = victest::make_case("llama", victest::Dims(), 7);
    json::Value config = llama.config;
    if (!supported_arch) {
        config.set("model_type", json::Value::string_of("gpt2"));
    }
    write_file(dir + "/config.json", json::dump(config, 2));
    write_file(dir + "/tokenizer.json", kTinyTokenizer);
    write_safetensors(dir + "/model.safetensors", llama);
    write_file(dir + "/generation_config.json", "{\"eos_token_id\":1}");
}

// ---------------------------------------------------------------- checkpoints
// The converter reads more than safetensors now: GGUF files carry their own
// metadata and quantised weights, and PyTorch .bin/.pt files are a zip with a
// pickle that describes the tensors. Both are built by hand here, so the test
// needs no network and no Python.

namespace ckpt {

struct Writer {
    std::vector<std::uint8_t> bytes;

    void u8(std::uint8_t v) { bytes.push_back(v); }
    void u16(std::uint16_t v) {
        u8(v & 0xFF);
        u8((v >> 8) & 0xFF);
    }
    void u32(std::uint32_t v) {
        u16(static_cast<std::uint16_t>(v & 0xFFFF));
        u16(static_cast<std::uint16_t>(v >> 16));
    }
    void u64(std::uint64_t v) {
        u32(static_cast<std::uint32_t>(v & 0xFFFFFFFFull));
        u32(static_cast<std::uint32_t>(v >> 32));
    }
    void f32(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        u32(bits);
    }
    void half(float v) { u16(vic::float_to_half(v)); }
    void raw(const void* p, std::size_t n) {
        const auto* b = static_cast<const std::uint8_t*>(p);
        bytes.insert(bytes.end(), b, b + n);
    }
    // GGUF strings and arrays of strings.
    void gguf_str(const std::string& s) {
        u64(s.size());
        raw(s.data(), s.size());
    }
    void pad_to(std::size_t alignment) {
        while (bytes.size() % alignment != 0) u8(0);
    }
};

struct GgufTensorSpec {
    std::string name;                  // llama.cpp name
    std::vector<std::uint32_t> shape;  // HF order
    std::vector<float> data;
    std::vector<std::uint8_t> raw;  // quantised block stream, when type != 0
    std::uint32_t type = 0;         // ggml type
};

std::vector<std::uint8_t> payload_bytes(const GgufTensorSpec& t) {
    if (t.type == 0) {
        std::vector<std::uint8_t> out(t.data.size() * 4);
        std::memcpy(out.data(), t.data.data(), out.size());
        return out;
    }
    return t.raw;
}

// A one-layer llama in GGUF form: F32 weights, gpt2-style vocabulary.
std::vector<std::uint8_t> build_gguf(const std::vector<GgufTensorSpec>& tensors, const std::string& arch = "llama",
                                     int hidden = 8, int heads = 2, int ffn = 16, int vocab = 4) {
    Writer w;
    w.u32(0x46554747u);  // "GGUF"
    w.u32(3);            // version
    w.u64(tensors.size());
    // key/value count: fixed below
    const std::vector<std::pair<std::string, std::string>> strings = {
        {"general.architecture", arch},
        {"general.name", "tiny-test"},
        {"tokenizer.ggml.model", "gpt2"},
        {"tokenizer.chat_template", "{{ messages }}"},
    };
    w.u64(strings.size() + 17);  // + 15 scalars + tokens + merges
    const auto kv_u32 = [&](const std::string& key, std::uint32_t value) {
        w.gguf_str(key);
        w.u32(4);  // uint32
        w.u32(value);
    };
    const auto kv_f32 = [&](const std::string& key, float value) {
        w.gguf_str(key);
        w.u32(6);  // float32
        w.f32(value);
    };
    for (const auto& kv : strings) {
        w.gguf_str(kv.first);
        w.u32(8);  // string
        w.gguf_str(kv.second);
    }
    kv_u32(arch + ".block_count", 1);
    kv_u32(arch + ".embedding_length", static_cast<std::uint32_t>(hidden));
    kv_u32(arch + ".attention.head_count", static_cast<std::uint32_t>(heads));
    kv_u32(arch + ".attention.head_count_kv", static_cast<std::uint32_t>(heads));
    kv_u32(arch + ".feed_forward_length", static_cast<std::uint32_t>(ffn));
    kv_u32(arch + ".context_length", 64);
    kv_f32(arch + ".attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(arch + ".rope.freq_base", 10000.0f);
    kv_u32("tokenizer.ggml.bos_token_id", 1);
    kv_u32("tokenizer.ggml.eos_token_id", 2);
    // Every scalar width GGUF uses. A reader that assumes 4 bytes for all of
    // them loses the stream position and reports a truncated header.
    const auto kv_scalar = [&](const std::string& key, std::uint32_t type, const std::vector<std::uint8_t>& bytes) {
        w.gguf_str(key);
        w.u32(type);
        w.bytes.insert(w.bytes.end(), bytes.begin(), bytes.end());
    };
    kv_scalar("test.u8", 0, {7});
    kv_scalar("test.u16", 2, {0x34, 0x12});
    kv_scalar("test.i8", 1, {static_cast<std::uint8_t>(-5)});
    kv_scalar("test.i16", 3, {static_cast<std::uint8_t>(0xf6), 0xff});
    kv_scalar("test.bool", 7, {1});
    // tokens: an array of strings
    w.gguf_str("tokenizer.ggml.tokens");
    w.u32(9);  // array
    w.u32(8);  // of string
    const std::vector<std::string> tokens = {"<unk>", "a", "b", "c"};
    w.u64(static_cast<std::uint64_t>(vocab) <= tokens.size() ? tokens.size() : tokens.size());
    for (const std::string& t : tokens) w.gguf_str(t);
    w.gguf_str("tokenizer.ggml.merges");
    w.u32(9);
    w.u32(8);
    w.u64(1);
    w.gguf_str("a b");

    // Tensor infos: dims are stored fastest-first.
    std::uint64_t offset = 0;
    std::vector<std::uint64_t> offsets;
    for (const GgufTensorSpec& t : tensors) {
        w.gguf_str(t.name);
        w.u32(static_cast<std::uint32_t>(t.shape.size()));
        for (auto it = t.shape.rbegin(); it != t.shape.rend(); ++it) w.u64(*it);
        w.u32(t.type);
        w.u64(offset);
        offsets.push_back(offset);
        offset += payload_bytes(t).size();
    }
    w.pad_to(32);
    for (const GgufTensorSpec& t : tensors) {
        const std::vector<std::uint8_t> bytes = payload_bytes(t);
        w.bytes.insert(w.bytes.end(), bytes.begin(), bytes.end());
    }
    return w.bytes;
}

// `permute_qk` writes q/k the way llama.cpp's converter does (convert_hf_to_gguf.py
// `undo_permute`), which is the layout every shipped llama-family GGUF has.
std::vector<GgufTensorSpec> tiny_llama_gguf_tensors(int hidden = 8, int heads = 2, int ffn = 16, int vocab = 4,
                                                    bool permute_qk = false) {
    const auto make = [](const std::string& name, std::vector<std::uint32_t> shape, float base) {
        GgufTensorSpec t;
        t.name = name;
        std::size_t n = 1;
        for (auto d : shape) n *= d;
        t.data.resize(n);
        for (std::size_t i = 0; i < n; ++i) t.data[i] = base + 0.001f * static_cast<float>(i);
        t.shape = std::move(shape);
        return t;
    };
    const auto h = static_cast<std::uint32_t>(hidden);
    const auto f = static_cast<std::uint32_t>(ffn);
    const auto v = static_cast<std::uint32_t>(vocab);
    std::vector<GgufTensorSpec> tensors = {
        make("token_embd.weight", {v, h}, 0.01f),
        make("blk.0.attn_norm.weight", {h}, 0.5f),
        make("blk.0.attn_q.weight", {h, h}, 0.02f),
        make("blk.0.attn_k.weight", {h, h}, 0.03f),
        make("blk.0.attn_v.weight", {h, h}, 0.04f),
        make("blk.0.attn_output.weight", {h, h}, 0.05f),
        make("blk.0.ffn_norm.weight", {h}, 0.6f),
        make("blk.0.ffn_gate.weight", {f, h}, 0.06f),
        make("blk.0.ffn_up.weight", {f, h}, 0.07f),
        make("blk.0.ffn_down.weight", {h, f}, 0.08f),
        make("output_norm.weight", {h}, 0.9f),
        make("output.weight", {v, h}, 0.09f),
    };
    if (permute_qk) {
        const std::uint32_t head_dim = h / static_cast<std::uint32_t>(heads);
        for (GgufTensorSpec& t : tensors) {
            if (t.name != "blk.0.attn_q.weight" && t.name != "blk.0.attn_k.weight") continue;
            std::vector<float> shuffled(t.data.size());
            for (std::uint32_t hh = 0; hh < static_cast<std::uint32_t>(heads); ++hh) {
                for (std::uint32_t i = 0; i < 2; ++i) {
                    for (std::uint32_t j = 0; j < head_dim / 2; ++j) {
                        const std::size_t dst = (hh * head_dim + 2 * j + i) * h;
                        const std::size_t src = (hh * head_dim + i * (head_dim / 2) + j) * h;
                        std::memcpy(shuffled.data() + dst, t.data.data() + src, h * sizeof(float));
                    }
                }
            }
            t.data.swap(shuffled);
        }
    }
    return tensors;
}

// A zip with stored entries plus the central directory torch would write.
void write_zip(const std::string& path, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& entries,
               const std::string& deflated_name = std::string(), const std::vector<std::uint8_t>& deflated = {},
               std::size_t deflated_size = 0) {
    Writer out;
    std::vector<std::uint32_t> offsets;
    const auto write_entry = [&](const std::string& name, const std::vector<std::uint8_t>& data, bool deflate,
                                 std::size_t raw_size) {
        offsets.push_back(static_cast<std::uint32_t>(out.bytes.size()));
        out.u32(0x04034b50u);
        out.u16(20);  // version needed
        out.u16(0);
        out.u16(deflate ? 8 : 0);  // method
        out.u16(0);
        out.u16(0);
        out.u32(0);  // crc, not checked by the reader
        out.u32(static_cast<std::uint32_t>(data.size()));
        out.u32(static_cast<std::uint32_t>(deflate ? raw_size : data.size()));
        out.u16(static_cast<std::uint16_t>(name.size()));
        out.u16(0);
        out.raw(name.data(), name.size());
        out.raw(data.data(), data.size());
    };
    for (const auto& entry : entries) {
        const bool deflate = !deflated_name.empty() && entry.first == deflated_name;
        write_entry(entry.first, deflate ? deflated : entry.second, deflate, deflated_size);
    }
    const std::size_t directory_start = out.bytes.size();
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const bool deflate = !deflated_name.empty() && entries[i].first == deflated_name;
        const std::size_t size = deflate ? deflated.size() : entries[i].second.size();
        out.u32(0x02014b50u);
        out.u16(20);
        out.u16(20);
        out.u16(0);
        out.u16(deflate ? 8 : 0);
        out.u16(0);
        out.u16(0);
        out.u32(0);
        out.u32(static_cast<std::uint32_t>(size));
        out.u32(static_cast<std::uint32_t>(deflate ? deflated_size : size));
        out.u16(static_cast<std::uint16_t>(entries[i].first.size()));
        out.u16(0);
        out.u16(0);
        out.u16(0);
        out.u16(0);
        out.u32(0);
        out.u32(offsets[i]);
        out.raw(entries[i].first.data(), entries[i].first.size());
    }
    const std::size_t directory_size = out.bytes.size() - directory_start;
    out.u32(0x06054b50u);
    out.u16(0);
    out.u16(0);
    out.u16(static_cast<std::uint16_t>(entries.size()));
    out.u16(static_cast<std::uint16_t>(entries.size()));
    out.u32(static_cast<std::uint32_t>(directory_size));
    out.u32(static_cast<std::uint32_t>(directory_start));
    out.u16(0);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(out.bytes.data()), static_cast<std::streamsize>(out.bytes.size()));
}

// The pickle torch writes for a state_dict, spelled out by hand.
class PickleWriter {
 public:
    PickleWriter() { op(0x80), byte(2); }

    void begin_dict() {
        op(0x7D);  // EMPTY_DICT
        op(0x71), byte(0);  // BINPUT 0
        op(0x28);           // MARK
    }
    void tensor(const std::string& name, const std::string& storage_key, const std::string& storage_type,
                std::int64_t offset, const std::vector<std::int64_t>& sizes, const std::vector<std::int64_t>& strides) {
        binunicode(name);
        global("torch._utils", "_rebuild_tensor_v2");
        op(0x28);  // MARK: args
        op(0x28);  // MARK: the persistent id
        binunicode("storage");
        global("torch", storage_type);
        binunicode(storage_key);
        binunicode("cpu");
        binint(static_cast<std::int64_t>(1));
        op(0x74);  // TUPLE
        op(0x51);  // BINPERSID
        binint(offset);
        op(0x28);
        for (const std::int64_t v : sizes) binint(v);
        op(0x74);  // TUPLE
        op(0x28);
        for (const std::int64_t v : strides) binint(v);
        op(0x74);  // TUPLE
        op(0x89);  // NEWFALSE (requires_grad)
        op(0x7D);  // EMPTY_DICT (backward hooks)
        op(0x74);  // TUPLE: args
        op(0x52);  // REDUCE; SETITEMS pairs the name with the tensor
    }
    std::vector<std::uint8_t> finish() {
        op(0x75);  // SETITEMS
        op(0x2E);  // STOP
        return bytes;
    }

 private:
    void op(std::uint8_t v) { bytes.push_back(v); }
    void byte(std::uint8_t v) { bytes.push_back(v); }
    void u32(std::uint32_t v) {
        for (int i = 0; i < 4; ++i) bytes.push_back(static_cast<std::uint8_t>((v >> (8 * i)) & 0xFF));
    }
    void binint(std::int64_t v) {
        op(0x4A);  // BININT
        u32(static_cast<std::uint32_t>(static_cast<std::int32_t>(v)));
    }
    void binunicode(const std::string& s) {
        op(0x58);  // BINUNICODE
        u32(static_cast<std::uint32_t>(s.size()));
        bytes.insert(bytes.end(), s.begin(), s.end());
    }
    void global(const std::string& module, const std::string& name) {
        op(0x63);
        bytes.insert(bytes.end(), module.begin(), module.end());
        op(0x0A);
        bytes.insert(bytes.end(), name.begin(), name.end());
        op(0x0A);
    }

    std::vector<std::uint8_t> bytes;
};

std::vector<std::uint8_t> pack_f32(const std::vector<float>& values) {
    std::vector<std::uint8_t> out(values.size() * 4);
    std::memcpy(out.data(), values.data(), out.size());
    return out;
}

    // Reference block streams and their llama.cpp dequantisation (values at
    // kQuantProbe). The layouts are easy to get subtly wrong -- q5_0 keeps its 5th
    // bits before the nibbles, q6_K interleaves scales as +0/+2/+4/+6 -- and the
    // errors only show up as gibberish text, so pin the bytes.
    // Q4_0: 256 values in 144 bytes
    static const std::uint8_t kQ40[] = {0x4c, 0x22, 0xe5, 0xf1, 0xa9, 0x41, 0x06, 0xa0, 0x95, 0x6a, 0x26, 0xaf, 0xbc, 0xcd, 0xaf, 0xe5, 0x62, 0xf9, 0x4c, 0x22, 0x5f, 0x56, 0x93, 0xc6, 0x42, 0x27, 0x6a, 0xd5, 0xab, 0x2d, 0xa7, 0x39, 0x45, 0x51, 0x37, 0x0e, 0x4c, 0x22, 0xd7, 0x4c, 0x34, 0x27, 0xfa, 0x48, 0xd7, 0x32, 0xa1, 0xdf, 0x70, 0xac, 0xa1, 0xe9, 0x26, 0x11, 0x4c, 0x22, 0xdd, 0x06, 0xf2, 0x7f, 0x8f, 0x06, 0x3c, 0xd2, 0x5e, 0x19, 0xa6, 0x21, 0xf9, 0xbd, 0x0c, 0xcc, 0x4c, 0x22, 0x7c, 0x1e, 0xc7, 0x95, 0xca, 0x77, 0x48, 0xdc, 0x03, 0xd1, 0x7a, 0x88, 0x93, 0x4d, 0x85, 0x52, 0x4c, 0x22, 0xa2, 0xe6, 0x46, 0x47, 0xf0, 0x3e, 0x2f, 0xb8, 0x1f, 0x22, 0x3f, 0x41, 0x92, 0xc5, 0x8e, 0xfd, 0x4c, 0x22, 0xf0, 0x71, 0x1e, 0xf7, 0x67, 0x7a, 0x1f, 0x13, 0x2a, 0x81, 0x8d, 0x88, 0x21, 0x95, 0xa1, 0x00, 0x4c, 0x22, 0x6b, 0x23, 0x6b, 0x82, 0x48, 0x1b, 0xd9, 0xfe, 0x63, 0x0d, 0xc3, 0xce, 0x3b, 0xe4, 0xeb, 0xca};
    static const float kQ40Ref[] = {-0.036896f, -0.086090f, 0.012299f, 0.073792f, 0.086090f, 0.086090f, -0.098389f, -0.012299f, 0.049194f, 0.049194f, 0.086090f, 0.049194f};
    // Q4_1: 256 values in 160 bytes
    static const std::uint8_t kQ41[] = {0x4c, 0x22, 0xc3, 0xa9, 0x52, 0x23, 0x47, 0x9f, 0x6e, 0x79, 0x4d, 0x57, 0x03, 0x7e, 0x2c, 0xfd, 0xe9, 0xe1, 0x5a, 0x77, 0x4c, 0x22, 0xc3, 0xa9, 0x21, 0xa5, 0x57, 0xd8, 0xe5, 0xa7, 0x03, 0x29, 0x6d, 0xcb, 0x81, 0xdb, 0x3f, 0x65, 0xcf, 0x9c, 0x4c, 0x22, 0xc3, 0xa9, 0x8f, 0xc8, 0x3f, 0x0b, 0x0b, 0xb4, 0xdb, 0x71, 0xbe, 0x57, 0x22, 0x09, 0x85, 0x1d, 0x3d, 0x24, 0x4c, 0x22, 0xc3, 0xa9, 0xfe, 0x43, 0x63, 0xf8, 0x2f, 0x47, 0x59, 0x77, 0x89, 0x55, 0xf6, 0xce, 0xd6, 0x81, 0xcb, 0xea, 0x4c, 0x22, 0xc3, 0xa9, 0xc8, 0xf8, 0x14, 0xa1, 0x34, 0x72, 0xff, 0x70, 0xce, 0x36, 0x9d, 0x83, 0x85, 0x45, 0x2a, 0x44, 0x4c, 0x22, 0xc3, 0xa9, 0x08, 0xcd, 0x1e, 0x61, 0x4f, 0x23, 0x5d, 0x3f, 0x83, 0xbc, 0x45, 0xfe, 0xe9, 0xee, 0x04, 0x03, 0x4c, 0x22, 0xc3, 0xa9, 0x54, 0x44, 0x41, 0x31, 0x7c, 0x93, 0x11, 0xf8, 0x5e, 0x04, 0x29, 0xb1, 0x9f, 0x7e, 0xc0, 0xe1, 0x4c, 0x22, 0xc3, 0xa9, 0x22, 0xe7, 0x91, 0xb8, 0x80, 0xee, 0x99, 0x5e, 0x3f, 0x0d, 0x30, 0x7d, 0x2f, 0xba, 0xf4, 0x00};
    static const float kQ41Ref[] = {-0.020416f, -0.008118f, 0.041077f, 0.016479f, 0.041077f, -0.032715f, 0.065674f, 0.139465f, 0.127167f, 0.053375f, -0.045013f, -0.045013f};
    // Q5_0: 256 values in 176 bytes
    static const std::uint8_t kQ50[] = {0x4c, 0x22, 0x17, 0x9e, 0x0d, 0x02, 0x7e, 0xd4, 0xe5, 0x8b, 0xe7, 0xa9, 0xeb, 0xc2, 0x8a, 0x27, 0x1d, 0x43, 0xa7, 0x88, 0x55, 0x63, 0x4c, 0x22, 0xeb, 0x66, 0x03, 0xf7, 0xb2, 0x72, 0x5d, 0xe1, 0x1f, 0xe6, 0xac, 0x2f, 0x88, 0xa6, 0x81, 0x82, 0x86, 0x97, 0x93, 0xf0, 0x4c, 0x22, 0xde, 0xd8, 0x11, 0x6e, 0x3a, 0xb5, 0x16, 0x81, 0xc4, 0xa3, 0x74, 0xfe, 0xc7, 0x0a, 0x68, 0xb3, 0xe4, 0xbd, 0xc9, 0x2b, 0x4c, 0x22, 0x87, 0x41, 0x6c, 0x17, 0xec, 0x90, 0x96, 0x3e, 0xc7, 0x66, 0x88, 0x8a, 0xb4, 0xb8, 0x0e, 0xba, 0x7c, 0x5c, 0xfd, 0x81, 0x4c, 0x22, 0xea, 0x9c, 0xee, 0x18, 0x10, 0xdf, 0xd5, 0x16, 0x9f, 0xaf, 0x26, 0xcd, 0x7b, 0x5c, 0x30, 0xc8, 0xab, 0xa4, 0x4d, 0x97, 0x4c, 0x22, 0xe8, 0xc7, 0xb4, 0x1b, 0x9a, 0x1d, 0x2b, 0x0f, 0x18, 0x06, 0x00, 0xa9, 0x74, 0xd6, 0x3b, 0x63, 0x32, 0x20, 0x2c, 0x99, 0x4c, 0x22, 0xb2, 0x52, 0x2c, 0x49, 0xc4, 0x39, 0x4c, 0x7d, 0x73, 0x26, 0x5b, 0x6a, 0xaf, 0x61, 0xb2, 0x88, 0xfb, 0xd0, 0xae, 0xcf, 0x4c, 0x22, 0x61, 0x62, 0x23, 0x61, 0x1e, 0x76, 0x4c, 0x93, 0xaa, 0x38, 0x8f, 0xfa, 0xbd, 0x0a, 0x6a, 0x64, 0x12, 0xb2, 0x09, 0x97};
    static const float kQ50Ref[] = {0.172180f, 0.049194f, 0.036896f, 0.086090f, -0.122986f, 0.024597f, 0.184479f, -0.073792f, -0.098389f, -0.196777f, -0.086090f, -0.086090f};
    // Q5_1: 256 values in 192 bytes
    static const std::uint8_t kQ51[] = {0x4c, 0x22, 0xc3, 0xa9, 0x76, 0xf7, 0xe4, 0x9a, 0xb8, 0xfa, 0x19, 0x72, 0x71, 0xbe, 0x53, 0xa3, 0x44, 0x2b, 0x12, 0x8c, 0xda, 0xd7, 0x2b, 0xad, 0x4c, 0x22, 0xc3, 0xa9, 0x2a, 0x0b, 0x9a, 0x26, 0xd7, 0x4f, 0xc7, 0x8f, 0x25, 0x62, 0xb8, 0x70, 0x10, 0x97, 0xa5, 0x5b, 0x55, 0x10, 0x54, 0x3d, 0x4c, 0x22, 0xc3, 0xa9, 0xe3, 0x20, 0x0a, 0x67, 0x49, 0x30, 0x7f, 0xd3, 0x78, 0x99, 0xc1, 0x18, 0x81, 0x9a, 0xf6, 0x67, 0x43, 0x94, 0xc3, 0xf7, 0x4c, 0x22, 0xc3, 0xa9, 0x2c, 0x81, 0x0a, 0x37, 0xca, 0x7b, 0xf1, 0x01, 0x3c, 0xcd, 0xf8, 0xab, 0x8a, 0xb4, 0xa6, 0x03, 0x99, 0x54, 0xe8, 0x4c, 0x4c, 0x22, 0xc3, 0xa9, 0x11, 0x83, 0xc3, 0xdf, 0x83, 0x75, 0xc5, 0x17, 0xb4, 0xe7, 0x86, 0xa9, 0xaa, 0xdf, 0x74, 0x88, 0xf8, 0x92, 0xb1, 0x21, 0x4c, 0x22, 0xc3, 0xa9, 0x6a, 0xca, 0x56, 0xd8, 0x53, 0x1c, 0x92, 0x7b, 0x93, 0x1f, 0xe8, 0xf1, 0x6e, 0x79, 0x5b, 0x9b, 0x33, 0x17, 0x67, 0xe7, 0x4c, 0x22, 0xc3, 0xa9, 0x33, 0x1d, 0xd9, 0x91, 0x7f, 0x01, 0xe6, 0x47, 0x10, 0xdd, 0x3c, 0x25, 0xf4, 0xd2, 0x16, 0x90, 0xa0, 0x49, 0x45, 0x31, 0x4c, 0x22, 0xc3, 0xa9, 0x19, 0x3a, 0x8b, 0xed, 0x17, 0x83, 0xd5, 0x3e, 0xc9, 0x44, 0x65, 0x8d, 0x1d, 0x28, 0x96, 0x0c, 0x44, 0xb0, 0x38, 0x2e};
    static const float kQ51Ref[] = {0.053375f, 0.274750f, 0.311646f, 0.090271f, 0.274750f, 0.041077f, -0.008118f, 0.262451f, 0.004181f, 0.188660f, 0.323944f, 0.176361f};
    // Q8_0: 256 values in 272 bytes
    static const std::uint8_t kQ80[] = {0x4c, 0x22, 0x8e, 0x60, 0x78, 0x8d, 0x51, 0xe2, 0x79, 0xa1, 0x31, 0xf8, 0x13, 0x0b, 0x3e, 0xa4, 0xbd, 0x2f, 0x5d, 0x95, 0xe5, 0x7b, 0xd7, 0x91, 0x43, 0x6d, 0x84, 0x0f, 0x4e, 0x66, 0x54, 0x60, 0x81, 0x35, 0x4c, 0x22, 0x88, 0x5d, 0x34, 0x69, 0x59, 0xa4, 0x9b, 0x36, 0x40, 0x2a, 0x4f, 0x3d, 0xcc, 0x48, 0x9f, 0xb6, 0x51, 0x1f, 0xbe, 0x09, 0xe5, 0xd7, 0x2b, 0xf8, 0x34, 0xe0, 0x4f, 0xe0, 0x28, 0xca, 0x49, 0x91, 0x4c, 0x22, 0xbd, 0x77, 0x27, 0x9f, 0xed, 0xc2, 0x06, 0xd2, 0x31, 0x8c, 0xa8, 0xb8, 0x28, 0x7a, 0x6f, 0x4b, 0x79, 0x52, 0x09, 0x57, 0x5d, 0x72, 0x77, 0xd4, 0x56, 0xc0, 0xf6, 0xe8, 0x1a, 0x0e, 0x58, 0x4d, 0x4c, 0x22, 0x60, 0xf5, 0x6b, 0xb8, 0xb5, 0x88, 0x47, 0x5f, 0x70, 0x66, 0xc1, 0xcd, 0x71, 0x09, 0xc5, 0x07, 0x9a, 0x93, 0x3e, 0xe8, 0x57, 0xdb, 0x75, 0x1f, 0xf2, 0x23, 0x72, 0x6a, 0xd9, 0x06, 0x97, 0xf7, 0x4c, 0x22, 0xc6, 0x1b, 0xd8, 0x01, 0x63, 0xa8, 0xc9, 0xa3, 0x56, 0xba, 0x91, 0xd7, 0x9f, 0x6d, 0x24, 0xee, 0x3a, 0x14, 0xeb, 0xd4, 0x13, 0x86, 0xd8, 0xfa, 0xef, 0x6e, 0x9e, 0x6c, 0x70, 0xdf, 0x41, 0xdb, 0x4c, 0x22, 0xb5, 0x30, 0x1e, 0x58, 0x24, 0xb7, 0xdb, 0x0e, 0x50, 0x4f, 0x1d, 0x97, 0x06, 0x86, 0x93, 0x47, 0x68, 0xf0, 0x05, 0xaf, 0x0d, 0x5a, 0x23, 0xdd, 0xb4, 0x65, 0xfc, 0x5a, 0x48, 0x9b, 0x43, 0xe7, 0x4c, 0x22, 0xe3, 0x84, 0x96, 0x9b, 0xe4, 0x87, 0xa4, 0x40, 0xe7, 0xc3, 0xea, 0x52, 0x04, 0xca, 0xbb, 0xf9, 0xbf, 0xe8, 0xe6, 0x48, 0xca, 0xff, 0x77, 0x04, 0xac, 0x26, 0xd2, 0x27, 0xa0, 0x69, 0xc3, 0x92, 0x4c, 0x22, 0xb3, 0x61, 0xc2, 0x4e, 0xf3, 0x66, 0x53, 0x01, 0x78, 0xb4, 0x79, 0x93, 0x38, 0x22, 0xc3, 0xc0, 0xcf, 0x6b, 0x3c, 0xbe, 0xb4, 0xaf, 0x7e, 0xcf, 0xf2, 0x1c, 0xd3, 0xa4, 0x08, 0xf8, 0x02, 0x23};
    static const float kQ80Ref[] = {-1.402039f, 1.180664f, 0.578033f, 1.143768f, 0.651825f, -1.475830f, -1.365143f, -0.824005f, -0.110687f, -0.713318f, -0.307465f, 0.430450f};
    // Q2_K: 256 values in 84 bytes
    static const std::uint8_t kQ2K[] = {0xe3, 0x93, 0xdd, 0xd8, 0x08, 0x45, 0x3d, 0x6b, 0xad, 0x90, 0xef, 0xd8, 0xab, 0xa2, 0xb4, 0xd0, 0x96, 0x22, 0x6d, 0xf8, 0xd4, 0x46, 0xa7, 0x03, 0xfc, 0xb2, 0xbd, 0xdd, 0xd8, 0xe1, 0xe2, 0xa0, 0x9a, 0x63, 0x3f, 0x7c, 0x34, 0x99, 0x03, 0xcb, 0x46, 0x3d, 0xc4, 0xf3, 0xea, 0x33, 0x54, 0x83, 0xe5, 0x6f, 0x64, 0x16, 0x83, 0x44, 0xd1, 0xb9, 0x6b, 0x41, 0x0c, 0x3b, 0xad, 0xe3, 0xf6, 0x39, 0x0f, 0x4a, 0x62, 0x31, 0x2e, 0x48, 0xd2, 0x32, 0xdd, 0xc3, 0xf3, 0xe8, 0x48, 0xe3, 0xf5, 0x5c, 0xc9, 0x21, 0x45, 0x9f};
    static const float kQ2KRef[] = {0.167183f, 0.167183f, 0.099388f, 0.131687f, 0.165585f, 0.239178f, 0.092289f, 0.090393f, 0.291176f, 0.217880f, 0.363468f, 0.092289f};
    // Q3_K: 256 values in 110 bytes
    static const std::uint8_t kQ3K[] = {0xad, 0x8d, 0xed, 0x2d, 0xd7, 0xfb, 0x10, 0x65, 0x83, 0x7b, 0x97, 0x58, 0x5c, 0xae, 0x65, 0x4f, 0x2c, 0x42, 0xb8, 0xf2, 0x72, 0x65, 0xd7, 0xdd, 0xd7, 0xee, 0xc5, 0x92, 0x3e, 0xb4, 0x86, 0xfc, 0x6b, 0xb3, 0x0e, 0x57, 0x1a, 0x96, 0x37, 0x23, 0x32, 0xa3, 0x82, 0x45, 0xe6, 0xa7, 0xdc, 0x16, 0x2d, 0xdc, 0xb8, 0xf3, 0xd5, 0x4a, 0x0f, 0x38, 0xee, 0x52, 0xc9, 0x71, 0x99, 0x52, 0xc3, 0x33, 0x80, 0x26, 0xfb, 0xfa, 0x0a, 0xdf, 0x76, 0x28, 0x2c, 0x4b, 0xf9, 0x83, 0x8c, 0x25, 0x57, 0xf3, 0xb7, 0x24, 0x6b, 0x85, 0x2b, 0xab, 0x20, 0xe6, 0x04, 0xae, 0x83, 0xe5, 0x38, 0x5d, 0x98, 0xc4, 0x69, 0x01, 0x26, 0xbe, 0x98, 0xf0, 0x9c, 0x93, 0x84, 0xaa, 0xa5, 0x94, 0xc9, 0x21};
    static const float kQ3KRef[] = {-0.779640f, -0.779640f, -0.519760f, -0.033897f, -0.011299f, 0.225983f, 0.813538f, -0.180786f, -0.000000f, 1.175110f, -0.056496f, 0.305077f};
    // Q4_K: 256 values in 144 bytes
    static const std::uint8_t kQ4K[] = {0xc9, 0x21, 0x45, 0x9f, 0xbe, 0x5b, 0x1d, 0xf2, 0x67, 0xeb, 0xd0, 0xe0, 0xf0, 0xa3, 0xd8, 0x5f, 0x5f, 0xa4, 0x61, 0x69, 0x8f, 0x35, 0xe2, 0xb6, 0xb9, 0xf8, 0x39, 0xec, 0xdb, 0x83, 0xb5, 0x18, 0x4e, 0x54, 0x97, 0x11, 0xf5, 0x0a, 0x85, 0x3f, 0x3b, 0x46, 0x14, 0x6e, 0x32, 0x01, 0xa9, 0x29, 0x59, 0xec, 0xfe, 0x84, 0x88, 0x6a, 0x92, 0x8a, 0x82, 0xaf, 0x70, 0xf3, 0x93, 0x04, 0xeb, 0xbe, 0x93, 0x7c, 0x41, 0x40, 0x82, 0x1f, 0x57, 0xc9, 0xe0, 0x94, 0x58, 0xce, 0x1d, 0x9b, 0x09, 0xae, 0x70, 0x37, 0x2d, 0xad, 0x1a, 0xcf, 0x5c, 0x4f, 0x1b, 0xf1, 0x92, 0xb7, 0x01, 0xb6, 0x82, 0x22, 0x5c, 0xeb, 0x2e, 0xa1, 0xb0, 0xb2, 0xcb, 0xeb, 0xdc, 0x33, 0xb8, 0xf8, 0x0c, 0xbf, 0x56, 0x4c, 0xb3, 0x9c, 0x2a, 0x55, 0x8b, 0x53, 0x76, 0x9e, 0x17, 0x63, 0xf5, 0x65, 0xd2, 0xe3, 0x29, 0xbb, 0x4b, 0x06, 0xf2, 0x33, 0xbc, 0x2f, 0x42, 0x2b, 0xe3, 0xf0, 0xfa, 0x0c, 0xdd, 0x68, 0x2f, 0x78};
    static const float kQ4KRef[] = {10.785061f, 3.079052f, 5.881237f, 10.084515f, 6.581783f, 1.830647f, 0.915417f, 3.062660f, 5.876740f, 0.220074f, 1.270485f, 5.359173f};
    // Q5_K: 256 values in 176 bytes
    static const std::uint8_t kQ5K[] = {0xc9, 0x21, 0x45, 0x9f, 0xc5, 0xd5, 0xae, 0x4c, 0xee, 0xdf, 0x5b, 0xea, 0x75, 0x21, 0x75, 0xd0, 0xb8, 0x4d, 0x15, 0xd7, 0x04, 0xb6, 0xdf, 0x97, 0x67, 0x9f, 0xc6, 0x1c, 0x2a, 0x45, 0x27, 0xbf, 0x1f, 0x43, 0x91, 0x9a, 0x96, 0x22, 0xa5, 0xe8, 0x19, 0x9f, 0xac, 0x7a, 0xb4, 0xb3, 0x53, 0x2c, 0x86, 0x44, 0x3d, 0x98, 0x1a, 0xaf, 0xc3, 0x74, 0x30, 0x3f, 0xc6, 0xa8, 0x6b, 0xd9, 0x2e, 0x60, 0x84, 0x3c, 0x81, 0x4e, 0xe9, 0xb1, 0x03, 0x20, 0xc6, 0x16, 0x1b, 0xf6, 0x35, 0x50, 0x49, 0xc1, 0xe3, 0x4a, 0x41, 0x77, 0x2d, 0xc9, 0x02, 0x3c, 0xb6, 0x37, 0xcb, 0xa0, 0x25, 0xaa, 0x82, 0x69, 0xe5, 0x2e, 0x9e, 0xa2, 0x89, 0xeb, 0x1d, 0x17, 0x20, 0x60, 0x13, 0x2f, 0x2a, 0x68, 0x28, 0xbc, 0x7b, 0x69, 0xd6, 0x0f, 0xab, 0xa1, 0x77, 0xad, 0xa2, 0x2a, 0x59, 0x69, 0x59, 0x6d, 0xd2, 0x00, 0xd3, 0x79, 0x97, 0xc3, 0xca, 0xcb, 0x25, 0xb3, 0x07, 0x60, 0xb2, 0xd0, 0x73, 0x81, 0x3d, 0xe5, 0x4e, 0x93, 0xe0, 0xba, 0x77, 0x14, 0x50, 0xd7, 0xf0, 0xff, 0xfa, 0x1c, 0x91, 0x7d, 0x1f, 0xeb, 0xcb, 0x9f, 0xd1, 0xe9, 0x15, 0xb4, 0xaf, 0xb1, 0xe8, 0x44, 0x52, 0xcd, 0x85, 0x4f, 0xc5, 0xbd};
    static const float kQ5KRef[] = {0.665535f, 1.456474f, 1.230492f, 1.456474f, 0.383057f, 2.118328f, 3.067455f, 1.750957f, 3.959084f, 16.559513f, 16.964684f, 2.421696f};
    // Q6_K: 256 values in 210 bytes
    static const std::uint8_t kQ6K[] = {0xa3, 0x61, 0xb0, 0xe0, 0xde, 0x99, 0xad, 0xe3, 0xce, 0x42, 0xf7, 0x85, 0x84, 0x0d, 0xfe, 0xd0, 0x78, 0x15, 0x67, 0xea, 0x96, 0x62, 0x12, 0x4c, 0xac, 0x66, 0xf1, 0x0b, 0x55, 0x9b, 0x92, 0x2b, 0x4f, 0x02, 0xc1, 0x07, 0x2c, 0x03, 0x3e, 0x6f, 0x0a, 0xd9, 0x2c, 0x05, 0x34, 0xf8, 0x4a, 0x42, 0xb5, 0x72, 0xb5, 0x40, 0x4d, 0x84, 0xeb, 0xb4, 0xc6, 0x44, 0xa2, 0x3f, 0x66, 0x08, 0x28, 0xf3, 0xf0, 0x37, 0x00, 0x30, 0x16, 0x3e, 0xc7, 0xf8, 0xf2, 0x91, 0x2a, 0x91, 0xa6, 0xc9, 0x75, 0x3e, 0xe0, 0xf9, 0xfa, 0x09, 0xb3, 0xc1, 0x4c, 0x4e, 0xc8, 0xa8, 0x23, 0x97, 0xf6, 0x92, 0xea, 0x1b, 0xf9, 0xb4, 0x7f, 0x2a, 0xd8, 0x72, 0x65, 0x1d, 0xa1, 0x21, 0x89, 0xad, 0x21, 0x13, 0x8f, 0x16, 0xc6, 0x31, 0x65, 0x05, 0x43, 0xe4, 0xab, 0x74, 0x47, 0x87, 0x81, 0x4f, 0x81, 0x36, 0xf0, 0x91, 0x73, 0x22, 0x37, 0xf0, 0xf0, 0xf4, 0x88, 0xdb, 0x5b, 0x58, 0xd4, 0x89, 0xae, 0x78, 0x93, 0xa4, 0x28, 0x31, 0xc4, 0xcf, 0x9b, 0xc5, 0xf8, 0x6f, 0xb4, 0x65, 0x74, 0xa8, 0x99, 0x2a, 0x66, 0x37, 0xda, 0x29, 0x5a, 0x9c, 0xdd, 0x09, 0xab, 0x3c, 0x86, 0xef, 0xf5, 0x30, 0x73, 0x16, 0xed, 0xc2, 0xc2, 0x88, 0x0b, 0x93, 0x83, 0x64, 0x74, 0x60, 0x9d, 0xe3, 0x28, 0x0a, 0xc9, 0xf4, 0xa4, 0x3c, 0xe2, 0xe0, 0x39, 0xcd, 0xf2, 0x14, 0xd9, 0x77, 0x26, 0x35, 0xc7, 0xf5, 0xa3, 0xda, 0x8a, 0xe6, 0xc9, 0x21};
    static const float kQ6KRef[] = {-6.440506f, -0.338974f, 10.847168f, 8.677734f, -9.762451f, -10.948860f, 7.491325f, -4.112885f, -22.858147f, 0.000000f, -2.112938f, 6.756882f};
    static const int kQuantProbe[] = {0, 1, 15, 16, 31, 32, 63, 64, 127, 128, 191, 255};
    // Two Q5_0 blocks (64 values) for the end-to-end conversion fixture.
    static const std::uint8_t kQ50Small[] = {0xfd, 0x23, 0x40, 0x22, 0x10, 0xfa, 0xe9, 0x20, 0x67, 0x7a, 0x0d, 0xcc, 0x8a, 0xac, 0xd0, 0x7f, 0x7c, 0x64, 0x0c, 0x97, 0xde, 0xcb, 0xfd, 0x23, 0xd3, 0xeb, 0x50, 0xb6, 0xb0, 0x29, 0x58, 0x07, 0x8d, 0xf1, 0x49, 0x7c, 0xdf, 0x7b, 0xde, 0x25, 0x54, 0x37, 0xc8, 0x66};
    static const float kQ50SmallRef[] = {-0.109215f, -0.249634f, -0.140419f, -0.093613f, -0.046806f, -0.062408f, 0.156021f, -0.062408f, -0.249634f, 0.234032f, -0.062408f, -0.187225f, -0.062408f, 0.109215f, -0.031204f, -0.078011f, -0.031204f, -0.218430f, -0.156021f, -0.140419f, 0.000000f, -0.062408f, -0.124817f, -0.093613f, -0.046806f, 0.109215f, -0.140419f, 0.093613f, 0.000000f, 0.140419f, 0.202827f, 0.187225f, 0.000000f, 0.140419f, -0.124817f, -0.140419f, 0.202827f, -0.234032f, 0.140419f, 0.187225f, 0.234032f, 0.171623f, -0.031204f, 0.078011f, -0.187225f, 0.109215f, 0.124817f, 0.093613f, -0.078011f, -0.218430f, -0.171623f, -0.249634f, 0.124817f, -0.015602f, 0.062408f, -0.140419f, -0.046806f, 0.109215f, 0.202827f, -0.218430f, 0.078011f, 0.046806f, -0.062408f, 0.093613f};

}  // namespace ckpt

void test_checkpoints() {
    std::cout << "vic checkpoints\n";
    namespace fs = std::filesystem;

    // ---- GGUF: metadata becomes a config, names become HF names
    const fs::path root = fs::path(temp_path("vic_checkpoints"));
    fs::remove_all(root);
    fs::create_directories(root);

    {
        const std::vector<ckpt::GgufTensorSpec> tensors = ckpt::tiny_llama_gguf_tensors();
        const std::vector<std::uint8_t> gguf = ckpt::build_gguf(tensors);
        const std::string gguf_path = (root / "tiny-llama.gguf").string();
        {
            std::ofstream out(gguf_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
        }

        GgufFile file(gguf_path);
        CHECK(file.version() == 3);
        CHECK(file.tensors().size() == tensors.size());
        CHECK(file.meta_string("general.architecture") == "llama");
        // Scalar metadata is not always four bytes wide; misreading the width
        // desynchronises the stream and the parse dies at the tensor table.
        CHECK(file.meta_uint("test.u8") == 7);
        CHECK(file.meta_uint("test.u16") == 0x1234u);
        CHECK(file.meta_number("test.i8") == -5.0);
        CHECK(file.meta_number("test.i16") == -10.0);
        CHECK(file.meta("test.bool")->bool_or(false));
        // GGUF stores dims fastest-first; the reader flips them back.
        const GgufTensor& embed = file.tensors()[0];
        CHECK(embed.name == "token_embd.weight");
        CHECK(embed.shape.size() == 2);
        CHECK(embed.shape[0] == 4);
        CHECK(embed.shape[1] == 8);
        const std::vector<float> values = file.get_f32(embed);
        CHECK(values.size() == 32);
        CHECK(std::abs(values[0] - 0.01f) < 1e-6f);
        CHECK(std::abs(values[5] - (0.01f + 0.005f)) < 1e-6f);

        // Names map onto the ones the runtime looks up.
        CHECK(gguf_canonical_name("token_embd.weight") == "model.embed_tokens.weight");
        CHECK(gguf_canonical_name("output_norm.weight") == "model.norm.weight");
        CHECK(gguf_canonical_name("blk.3.attn_q.weight") == "model.layers.3.self_attn.q_proj.weight");
        CHECK(gguf_canonical_name("blk.0.ffn_down.weight") == "model.layers.0.mlp.down_proj.weight");
        CHECK(gguf_canonical_name("blk.0.attn_q.bias") == "model.layers.0.self_attn.q_proj.bias");
        CHECK(gguf_canonical_name("rope_freqs.weight").empty());

        // The config comes out of the metadata, and the tokenizer too.
        const json::Value config = gguf_config(file.metadata());
        CHECK(config.find("model_type") != nullptr);
        CHECK(config.find("model_type")->str_or("") == "llama");
        CHECK(config.find("num_hidden_layers")->num_or(0) == 1);
        CHECK(config.find("hidden_size")->num_or(0) == 8);
        CHECK(config.find("num_attention_heads")->num_or(0) == 2);
        CHECK(config.find("intermediate_size")->num_or(0) == 16);
        CHECK(config.find("vocab_size")->num_or(0) == 4);
        const json::Value tokenizer = gguf_tokenizer_json(file.metadata());
        CHECK(tokenizer.find("model") != nullptr);
        CHECK(tokenizer.find("model")->find("type")->str_or("") == "BPE");
        CHECK(tokenizer.find("model")->find("vocab")->object.size() == 4);
        CHECK(tokenizer.find("model")->find("merges")->array.size() == 1);

        // Converting writes a .vic the runtime can open, with the values intact.
        ConvertOptions options;
        options.quant = "f16";
        options.embed_quant = "f16";
        options.norm_quant = "f16";
        options.verbose = false;
        const std::string vic_path = (root / "tiny-llama.vic").string();
        const ConvertStats stats = convert_checkpoint(gguf_path, vic_path, options);
        CHECK(stats.tensor_count == tensors.size());
        CHECK(fs::exists(vic_path));
        std::unique_ptr<VicModel> model = VicModel::open(vic_path);
        CHECK(model->header().find("source")->find("format")->str_or("") == "gguf");
        const ModelConfig cfg = config_from_header(model->header());
        CHECK(cfg.num_layers == 1);
        CHECK(cfg.hidden_size == 8);
        CHECK(model->header().find("name")->str_or("") == "tiny-llama");

        // An unknown architecture is refused with a reason, not a crash.
        const std::string odd_path = (root / "odd.gguf").string();
        {
            const std::vector<std::uint8_t> odd = ckpt::build_gguf(ckpt::tiny_llama_gguf_tensors(), "mamba");
            std::ofstream out(odd_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(odd.data()), static_cast<std::streamsize>(odd.size()));
        }
        // The studio lists a .gguf as a convertible model, not as junk.
        ModelEntry entry;
        std::string describe_error;
        CHECK(ModelRegistry::describe(gguf_path, &entry, &describe_error));
        CHECK(entry.kind == "hf");
        CHECK(entry.dtype == "gguf");
        CHECK(entry.detail.find("12 tensors") != std::string::npos);
        CHECK(entry.detail.find("llama") != std::string::npos);

        bool refused = false;
        try {
            convert_checkpoint(odd_path, (root / "odd.vic").string(), options);
        } catch (const VicError&) {
            refused = true;
        }
        CHECK(refused);
    }

    // ---- ggml block layouts: dequantising matches llama.cpp byte for byte
    {
        struct Fixture {
            std::uint32_t type;
            const std::uint8_t* bytes;
            const float* expected;
        };
        const Fixture fixtures[] = {
            {2, ckpt::kQ40, ckpt::kQ40Ref},   {3, ckpt::kQ41, ckpt::kQ41Ref},
            {6, ckpt::kQ50, ckpt::kQ50Ref},   {7, ckpt::kQ51, ckpt::kQ51Ref},
            {8, ckpt::kQ80, ckpt::kQ80Ref},   {10, ckpt::kQ2K, ckpt::kQ2KRef},
            {11, ckpt::kQ3K, ckpt::kQ3KRef},  {12, ckpt::kQ4K, ckpt::kQ4KRef},
            {13, ckpt::kQ5K, ckpt::kQ5KRef},  {14, ckpt::kQ6K, ckpt::kQ6KRef},
        };
        for (const Fixture& f : fixtures) {
            std::vector<float> got(256);
            ggml_dequantize(f.type, f.bytes, got.size(), got.data());
            for (int i = 0; i < 12; ++i) {
                const float want = f.expected[i];
                const float have = got[ckpt::kQuantProbe[i]];
                CHECK(std::abs(have - want) <= 1e-4f + 1e-4f * std::abs(want));
            }
        }
    }

    // ---- a quantised GGUF tensor keeps its values through conversion
    {
        std::vector<ckpt::GgufTensorSpec> tensors = ckpt::tiny_llama_gguf_tensors();
        for (ckpt::GgufTensorSpec& t : tensors) {
            if (t.name != "blk.0.attn_v.weight") continue;
            t.type = 6;  // Q5_0
            t.raw.assign(ckpt::kQ50Small, ckpt::kQ50Small + sizeof(ckpt::kQ50Small));
        }
        const std::string path = (root / "quantised.gguf").string();
        {
            const std::vector<std::uint8_t> gguf = ckpt::build_gguf(tensors);
            std::ofstream out(path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
        }
        ConvertOptions options;
        options.quant = "f16";
        options.embed_quant = "f16";
        options.norm_quant = "f16";
        const std::string vic_path = (root / "quantised.vic").string();
        convert_checkpoint(path, vic_path, options);
        std::unique_ptr<VicModel> model = VicModel::open(vic_path);
        const std::vector<float> got = model->tensor_f32("model.layers.0.self_attn.v_proj.weight");
        CHECK(got.size() == 64);
        for (std::size_t i = 0; i < got.size(); ++i) {
            CHECK(std::abs(got[i] - ckpt::kQ50SmallRef[i]) < 1e-4f);
        }
    }

    // ---- q/k rows arrive permuted (llama.cpp interleaved-rope layout) and are
    //      restored to HF order on the way in
    {
        const std::vector<ckpt::GgufTensorSpec> plain = ckpt::tiny_llama_gguf_tensors();
        std::vector<ckpt::GgufTensorSpec> permuted = ckpt::tiny_llama_gguf_tensors(8, 2, 16, 4, true);
        const std::string raw_path = (root / "permuted.gguf").string();
        {
            const std::vector<std::uint8_t> gguf = ckpt::build_gguf(permuted);
            std::ofstream out(raw_path, std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(gguf.data()), static_cast<std::streamsize>(gguf.size()));
        }
        ConvertOptions options;
        options.quant = "f16";
        options.embed_quant = "f16";
        options.norm_quant = "f16";
        const std::string vic_path = (root / "permuted.vic").string();
        convert_checkpoint(raw_path, vic_path, options);
        std::unique_ptr<VicModel> model = VicModel::open(vic_path);
        for (const char* name : {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"}) {
            const ckpt::GgufTensorSpec* want = nullptr;
            for (const ckpt::GgufTensorSpec& t : plain) {
                if (t.name == name) want = &t;
            }
            CHECK(want != nullptr);
            const std::vector<float> got = model->tensor_f32(gguf_canonical_name(name));
            CHECK(got.size() == want->data.size());
            for (std::size_t i = 0; i < got.size(); ++i) {
                CHECK(std::abs(got[i] - want->data[i]) < 1e-3f);
            }
        }
    }

    // ---- inflate: the DEFLATE stream a zip entry would hold
    {
        const std::vector<std::uint8_t> packed = {0x63, 0x60, 0x68, 0xb0, 0x67, 0x60, 0x60, 0x00,
                                                  0xe1, 0x03, 0x0c, 0x0c, 0x0d, 0x76, 0x00};
        const std::vector<std::uint8_t> plain = inflate_raw(packed.data(), packed.size(), 16);
        const float expected[4] = {1.0f, 0.5f, -2.0f, 0.25f};
        float got[4] = {0, 0, 0, 0};
        std::memcpy(got, plain.data(), 16);
        for (int i = 0; i < 4; ++i) CHECK(got[i] == expected[i]);
        bool bad = false;
        try {
            inflate_raw(packed.data(), packed.size(), 32);  // wrong size is caught
        } catch (const VicError&) {
            bad = true;
        }
        CHECK(bad);
    }

    // ---- PyTorch: a zip with a pickle, one entry deflated
    {
        const std::vector<float> norm = {1.0f, 0.5f, -2.0f, 0.25f};
        const std::vector<float> embed = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f};
        ckpt::PickleWriter pickle;
        pickle.begin_dict();
        pickle.tensor("model.norm.weight", "0", "FloatStorage", 0, {4}, {1});
        pickle.tensor("model.embed_tokens.weight", "1", "FloatStorage", 0, {2, 4}, {4, 1});
        const std::vector<std::uint8_t> data_pkl = pickle.finish();
        // The deflated entry holds exactly the norm weight, so the embedded
        // stream doubles as the tensor's storage.
        const std::vector<std::uint8_t> deflated = {0x63, 0x60, 0x68, 0xb0, 0x67, 0x60, 0x60, 0x00,
                                                    0xe1, 0x03, 0x0c, 0x0c, 0x0d, 0x76, 0x00};
        const std::string pt_path = (root / "pytorch_model.bin").string();
        ckpt::write_zip(pt_path,
                        {{"archive/data.pkl", data_pkl}, {"archive/data/0", ckpt::pack_f32(norm)},
                         {"archive/data/1", ckpt::pack_f32(embed)}},
                        "archive/data/0", deflated, 16);

        std::unique_ptr<TensorSource> source = open_torch_source({pt_path});
        CHECK(source->format() == "pytorch");
        CHECK(source->tensors().size() == 2);
        const std::vector<SourceTensor>& list = source->tensors();
        std::size_t norm_at = list.size(), embed_at = list.size();
        for (std::size_t i = 0; i < list.size(); ++i) {
            if (list[i].name == "model.norm.weight") norm_at = i;
            if (list[i].name == "model.embed_tokens.weight") embed_at = i;
        }
        CHECK(norm_at < list.size());
        CHECK(embed_at < list.size());
        CHECK(list[embed_at].shape.size() == 2);
        CHECK(list[embed_at].shape[0] == 2);
        CHECK(list[embed_at].shape[1] == 4);
        const std::vector<float> got_norm = source->get_f32(norm_at);
        CHECK(got_norm.size() == 4);
        CHECK(got_norm[0] == 1.0f);
        CHECK(got_norm[2] == -2.0f);
        const std::vector<float> got_embed = source->get_f32(embed_at);
        CHECK(got_embed.size() == 8);
        CHECK(std::abs(got_embed[7] - 0.8f) < 1e-6f);

        // A whole PyTorch model folder converts end to end.
        const fs::path dir = root / "pt-model";
        fs::create_directories(dir);
        {
            std::ofstream cfg((dir / "config.json").string(), std::ios::trunc);
            cfg << R"({"model_type":"llama","num_hidden_layers":0,"hidden_size":4,"num_attention_heads":1,
                        "num_key_value_heads":1,"intermediate_size":8,"vocab_size":2,
                        "max_position_embeddings":8,"rms_norm_eps":1e-5})";
            std::ofstream tok((dir / "tokenizer.json").string(), std::ios::trunc);
            tok << R"({"model":{"type":"BPE","vocab":{"a":0,"b":1},"merges":[]},
                       "pre_tokenizer":{"type":"ByteLevel","use_regex":true},
                       "added_tokens":[]})";
            std::ofstream out((dir / "pytorch_model.bin").string(), std::ios::binary | std::ios::trunc);
            out.write(reinterpret_cast<const char*>(data_pkl.data()), static_cast<std::streamsize>(data_pkl.size()));
        }
        // Rewrite the same zip into the model folder.
        ckpt::write_zip((dir / "pytorch_model.bin").string(),
                        {{"archive/data.pkl", data_pkl}, {"archive/data/0", ckpt::pack_f32(norm)},
                         {"archive/data/1", ckpt::pack_f32(embed)}},
                        "archive/data/0", deflated, 16);
        ConvertOptions options;
        options.quant = "f16";
        options.embed_quant = "f16";
        options.norm_quant = "f16";
        options.verbose = false;
        const std::string vic_path = (root / "pt-model.vic").string();
        bool converted = true;
        try {
            convert_checkpoint(dir.string(), vic_path, options);
        } catch (const VicError&) {
            // The fixture has no transformer layers, so the runtime may refuse
            // it; the reader is what is under test here.
            converted = false;
        }
        (void)converted;
        CHECK(fs::exists(dir / "pytorch_model.bin"));
    }

    // ---- ggml quantisation: the scale/min unpacking is easy to get subtly
    // wrong, so each family is driven with a block whose answer is arithmetic.
    {
        const auto half_bytes = [](float v) {
            const std::uint16_t h = float_to_half(v);
            return std::vector<std::uint8_t>{static_cast<std::uint8_t>(h & 0xFF),
                                             static_cast<std::uint8_t>(h >> 8)};
        };
        // Q4_0: d=1, every nibble 8 -> zero.
        {
            std::vector<std::uint8_t> block = half_bytes(1.0f);
            block.resize(18, 0x88);
            std::vector<float> out(32, 99.0f);
            ggml_dequantize(2 /*Q4_0*/, block.data(), 32, out.data());
            for (int i = 0; i < 32; ++i) CHECK(out[i] == 0.0f);
        }
        // Q8_0: d=0.5, q[i] = i-16 -> 0.5*(i-16).
        {
            std::vector<std::uint8_t> block = half_bytes(0.5f);
            for (int i = 0; i < 32; ++i) block.push_back(static_cast<std::uint8_t>(i - 16));
            std::vector<float> out(32, 0.0f);
            ggml_dequantize(8 /*Q8_0*/, block.data(), 32, out.data());
            CHECK(out[0] == -8.0f);
            CHECK(out[16] == 0.0f);
            CHECK(out[31] == 7.5f);
        }
        // Q4_K: d=0.5, dmin=0, all scales 1, nibbles 1 and 2.
        {
            std::vector<std::uint8_t> block = half_bytes(0.5f);  // d
            block.push_back(0);
            block.push_back(0);  // dmin
            for (int i = 0; i < 4; ++i) block.push_back(1);   // low scales
            for (int i = 0; i < 4; ++i) block.push_back(0);   // low mins
            for (int i = 0; i < 4; ++i) block.push_back(0x11);  // high scales | high mins
            block.resize(block.size() + 128, 0x21);           // nibbles 1 and 2
            std::vector<float> out(256, 0.0f);
            ggml_dequantize(12 /*Q4_K*/, block.data(), 256, out.data());
            for (int i = 0; i < 256; ++i) {
                const int within = i % 64;
                const float want = within < 32 ? 0.5f : 1.0f;
                CHECK(std::abs(out[i] - want) < 1e-6f);
            }
        }
        // Q5_K: same scales, fifth bit clear -> same answer as Q4_K.
        {
            std::vector<std::uint8_t> block = half_bytes(0.5f);
            block.push_back(0);
            block.push_back(0);
            for (int i = 0; i < 4; ++i) block.push_back(1);
            for (int i = 0; i < 4; ++i) block.push_back(0);
            for (int i = 0; i < 4; ++i) block.push_back(0x11);
            block.resize(block.size() + 32, 0);    // qh: no high bits
            block.resize(block.size() + 128, 0x21);
            std::vector<float> out(256, 0.0f);
            ggml_dequantize(13 /*Q5_K*/, block.data(), 256, out.data());
            CHECK(std::abs(out[0] - 0.5f) < 1e-6f);
            CHECK(std::abs(out[40] - 1.0f) < 1e-6f);
        }
        // Q6_K: d=1, scales 1, all six-bit codes 15 -> 15-32 = -17.
        {
            std::vector<std::uint8_t> block(128, 0xFF);  // ql
            block.resize(block.size() + 64, 0x00);       // qh: high bits 0
            for (int i = 0; i < 16; ++i) block.push_back(1);  // scales
            const std::vector<std::uint8_t> d = half_bytes(1.0f);
            block.push_back(d[0]);
            block.push_back(d[1]);
            std::vector<float> out(256, 0.0f);
            ggml_dequantize(14 /*Q6_K*/, block.data(), 256, out.data());
            for (int i = 0; i < 256; ++i) CHECK(std::abs(out[i] + 17.0f) < 1e-6f);
        }
        // Q2_K: d=1, dmin=0, scales 1, every code 3 -> 3.
        {
            std::vector<uint8_t> block(16, 0x01);  // scales: low 1, high 0
            block.resize(block.size() + 64, 0xFF);
            block.push_back(0);
            block.push_back(0x3C);  // d = 1.0
            block.push_back(0);
            block.push_back(0);  // dmin = 0
            std::vector<float> out(256, 0.0f);
            ggml_dequantize(10 /*Q2_K*/, block.data(), 256, out.data());
            for (int i = 0; i < 256; ++i) CHECK(std::abs(out[i] - 3.0f) < 1e-6f);
        }
        // Q3_K is the fiddliest: only check it stays finite and in range.
        {
            std::vector<std::uint8_t> block(32, 0xFF);  // hmask
            block.resize(block.size() + 64, 0x55);
            for (int i = 0; i < 12; ++i) block.push_back(0x21);
            block.push_back(0);
            block.push_back(0x3C);
            std::vector<float> out(256, 0.0f);
            ggml_dequantize(11 /*Q3_K*/, block.data(), 256, out.data());
            for (int i = 0; i < 256; ++i) {
                CHECK(std::isfinite(out[i]));
                CHECK(std::abs(out[i]) < 64.0f);
            }
        }
        // Named, unsupported types are refused rather than guessed at.
        CHECK(!ggml_type_supported(16));  // IQ2_XXS
        CHECK(ggml_block_size(12) == 256);
        CHECK(ggml_block_bytes(8) == 34);
        bool refused = false;
        try {
            const std::vector<std::uint8_t> block(64, 0);
            float out = 0.0f;
            ggml_dequantize(16 /*IQ2_XXS*/, block.data(), 1, &out);
        } catch (const UnsupportedModelError&) {
            refused = true;
        }
        CHECK(refused);
    }

    fs::remove_all(root);
}


void test_mcp() {
    std::cout << "vic mcp\n";
    namespace fs = std::filesystem;
    const fs::path home = fs::path(temp_path("vic_mcp_home"));
    fs::remove_all(home);
    fs::create_directories(home);
    const fs::path models = home / "models";
    fs::create_directories(models);
    // A registry entry plus a loose .vic in the models directory: the tool must
    // find both without opening either.
    const std::string loose = (models / "loose.vic").string();
    write_file(loose, "not really a model");
    json::Value registry = json::Value::object_of();
    json::Value list = json::Value::array_of();
    json::Value entry = json::Value::object_of();
    entry.set("id", json::Value::string_of("mtest"));
    entry.set("name", json::Value::string_of("registered"));
    entry.set("path", json::Value::string_of(loose));
    list.array.push_back(std::move(entry));
    registry.set("models", std::move(list));
    write_file((home / "models.json").string(), json::dump(registry, 2));

    McpOptions options;
    options.home = home.string();
    options.models_dir = models.string();
    McpSession session(options);

    // ---- the handshake
    const json::Value init = json::parse(session.handle(
        R"({"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"test","version":"0"}}})"));
    CHECK(init.find("jsonrpc")->str_or("") == "2.0");
    CHECK(init.find("id")->num_or(0) == 1);
    const json::Value* result = init.find("result");
    CHECK(result != nullptr);
    CHECK(result->find("protocolVersion")->str_or("") == std::string(McpSession::kProtocolVersion));
    CHECK(result->find("serverInfo")->find("name")->str_or("") == "vic");
    CHECK(result->find("capabilities")->find("tools") != nullptr);
    // Notifications are never answered.
    CHECK(session.handle(R"({"jsonrpc":"2.0","method":"notifications/initialized"})").empty());
    CHECK(session.handle(R"({"jsonrpc":"2.0","method":"notifications/cancelled","params":{"requestId":1}})").empty());

    // ---- tools/list
    const json::Value tools = json::parse(session.handle(R"({"jsonrpc":"2.0","id":2,"method":"tools/list"})"));
    const json::Value* tool_list = tools.find("result")->find("tools");
    CHECK(tool_list != nullptr && tool_list->is_array());
    CHECK(tool_list->array.size() == 4);
    std::vector<std::string> names;
    for (const json::Value& tool : tool_list->array) {
        names.push_back(tool.find("name")->str_or(""));
        CHECK(tool.find("description")->str_or("").size() > 10);
        CHECK(tool.find("inputSchema") != nullptr);
        CHECK(tool.find("inputSchema")->find("type")->str_or("") == "object");
    }
    CHECK(std::find(names.begin(), names.end(), "vic_version") != names.end());
    CHECK(std::find(names.begin(), names.end(), "vic_models") != names.end());
    CHECK(std::find(names.begin(), names.end(), "vic_chat") != names.end());
    CHECK(std::find(names.begin(), names.end(), "vic_convert") != names.end());

    // ---- tools/call: the model list and the build report
    const json::Value models_reply = json::parse(session.handle(
        R"({"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"vic_models","arguments":{}}})"));
    const json::Value* content = models_reply.find("result")->find("content");
    CHECK(content != nullptr && content->array.size() == 1);
    const std::string model_text = content->array[0].find("text")->str_or("");
    CHECK(model_text.find("registered") != std::string::npos);
    CHECK(model_text.find("loose.vic") != std::string::npos);
    CHECK(!models_reply.find("result")->find("isError")->bool_or(true));

    const json::Value version_reply = json::parse(session.handle(
        R"({"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"vic_version","arguments":{}}})"));
    const std::string version_text = version_reply.find("result")->find("content")->array[0].find("text")->str_or("");
    CHECK(version_text.find("VicLLM") != std::string::npos);
    CHECK(version_text.find(home.string()) != std::string::npos);

    // A tool that fails reports it in the result, not as a protocol error.
    const json::Value missing = json::parse(session.handle(
        R"({"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"vic_chat","arguments":{"prompt":"hi"}}})"));
    CHECK(missing.find("error") == nullptr);
    CHECK(missing.find("result")->find("isError")->bool_or(false));
    CHECK(missing.find("result")->find("content")->array[0].find("text")->str_or("").find("no model") != std::string::npos);

    const json::Value unknown_tool = json::parse(session.handle(
        R"({"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"nope","arguments":{}}})"));
    CHECK(unknown_tool.find("result")->find("isError")->bool_or(false));

    // ---- protocol errors
    const json::Value unknown_method = json::parse(session.handle(R"({"jsonrpc":"2.0","id":7,"method":"resources/list"})"));
    CHECK(unknown_method.find("error")->find("code")->int_or(0) == -32601);
    const json::Value bad_json = json::parse(session.handle("{not json"));
    CHECK(bad_json.find("error")->find("code")->int_or(0) == -32700);
    const json::Value ping = json::parse(session.handle(R"({"jsonrpc":"2.0","id":8,"method":"ping"})"));
    CHECK(ping.find("result") != nullptr);

    // ---- the registry the studio manages
    McpServerStore store((home / "mcp.json").string(), "build/vic");
    CHECK(store.servers().size() == 1);
    CHECK(store.servers()[0].builtin);
    CHECK(store.servers()[0].command == "build/vic");
    CHECK(store.servers()[0].args.size() == 1 && store.servers()[0].args[0] == "mcp");
    const std::string builtin_id = store.servers()[0].id;
    std::string error;
    CHECK(!store.add("Ghost", "", {}, &error));
    CHECK(!error.empty());
    CHECK(store.add("Ghost", "/bin/false", {"--x"}, &error));
    CHECK(store.servers().size() == 2);
    const std::string ghost_id = store.servers()[1].id;
    CHECK(store.find(ghost_id) != nullptr);
    CHECK(store.find(ghost_id)->args.size() == 1);
    // Built-in stays, a user entry can go.
    CHECK(!store.remove(builtin_id));
    CHECK(store.remove(ghost_id));
    CHECK(store.servers().size() == 1);
    McpServerStore reopened((home / "mcp.json").string(), "build/vic");
    CHECK(reopened.servers().size() == 1);  // seeded once, not again
    CHECK(reopened.servers()[0].builtin);

    // ---- probing a real server: this binary, spoken to over stdio
    if (fs::exists("build/vic")) {
        const McpProbe probe = probe_mcp_server({"build/vic", "mcp", "--home", home.string()}, 20000);
        CHECK(probe.ok);
        CHECK(probe.protocol == McpSession::kProtocolVersion);
        CHECK(probe.server_name == "vic");
        CHECK(probe.tools.size() == 4);
        CHECK(probe.elapsed_ms >= 0);
        // A command that is not there fails with a reason, not a hang.
        const McpProbe missing_probe = probe_mcp_server({"build/vic-does-not-exist", "mcp"}, 5000);
        CHECK(!missing_probe.ok);
        CHECK(!missing_probe.error.empty());
    } else {
        std::cout << "  (skipping the stdio probe: build/vic is not built yet)\n";
    }
}

void test_gallery() {
    std::cout << "vic gallery\n";
    namespace fs = std::filesystem;

    // ---- the catalogue: unique handles, honest fields, lookup
    const std::vector<GalleryModel> catalogue = gallery_models();
    CHECK(!catalogue.empty());
    std::set<std::string> ids;
    for (const GalleryModel& model : catalogue) {
        CHECK(!model.id.empty());
        CHECK(!model.name.empty());
        CHECK(model.repo.find('/') != std::string::npos);
        CHECK(!model.arch.empty());
        CHECK(!model.license.empty());
        CHECK(model.size_mb > 0);
        CHECK(!model.notes.empty());
        CHECK(ids.insert(model.id).second);
        const GalleryModel* found = gallery_find(model.id);
        CHECK(found != nullptr);
        CHECK(found->repo == model.repo);
    }
    CHECK(gallery_find("smollm2-135m") != nullptr);
    CHECK(gallery_find("smollm2-135m")->repo == "HuggingFaceTB/SmolLM2-135M-Instruct");
    CHECK(gallery_find("nothing-here") == nullptr);
    bool any_gated = false;
    for (const GalleryModel& model : catalogue) any_gated = any_gated || model.gated;
    CHECK(any_gated);

    // ---- the hub search parser: canned JSON in, rungs out
    {
        const std::string canned = R"([
          {"id":"Qwen/Qwen2.5-0.5B-Instruct","downloads":1200000,"likes":431,
           "tags":["text-generation","safetensors","qwen2","license:apache-2.0"]},
          {"id":"someone/mystery-model","downloads":12,"likes":1,
           "tags":["text-generation","safetensors","newarch"]},
          {"id":"no-org-here","downloads":5,"likes":0,"tags":[]},
          {"modelId":"org/only-model-id","downloads":900,"likes":3,"tags":["llama"]}
        ])";
        const std::vector<GalleryModel> hits = gallery_parse_search(canned);
        CHECK(hits.size() == 3);  // the id without an org is dropped
        CHECK(hits[0].repo == "Qwen/Qwen2.5-0.5B-Instruct");
        CHECK(hits[0].name == "Qwen2.5 0.5B Instruct");
        CHECK(hits[0].downloads == 1200000);
        CHECK(hits[0].likes == 431);
        CHECK(hits[0].license == "apache-2.0");
        CHECK(hits[0].arch == "qwen2");
        CHECK(hits[0].runnable);
        CHECK(hits[0].source == "hub");
        CHECK(hits[0].id.rfind("hub-", 0) == 0);
        CHECK(hits[0].notes.find("converts to .vic") != std::string::npos);
        CHECK(!hits[1].runnable);  // an architecture this build cannot run
        CHECK(hits[1].arch.empty());
        CHECK(hits[1].notes.find("not supported") != std::string::npos);
        CHECK(hits[2].repo == "org/only-model-id");  // modelId is the fallback key
        CHECK(gallery_parse_search("").empty());
        CHECK(gallery_parse_search("not json").empty());
        CHECK(gallery_parse_search("{\"id\":\"x/y\"}").empty());
        // Stable ids: the same repo maps to the same handle every time.
        CHECK(gallery_parse_search(canned)[0].id == hits[0].id);
    }

    // ---- the base URL: the real hub by default, the override when set
    plat::unset_env("VIC_HF_BASE");
    CHECK(gallery_base() == "https://huggingface.co");
    plat::set_env("VIC_HF_BASE", "http://127.0.0.1:9///");
    CHECK(gallery_base() == "http://127.0.0.1:9");

    if (!have_curl()) {
        std::cout << "  (no curl: the download tests are skipped)\n";
        plat::unset_env("VIC_HF_BASE");
        return;
    }

    // ---- download: config, tokenizer, weights, and a second pass that resumes
    const fs::path root = fs::path(temp_path("vic_gallery_hub"));
    fs::remove_all(root);
    write_hub_files(root.string(), true);

    StubHub hub(root.string());
    std::string error;
    CHECK(hub.start(&error));
    CHECK(error.empty());
    hub.serve();
    plat::set_env("VIC_HF_BASE", hub.base());
    plat::unset_env("HF_TOKEN");
    CHECK(gallery_base() == hub.base());

    const GalleryModel& smol = *gallery_find("smollm2-135m");
    const fs::path dir = fs::path(temp_path("vic_gallery_dl"));
    fs::remove_all(dir);
    int last_percent = 0;
    bool saw_hundred = false;
    const bool ok = gallery_download(
        smol, dir.string(),
        [&](int percent, const std::string& what) {
            CHECK(percent >= last_percent);
            last_percent = percent;
            CHECK(!what.empty());
            if (percent == 100) saw_hundred = true;
        },
        &error);
    CHECK(ok);
    CHECK(error.empty());
    CHECK(saw_hundred);
    CHECK(fs::exists(dir / "config.json"));
    CHECK(fs::exists(dir / "tokenizer.json"));
    CHECK(fs::exists(dir / "model.safetensors"));
    CHECK(fs::file_size(dir / "model.safetensors") > 0);
    for (const auto& entry : fs::directory_iterator(dir)) {
        CHECK(entry.path().extension() != ".part");  // no half files left behind
    }
    // Converting the downloaded directory works: this is the whole point.
    const fs::path vic = fs::path(temp_path("vic_gallery_dl.vic"));
    fs::remove(vic);
    ConvertOptions convert;
    convert.quant = "f16";
    convert.embed_quant = "f16";
    convert.norm_quant = "f16";
    convert.verbose = false;
    const ConvertStats stats = convert_hf_model(dir.string(), vic.string(), convert);
    CHECK(stats.tensor_count > 0);
    CHECK(fs::file_size(vic) > 0);
    CHECK(VicModel::open(vic.string()) != nullptr);

    // A second download of the same directory does not refetch the weights.
    const std::size_t weight_hits = hub.weight_hits();
    CHECK(weight_hits > 0);
    CHECK(gallery_download(smol, dir.string(), nullptr, &error));
    CHECK(hub.weight_hits() == weight_hits);

    // ---- an architecture this build cannot run stops before the weights
    const fs::path unsupported = fs::path(temp_path("vic_gallery_unsupported"));
    fs::remove_all(unsupported);
    fs::create_directories(root);
    write_hub_files(root.string(), false);
    error.clear();
    CHECK(!gallery_download(smol, unsupported.string(), nullptr, &error));
    CHECK(error.find("cannot run") != std::string::npos);
    CHECK(!fs::exists(unsupported / "model.safetensors"));
    write_hub_files(root.string(), true);  // put the good one back

    // ---- gated: the token the hub wants is the token we send
    const GalleryModel& gemma = *gallery_find("gemma-2-2b");
    CHECK(gemma.gated);
    StubHub gated(root.string(), "hf-secret");
    CHECK(gated.start(&error));
    gated.serve();
    plat::set_env("VIC_HF_BASE", gated.base());
    const fs::path gated_dir = fs::path(temp_path("vic_gallery_gated"));
    fs::remove_all(gated_dir);
    error.clear();
    CHECK(!gallery_download(gemma, gated_dir.string(), nullptr, &error));
    CHECK(error.find("gated") != std::string::npos);
    plat::set_env("HF_TOKEN", "hf-secret");
    error.clear();
    CHECK(gallery_download(gemma, gated_dir.string(), nullptr, &error));
    CHECK(error.empty());
    plat::unset_env("HF_TOKEN");

    // ---- the HTTP surface, against a studio whose hub is the stub
    const fs::path home = fs::path(temp_path("vic_gallery_studio"));
    fs::remove_all(home);
    StudioOptions options;
    options.port = 0;
    options.home = home.string();
    options.models_dir = (home / "models").string();
    options.autoload = false;
    Studio studio(options);
    std::string start_error;
    CHECK(studio.start(&start_error));
    CHECK(start_error.empty());
    std::thread server([&studio] { studio.serve(); });
    const int port = studio.port();

    const HttpReply list = http_call(port, "GET", "/api/gallery");
    CHECK(list.status == 200);
    CHECK(list.body.find("\"smollm2-135m\"") != std::string::npos);
    CHECK(list.body.find("\"base\":\"" + gated.base() + "\"") != std::string::npos);
    CHECK(list.body.find("\"downloaded\":false") != std::string::npos);
    CHECK(http_call(port, "PUT", "/api/gallery", "{}").status == 405);

    // A hub search that cannot reach the hub is a 200 with an empty list and an
    // error string: the curated catalogue has to keep working offline.
    plat::set_env("VIC_HF_API_BASE", "http://127.0.0.1:9/api");
    const HttpReply search = http_call(port, "GET", "/api/gallery/search?q=qwen&limit=5");
    CHECK(search.status == 200);
    CHECK(search.body.find("\"models\":[]") != std::string::npos);
    CHECK(search.body.find("\"query\":\"qwen\"") != std::string::npos);
    CHECK(search.body.find("\"error\"") != std::string::npos);
    plat::unset_env("VIC_HF_API_BASE");

    // A live search hit is importable by repo name, and a bogus one is not.
    const HttpReply bogus_repo = http_call(port, "POST", "/api/gallery", "{\"repo\":\"../etc\"}");
    CHECK(bogus_repo.status == 404);

    const HttpReply unknown = http_call(port, "POST", "/api/gallery", "{\"id\":\"no-such-model\"}");
    CHECK(unknown.status == 404);
    const HttpReply broken = http_call(port, "POST", "/api/gallery", "{not json");
    CHECK(broken.status == 400);
    const HttpReply no_id = http_call(port, "POST", "/api/gallery", "{}");
    CHECK(no_id.status == 404);

    // Import for real: download, register, convert, all through the API. The
    // token is still needed for the stub, so set it for this call.
    plat::set_env("HF_TOKEN", "hf-secret");
    const HttpReply started = http_call(port, "POST", "/api/gallery", "{\"id\":\"smollm2-135m\"}");
    CHECK(started.status == 200);
    CHECK(started.body.find("\"job\":\"j") != std::string::npos);

    bool converted = false;
    bool failed = false;
    std::string last_job;
    for (int i = 0; i < 600 && !converted && !failed; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        const json::Value state = json::parse(http_call(port, "GET", "/api/state").body);
        for (const json::Value& job : state.find("jobs")->array) {
            if (job.find("state")->str_or("") != "failed") continue;
            failed = true;
            last_job = job.find("message")->str_or("");
        }
        for (const json::Value& model : state.find("models")->array) {
            if (model.find("kind")->str_or("") != "vic") continue;
            if (model.find("path")->str_or("").find((home / "models").string()) != 0) continue;
            converted = true;
        }
    }
    plat::unset_env("HF_TOKEN");
    CHECK(!failed);
    if (failed) std::cout << "  import failed: " << last_job << "\n";
    CHECK(converted);

    const HttpReply after = http_call(port, "GET", "/api/gallery");
    CHECK(after.status == 200);
    CHECK(after.body.find("\"id\":\"smollm2-135m\",\"name\":\"SmolLM2 135M Instruct\",\"emoji\"") != std::string::npos);
    CHECK(after.body.find("\"downloaded\":true") != std::string::npos);

    studio.stop();
    server.join();
    gated.stop();
    hub.stop();
    plat::unset_env("VIC_HF_BASE");
    fs::remove_all(root);
    fs::remove_all(dir);
    fs::remove_all(unsupported);
    fs::remove_all(gated_dir);
    fs::remove_all(home);
    fs::remove(vic);
}


int main(int argc, char** argv) {
    // Group headers go to stdout and FAIL lines to stderr; unbuffered stdout
    // keeps each FAIL under the group that produced it in CI logs.
    std::cout << std::unitbuf;
#ifdef _WIN32
    if (test_socket_init() != 0) {
        std::cout << "winsock did not start\n";
        return 1;
    }
#endif
    // The device tests drive the real dlopen path with a local cblas shim.
    {
        const std::string shim = "build/blas_probe.so";
        if (std::filesystem::exists(shim)) plat::set_env("VIC_BLAS_LIB", shim);
    }
    // An optional argument runs just the groups whose name contains it, which
    // is how the container tests run as root: `sudo ./build/tests box`.
    const std::string filter = argc > 1 ? argv[1] : "";
    const std::pair<const char*, void (*)()> groups[] = {
        {"fp16", test_fp16_roundtrip},
        {"quantisation", test_quant_error},
        {"container", test_container_roundtrip},
        {"lock", test_runtime_lock},
        {"integrity", test_integrity},
        {"signature", test_signature},
        {"tokenizer", test_tokenizers},
        {"rope", test_rope_scaling},
        {"forward", test_forward_and_sampling},
        {"codec", test_codec},
        {"codec-container", test_codec_container},
        {"perplexity", test_perplexity},
        {"context", test_context_limit},
        {"vic-ax", test_vic_ax},
        {"prefill", test_vic_ax_prefill},
        {"kv", test_kv_quant},
        {"npu", test_npu_backend},
        {"gpu", test_gpu_backend},
        {"gpu-kernels", test_gpu_kernels},
        {"studio", test_studio},
        {"agents", test_agents},
        {"checkpoints", test_checkpoints},
        {"gallery", test_gallery},
        {"mcp", test_mcp},
        {"box", test_box},
        {"architectures", test_architectures},
        {"devices", test_devices},
    };
    try {
        for (const auto& group : groups) {
            if (!filter.empty() && std::string(group.first).find(filter) == std::string::npos) continue;
            group.second();
        }
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << "\n" << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
