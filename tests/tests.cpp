// VicLLM test suite: real code paths, no mocks.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "convert.hpp"
#include "json.hpp"
#include "model.hpp"
#include "tokenizer.hpp"
#include "ax/ax.hpp"
#include "vic.hpp"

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
    for (int k : {0, 2, 4}) {
        std::vector<float> shorter(static_cast<std::size_t>(k + 1) * vocab);
        runtime.reset();
        runtime.forward(prompt.data(), k + 1, shorter.data(), true);
        double max_diff = 0.0;
        for (int v = 0; v < vocab; ++v) {
            max_diff = std::max(max_diff, std::fabs(double(shorter[std::size_t(k) * vocab + v] -
                                                             all[std::size_t(k) * vocab + v])));
        }
        CHECK_NEAR(max_diff, 0.0, 1e-4);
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
    // two chunks (forcing a capacity grow) equals one 14-token pass.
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
            double max_diff = 0.0;
            for (int v = 0; v < vocab; ++v) {
                max_diff = std::max(max_diff, std::fabs(double(second[std::size_t(6) * vocab + v] -
                                                               one[std::size_t(13) * vocab + v])));
            }
            CHECK(max_diff < 1e-4);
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

int main() {
    try {
        test_fp16_roundtrip();
        test_quant_error();
        test_container_roundtrip();
        test_runtime_lock();
        test_integrity();
        test_signature();
        test_tokenizers();
        test_forward_and_sampling();
        test_context_limit();
        test_vic_ax();
        test_vic_ax_prefill();
        test_kv_quant();
        test_npu_backend();
    } catch (const std::exception& e) {
        std::cerr << "unexpected exception: " << e.what() << "\n";
        return 1;
    }
    std::cout << "\n" << (g_checks - g_failures) << "/" << g_checks << " checks passed\n";
    return g_failures == 0 ? 0 : 1;
}
