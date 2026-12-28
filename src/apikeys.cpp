#include "apikeys.hpp"

#include "plat.hpp"

#include <algorithm>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>

#include "sha256.hpp"

namespace vic {
namespace {

std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return std::string();
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_text_atomic(const std::string& path, const std::string& data) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) return;
        out.write(data.data(), static_cast<std::streamsize>(data.size()));
    }
    plat::replace_file(tmp, path);
}

std::string short_id() {
    static std::mt19937_64 rng{std::random_device{}()};
    char buf[24];
    std::snprintf(buf, sizeof(buf), "k_%08llx", static_cast<unsigned long long>(rng() & 0xFFFFFFFFull));
    return buf;
}

void make_dir_for(const std::string& path) {
    std::error_code ec;
    const std::filesystem::path parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);
}

}  // namespace

std::string generate_api_secret() {
    static const char* kHex = "0123456789abcdef";
    std::random_device device;  // /dev/urandom on POSIX, BCryptGenRandom on Windows
    std::string out = "sk-vic-";
    for (int i = 0; i < 16; ++i) {
        const unsigned char byte = static_cast<unsigned char>(device() & 0xFF);
        out.push_back(kHex[byte >> 4]);
        out.push_back(kHex[byte & 0xF]);
    }
    return out;
}

std::string hash_api_secret(const std::string& secret) { return hex(sha256(secret.data(), secret.size())); }

void ApiKeyStore::load() {
    keys_.clear();
    const std::string text = read_text(path_);
    if (text.empty()) return;
    json::Value root;
    try {
        root = json::parse(text);
    } catch (const std::exception&) {
        return;  // a corrupt key file must not take the server down
    }
    const json::Value* arr = root.find("keys");
    if (arr == nullptr || !arr->is_array()) return;
    for (const json::Value& v : arr->array) {
        ApiKey key;
        key.id = v.find("id") != nullptr ? v.find("id")->str_or("") : "";
        key.name = v.find("name") != nullptr ? v.find("name")->str_or("") : "";
        key.prefix = v.find("prefix") != nullptr ? v.find("prefix")->str_or("") : "";
        key.hash = v.find("hash") != nullptr ? v.find("hash")->str_or("") : "";
        key.created = static_cast<std::int64_t>(v.find("created") != nullptr ? v.find("created")->num_or(0) : 0);
        key.last_used = static_cast<std::int64_t>(v.find("last_used") != nullptr ? v.find("last_used")->num_or(0) : 0);
        key.uses = static_cast<std::uint64_t>(v.find("uses") != nullptr ? v.find("uses")->num_or(0) : 0);
        key.enabled = v.find("enabled") != nullptr ? v.find("enabled")->bool_or(true) : true;
        if (!key.id.empty() && !key.hash.empty()) keys_.push_back(std::move(key));
    }
}

void ApiKeyStore::save() const {
    json::Value arr = json::Value::array_of();
    for (const ApiKey& key : keys_) {
        json::Value v = json::Value::object_of();
        v.set("id", json::Value::string_of(key.id));
        v.set("name", json::Value::string_of(key.name));
        v.set("prefix", json::Value::string_of(key.prefix));
        v.set("hash", json::Value::string_of(key.hash));
        v.set("created", json::Value::number_of(double(key.created)));
        v.set("last_used", json::Value::number_of(double(key.last_used)));
        v.set("uses", json::Value::number_of(double(key.uses)));
        v.set("enabled", json::Value::boolean_of(key.enabled));
        arr.array.push_back(std::move(v));
    }
    json::Value root = json::Value::object_of();
    root.set("version", json::Value::number_of(1));
    root.set("keys", std::move(arr));
    make_dir_for(path_);
    write_text_atomic(path_, json::dump(root, 2));
}

ApiKeyStore::Created ApiKeyStore::create(const std::string& name) {
    std::lock_guard<std::mutex> lock(mu_);
    Created created;
    created.secret = generate_api_secret();
    created.key.id = short_id();
    while (std::any_of(keys_.begin(), keys_.end(), [&](const ApiKey& k) { return k.id == created.key.id; })) {
        created.key.id = short_id();
    }
    created.key.name = name.empty() ? "default" : name.substr(0, 80);
    created.key.prefix = created.secret.substr(0, 15);
    created.key.hash = hash_api_secret(created.secret);
    created.key.created = static_cast<std::int64_t>(std::time(nullptr));
    created.key.enabled = true;
    keys_.push_back(created.key);
    save();
    return created;
}

bool ApiKeyStore::revoke(const std::string& id) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = std::find_if(keys_.begin(), keys_.end(), [&](const ApiKey& k) { return k.id == id; });
    if (it == keys_.end()) return false;
    keys_.erase(it);
    save();
    return true;
}

bool ApiKeyStore::update(const std::string& id, const std::string& name, int enabled) {
    std::lock_guard<std::mutex> lock(mu_);
    const auto it = std::find_if(keys_.begin(), keys_.end(), [&](const ApiKey& k) { return k.id == id; });
    if (it == keys_.end()) return false;
    if (!name.empty()) it->name = name.substr(0, 80);
    if (enabled >= 0) it->enabled = enabled != 0;
    save();
    return true;
}

const ApiKey* ApiKeyStore::verify(const std::string& secret) {
    if (secret.empty()) return nullptr;
    const std::string hash = hash_api_secret(secret);
    std::lock_guard<std::mutex> lock(mu_);
    for (ApiKey& key : keys_) {
        if (!key.enabled) continue;
        // Constant-time-ish compare: the hashes are not secret, but comparing
        // the whole string avoids an early-exit oracle anyway.
        std::uint8_t diff = 0;
        if (key.hash.size() != hash.size()) continue;
        for (std::size_t i = 0; i < hash.size(); ++i) diff |= std::uint8_t(key.hash[i] ^ hash[i]);
        if (diff != 0) continue;
        key.last_used = static_cast<std::int64_t>(std::time(nullptr));
        ++key.uses;
        save();
        return &key;
    }
    return nullptr;
}

std::vector<ApiKey> ApiKeyStore::list() const {
    std::lock_guard<std::mutex> lock(mu_);
    return keys_;
}

std::size_t ApiKeyStore::size() const {
    std::lock_guard<std::mutex> lock(mu_);
    return keys_.size();
}

json::Value ApiKeyStore::to_json() const {
    std::lock_guard<std::mutex> lock(mu_);
    json::Value arr = json::Value::array_of();
    for (const ApiKey& key : keys_) {
        json::Value v = json::Value::object_of();
        v.set("id", json::Value::string_of(key.id));
        v.set("name", json::Value::string_of(key.name));
        v.set("prefix", json::Value::string_of(key.prefix));
        v.set("created", json::Value::number_of(double(key.created)));
        v.set("last_used", json::Value::number_of(double(key.last_used)));
        v.set("uses", json::Value::number_of(double(key.uses)));
        v.set("enabled", json::Value::boolean_of(key.enabled));
        arr.array.push_back(std::move(v));
    }
    return arr;
}

}  // namespace vic
