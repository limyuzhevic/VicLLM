// API keys for the OpenAI-compatible endpoint.
//
// Keys are shown once, at creation, and only their SHA-256 is stored, so a
// leaked keys.json does not leak usable credentials. The store is a plain JSON
// file under the Studio home; there is no session state beyond it.
#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "json.hpp"

namespace vic {

struct ApiKey {
    std::string id;      // short id used by the UI ("k_7f3a9c21")
    std::string name;    // user-supplied label
    std::string prefix;  // first characters of the secret, safe to display
    std::string hash;    // sha256(secret), hex
    std::int64_t created = 0;
    std::int64_t last_used = 0;
    std::uint64_t uses = 0;
    bool enabled = true;
};

class ApiKeyStore {
 public:
    explicit ApiKeyStore(std::string path) : path_(std::move(path)) { load(); }

    // Creates a key and returns the full secret. This is the only time the
    // secret exists outside the caller: it is not stored and cannot be shown
    // again.
    struct Created {
        ApiKey key;
        std::string secret;
    };
    Created create(const std::string& name);

    bool revoke(const std::string& id);
    // `name` empty leaves it unchanged; `enabled` < 0 leaves it unchanged.
    bool update(const std::string& id, const std::string& name, int enabled);

    // Returns the matching key (and records the use) or nullptr.
    // Records the use, so it is not const even though the query is read-only.
    const ApiKey* verify(const std::string& secret);

    std::vector<ApiKey> list() const;
    std::size_t size() const;
    const std::string& path() const { return path_; }

    // Public view of the keys: never includes the hash or the secret.
    json::Value to_json() const;

 private:
    void load();
    void save() const;

    std::string path_;
    mutable std::mutex mu_;
    std::vector<ApiKey> keys_;
};

// "sk-vic-" + 32 lowercase hex characters, from the OS entropy source.
std::string generate_api_secret();
std::string hash_api_secret(const std::string& secret);

}  // namespace vic
