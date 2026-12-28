// Resident-weight bookkeeping shared by the GPU providers (Metal, OpenCL).
//
// Both providers keep weights on the device, keyed by the host pointer they were
// uploaded from. A host pointer is not an identity: once a model is unmapped or
// a dequantised weight vector is freed, the allocator hands the same address to
// the next model, and a pure pointer-keyed cache then multiplies the new
// activations by the old model's weights. That is what made chunked prefill and
// one-shot prefill disagree by O(1) on macOS (one ran on the GPU, one did not).
//
// Two guards, used together:
//   * owners call ax::gpu_forget(begin, bytes) before memory that may have been
//     uploaded goes away (unmap, cache eviction, scratch reuse);
//   * every lookup re-checks the size and a sampled fingerprint of the host
//     bytes, so a stale entry that slipped past the first guard is re-uploaded
//     instead of being used.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace vic::ax::gpu_cache {

// FNV-1a over the length, the first and last 64 bytes and up to 256 evenly
// spaced 8-byte words. O(1) in the tensor size, so it can run on every call.
inline std::uint64_t fingerprint(const void* host, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(host);
    std::uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const unsigned char* data, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            h ^= data[i];
            h *= 1099511628211ull;
        }
    };
    std::uint64_t len = bytes;
    unsigned char lenb[sizeof len];
    std::memcpy(lenb, &len, sizeof len);
    mix(lenb, sizeof lenb);
    if (bytes == 0 || p == nullptr) return h;
    const std::size_t edge = bytes < 64 ? bytes : 64;
    mix(p, edge);
    mix(p + (bytes - edge), edge);
    if (bytes >= 8) {
        const std::size_t samples = 256;
        const std::size_t span = bytes - 8;
        for (std::size_t i = 0; i < samples; ++i) mix(p + span * i / (samples - 1), 8);
    }
    return h;
}

// True when [key, key + key_bytes) overlaps [begin, begin + bytes).
inline bool overlaps(const void* key, std::size_t key_bytes, const void* begin, std::size_t bytes) {
    const auto k = reinterpret_cast<std::uintptr_t>(key);
    const auto b = reinterpret_cast<std::uintptr_t>(begin);
    return k < b + bytes && b < k + (key_bytes == 0 ? 1 : key_bytes);
}

}  // namespace vic::ax::gpu_cache
