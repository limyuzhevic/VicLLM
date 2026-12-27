// SHA-256, HMAC-SHA256 and CRC32 used for .vic integrity checks.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace vic {

using Sha256Digest = std::array<std::uint8_t, 32>;

Sha256Digest sha256(const void* data, std::size_t len);
Sha256Digest sha256(const std::string& s);
Sha256Digest hmac_sha256(const std::string& key, const void* data, std::size_t len);

std::string hex(const std::uint8_t* data, std::size_t len);
std::string hex(const Sha256Digest& digest);

std::uint32_t crc32(const void* data, std::size_t len, std::uint32_t seed = 0);

}  // namespace vic
