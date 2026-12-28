// Apple Metal provider for Vic-AX.
//
// Implemented in ax_metal.mm, which is compiled only on macOS (see the
// Makefile). The rest of the engine only sees this plain C++ interface, so the
// Linux build never needs an Objective-C compiler or a framework.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace vic::ax::metal {

// Opens the default MTLDevice and builds the kernel library. Returns false and
// fills `reason` when Metal is unavailable, so the caller can fall back to the
// OpenCL provider or the CPU kernels.
bool init(std::string& device_name, std::string& reason);

bool gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int group);
bool gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int group);
bool gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim);
bool gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int tokens, int group, int ldy);
bool gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int tokens, int group, int ldy);

// Drops every resident buffer uploaded from host memory overlapping
// [begin, begin + bytes). Called before that memory is unmapped or freed.
void forget(const void* begin, std::size_t bytes);

}  // namespace vic::ax::metal
