// Apple Metal provider for Vic-AX.
//
// Compiled only on macOS (see the Makefile); the rest of the engine talks to it
// through ax_metal.hpp, a plain C++ interface. The kernels mirror the scalar
// reference exactly - 4-bit weights are dequantised as (nibble - 8) * scale and
// 8-bit weights as q * scale - so the runtime self-test in ax_gpu.cpp can
// compare them against the CPU before Metal is offered to the scheduler.
//
// A model keeps its weights resident in MTLBuffers keyed by host pointer, which
// is what makes the per-layer GEMV cheap enough to be worth the trip to the
// GPU. A host pointer is reused once its memory is freed, so every entry also
// records the size and a fingerprint of what was uploaded (see gpu_cache.hpp),
// and owners evict their ranges with forget() before freeing them.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "ax/ax_metal.hpp"
#include "ax/gpu_cache.hpp"

namespace vic::ax::metal {
namespace {

NSString* const kSource = @R"MTSL(
#include <metal_stdlib>
using namespace metal;

kernel void gemv_q4(device const uchar* q [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant int& in_dim [[buffer(4)]],
                    constant int& group [[buffer(5)]],
                    uint o [[thread_position_in_grid]]) {
    const int groups = in_dim / group;
    device const uchar* row = q + (size_t)o * (in_dim / 2);
    device const half* srow = scales + (size_t)o * groups;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        device const uchar* qb = row + g * (group / 2);
        device const float* xb = x + g * group;
        float dot = 0.0f;
        float sumx = 0.0f;
        for (int j = 0; j < group / 2; ++j) {
            const uchar byte = qb[j];
            dot += float(byte & 0x0F) * xb[2 * j];
            dot += float(byte >> 4) * xb[2 * j + 1];
        }
        for (int j = 0; j < group; ++j) sumx += xb[j];
        acc += float(srow[g]) * (dot - 8.0f * sumx);
    }
    y[o] = acc;
}

kernel void gemv_q8(device const char* q [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant int& in_dim [[buffer(4)]],
                    constant int& group [[buffer(5)]],
                    uint o [[thread_position_in_grid]]) {
    const int groups = in_dim / group;
    device const char* row = q + (size_t)o * in_dim;
    device const half* srow = scales + (size_t)o * groups;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        device const char* qb = row + g * group;
        device const float* xb = x + g * group;
        float dot = 0.0f;
        for (int j = 0; j < group; ++j) dot += float(qb[j]) * xb[j];
        acc += float(srow[g]) * dot;
    }
    y[o] = acc;
}

kernel void gemv_f32(device const float* w [[buffer(0)]],
                     device const float* x [[buffer(1)]],
                     device float* y [[buffer(2)]],
                     constant int& in_dim [[buffer(3)]],
                     uint o [[thread_position_in_grid]]) {
    device const float* row = w + (size_t)o * in_dim;
    float acc = 0.0f;
    for (int k = 0; k < in_dim; ++k) acc += row[k] * x[k];
    y[o] = acc;
}

kernel void gemm_q4(device const uchar* q [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant int& in_dim [[buffer(4)]],
                    constant int& group [[buffer(5)]],
                    constant int& ldy [[buffer(6)]],
                    uint2 pos [[thread_position_in_grid]]) {
    const int o = pos.x;
    const int t = pos.y;
    const int groups = in_dim / group;
    device const uchar* row = q + (size_t)o * (in_dim / 2);
    device const half* srow = scales + (size_t)o * groups;
    device const float* xt = x + (size_t)t * in_dim;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        device const uchar* qb = row + g * (group / 2);
        device const float* xb = xt + g * group;
        float dot = 0.0f;
        float sumx = 0.0f;
        for (int j = 0; j < group / 2; ++j) {
            const uchar byte = qb[j];
            dot += float(byte & 0x0F) * xb[2 * j];
            dot += float(byte >> 4) * xb[2 * j + 1];
        }
        for (int j = 0; j < group; ++j) sumx += xb[j];
        acc += float(srow[g]) * (dot - 8.0f * sumx);
    }
    y[(size_t)t * ldy + o] = acc;
}

kernel void gemm_q8(device const char* q [[buffer(0)]],
                    device const half* scales [[buffer(1)]],
                    device const float* x [[buffer(2)]],
                    device float* y [[buffer(3)]],
                    constant int& in_dim [[buffer(4)]],
                    constant int& group [[buffer(5)]],
                    constant int& ldy [[buffer(6)]],
                    uint2 pos [[thread_position_in_grid]]) {
    const int o = pos.x;
    const int t = pos.y;
    const int groups = in_dim / group;
    device const char* row = q + (size_t)o * in_dim;
    device const half* srow = scales + (size_t)o * groups;
    device const float* xt = x + (size_t)t * in_dim;
    float acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        device const char* qb = row + g * group;
        device const float* xb = xt + g * group;
        float dot = 0.0f;
        for (int j = 0; j < group; ++j) dot += float(qb[j]) * xb[j];
        acc += float(srow[g]) * dot;
    }
    y[(size_t)t * ldy + o] = acc;
}
)MTSL";

struct State {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLComputePipelineState> p_gemv_q4 = nil;
    id<MTLComputePipelineState> p_gemv_q8 = nil;
    id<MTLComputePipelineState> p_gemv_f32 = nil;
    id<MTLComputePipelineState> p_gemm_q4 = nil;
    id<MTLComputePipelineState> p_gemm_q8 = nil;
    struct Resident {
        id<MTLBuffer> buffer = nil;
        std::size_t bytes = 0;
        std::uint64_t fingerprint = 0;
    };
    std::unordered_map<const void*, Resident> weights;
    std::mutex mu;
    bool failed = false;
};

// Leaked on purpose: models can be destroyed during static destruction and
// still call forget(), which must find the state alive.
State& st() {
    static State* s = new State;
    return *s;
}

id<MTLComputePipelineState> pipeline(id<MTLDevice> device, id<MTLLibrary> library, NSString* name) {
    id<MTLFunction> fn = [library newFunctionWithName:name];
    if (fn == nil) return nil;
    NSError* error = nil;
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:fn error:&error];
    [fn release];
    if (state == nil) return nil;
    return state;
}

// Weights are uploaded once and kept until their owner forgets them. An entry
// whose size or fingerprint no longer matches the host bytes is stale (the
// address was freed and reused) and is replaced. Caller holds s.mu.
id<MTLBuffer> weight_buffer(State& s, const void* host, std::size_t bytes) {
    const std::uint64_t fp = gpu_cache::fingerprint(host, bytes);
    auto it = s.weights.find(host);
    if (it != s.weights.end()) {
        if (it->second.bytes == bytes && it->second.fingerprint == fp) return it->second.buffer;
        [it->second.buffer release];
        s.weights.erase(it);
    }
    id<MTLBuffer> buf = [s.device newBufferWithBytes:host length:bytes options:MTLResourceStorageModeShared];
    if (buf == nil) return nil;
    s.weights.emplace(host, State::Resident{buf, bytes, fp});
    return buf;
}

// Runs one 2D kernel over (out_dim, tokens) and copies the result back.
bool run_quantised(id<MTLComputePipelineState> pipe, id<MTLBuffer> wbuf, id<MTLBuffer> sbuf, const float* x,
                   float* y, int out_dim, int in_dim, int tokens, int group, int ldy, bool tiled) {
    State& s = st();  // caller holds s.mu
    id<MTLBuffer> xbuf =
        [s.device newBufferWithBytes:x length:static_cast<NSUInteger>(tokens) * in_dim * sizeof(float)
                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> ybuf =
        [s.device newBufferWithLength:static_cast<NSUInteger>(tokens) * ldy * sizeof(float)
                              options:MTLResourceStorageModeShared];
    if (xbuf == nil || ybuf == nil) {
        [xbuf release];
        [ybuf release];
        return false;
    }
    id<MTLCommandBuffer> cmd = [s.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:wbuf offset:0 atIndex:0];
    [enc setBuffer:sbuf offset:0 atIndex:1];
    [enc setBuffer:xbuf offset:0 atIndex:2];
    [enc setBuffer:ybuf offset:0 atIndex:3];
    [enc setBytes:&in_dim length:sizeof(int) atIndex:4];
    [enc setBytes:&group length:sizeof(int) atIndex:5];
    if (tiled) [enc setBytes:&ldy length:sizeof(int) atIndex:6];
    const MTLSize grid = MTLSizeMake(static_cast<NSUInteger>(out_dim), static_cast<NSUInteger>(tokens), 1);
    const NSUInteger threads = static_cast<NSUInteger>(out_dim) < 64 ? static_cast<NSUInteger>(out_dim) : 64;
    [enc dispatchThreads:grid threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    const bool ok = cmd.status == MTLCommandBufferStatusCompleted;
    if (ok) std::memcpy(y, [ybuf contents], static_cast<std::size_t>(tokens) * ldy * sizeof(float));
    [xbuf release];
    [ybuf release];
    return ok;
}

bool run_f32(id<MTLComputePipelineState> pipe, const float* w, const float* x, float* y, int out_dim,
             int in_dim) {
    State& s = st();
    std::lock_guard<std::mutex> lock(s.mu);
    id<MTLBuffer> wbuf = weight_buffer(s, w, static_cast<std::size_t>(out_dim) * in_dim * sizeof(float));
    if (wbuf == nil) return false;
    id<MTLBuffer> xbuf = [s.device newBufferWithBytes:x length:static_cast<NSUInteger>(in_dim) * sizeof(float)
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> ybuf = [s.device newBufferWithLength:static_cast<NSUInteger>(out_dim) * sizeof(float)
                                               options:MTLResourceStorageModeShared];
    if (xbuf == nil || ybuf == nil) {
        [xbuf release];
        [ybuf release];
        return false;
    }
    id<MTLCommandBuffer> cmd = [s.queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
    [enc setComputePipelineState:pipe];
    [enc setBuffer:wbuf offset:0 atIndex:0];
    [enc setBuffer:xbuf offset:0 atIndex:1];
    [enc setBuffer:ybuf offset:0 atIndex:2];
    [enc setBytes:&in_dim length:sizeof(int) atIndex:3];
    const NSUInteger threads = static_cast<NSUInteger>(out_dim) < 64 ? static_cast<NSUInteger>(out_dim) : 64;
    [enc dispatchThreads:MTLSizeMake(static_cast<NSUInteger>(out_dim), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    [enc endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    const bool ok = cmd.status == MTLCommandBufferStatusCompleted;
    if (ok) std::memcpy(y, [ybuf contents], static_cast<std::size_t>(out_dim) * sizeof(float));
    [xbuf release];
    [ybuf release];
    return ok;
}

bool ready() {
    State& s = st();
    return s.queue != nil && !s.failed;
}

id<MTLBuffer> scales_buffer(State& s, const std::uint16_t* scales, int out_dim, int in_dim, int group) {
    return weight_buffer(s, scales, static_cast<std::size_t>(out_dim) * (in_dim / group) * sizeof(std::uint16_t));
}

}  // namespace

bool init(std::string& device_name, std::string& reason) {
    State& s = st();
    if (s.queue != nil) return true;
    if (s.failed) {
        reason = "Metal init failed earlier";
        return false;
    }
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            s.failed = true;
            reason = "no Metal device";
            return false;
        }
        NSError* error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:kSource options:nil error:&error];
        if (library == nil) {
            s.failed = true;
            reason = std::string("Metal kernel build failed: ") +
                     (error == nil ? "unknown error" : [[error localizedDescription] UTF8String]);
            return false;
        }
        s.p_gemv_q4 = pipeline(device, library, @"gemv_q4");
        s.p_gemv_q8 = pipeline(device, library, @"gemv_q8");
        s.p_gemv_f32 = pipeline(device, library, @"gemv_f32");
        s.p_gemm_q4 = pipeline(device, library, @"gemm_q4");
        s.p_gemm_q8 = pipeline(device, library, @"gemm_q8");
        [library release];
        if (s.p_gemv_q4 == nil || s.p_gemv_q8 == nil || s.p_gemv_f32 == nil || s.p_gemm_q4 == nil ||
            s.p_gemm_q8 == nil) {
            s.failed = true;
            reason = "Metal kernel function missing";
            return false;
        }
        s.queue = [device newCommandQueue];
        if (s.queue == nil) {
            s.failed = true;
            reason = "Metal command queue creation failed";
            return false;
        }
        s.device = device;
        NSString* name = [device name];
        device_name = name == nil ? "Apple GPU" : [name UTF8String];
    }
    return true;
}

bool gemv_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int group) {
    State& s = st();
    if (!ready()) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    id<MTLBuffer> wbuf = weight_buffer(s, q, static_cast<std::size_t>(out_dim) * (in_dim / 2));
    id<MTLBuffer> sbuf = scales_buffer(s, scales, out_dim, in_dim, group);
    if (wbuf == nil || sbuf == nil) return false;
    return run_quantised(s.p_gemv_q4, wbuf, sbuf, x, y, out_dim, in_dim, 1, group, out_dim, false);
}

bool gemv_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int group) {
    State& s = st();
    if (!ready()) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    id<MTLBuffer> wbuf = weight_buffer(s, q, static_cast<std::size_t>(out_dim) * in_dim);
    id<MTLBuffer> sbuf = scales_buffer(s, scales, out_dim, in_dim, group);
    if (wbuf == nil || sbuf == nil) return false;
    return run_quantised(s.p_gemv_q8, wbuf, sbuf, x, y, out_dim, in_dim, 1, group, out_dim, false);
}

bool gemv_f32(const float* w, const float* x, float* y, int out_dim, int in_dim) {
    if (!ready()) return false;
    return run_f32(st().p_gemv_f32, w, x, y, out_dim, in_dim);
}

bool gemm_q4(const std::uint8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int tokens, int group, int ldy) {
    State& s = st();
    if (!ready() || tokens < 1) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    id<MTLBuffer> wbuf = weight_buffer(s, q, static_cast<std::size_t>(out_dim) * (in_dim / 2));
    id<MTLBuffer> sbuf = scales_buffer(s, scales, out_dim, in_dim, group);
    if (wbuf == nil || sbuf == nil) return false;
    return run_quantised(s.p_gemm_q4, wbuf, sbuf, x, y, out_dim, in_dim, tokens, group, ldy, true);
}

bool gemm_q8(const std::int8_t* q, const std::uint16_t* scales, const float* x, float* y, int out_dim,
             int in_dim, int tokens, int group, int ldy) {
    State& s = st();
    if (!ready() || tokens < 1) return false;
    std::lock_guard<std::mutex> lock(s.mu);
    id<MTLBuffer> wbuf = weight_buffer(s, q, static_cast<std::size_t>(out_dim) * in_dim);
    id<MTLBuffer> sbuf = scales_buffer(s, scales, out_dim, in_dim, group);
    if (wbuf == nil || sbuf == nil) return false;
    return run_quantised(s.p_gemm_q8, wbuf, sbuf, x, y, out_dim, in_dim, tokens, group, ldy, true);
}

void forget(const void* begin, std::size_t bytes) {
    State& s = st();
    std::lock_guard<std::mutex> lock(s.mu);
    for (auto it = s.weights.begin(); it != s.weights.end();) {
        if (gpu_cache::overlaps(it->first, it->second.bytes, begin, bytes)) {
            [it->second.buffer release];
            it = s.weights.erase(it);
        } else {
            ++it;
        }
    }
}

}  // namespace vic::ax::metal
