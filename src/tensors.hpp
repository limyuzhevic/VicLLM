// A checkpoint seen as a flat list of named tensors.
//
// Safetensors, GGUF and PyTorch all differ only in how they spell names and
// where the numbers live; the converter wants (name, shape, floats) and does
// its own quantisation, so every format plugs in behind this interface.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vic {

struct SourceTensor {
    std::string name;                  // name as the checkpoint spells it
    std::vector<std::uint32_t> shape;  // HF order: rows first
};

class TensorSource {
 public:
    virtual ~TensorSource() = default;
    virtual const std::vector<SourceTensor>& tensors() const = 0;
    virtual std::vector<float> get_f32(std::size_t index) const = 0;
    virtual std::string format() const = 0;
};

// PyTorch checkpoints: a ZIP holding a pickle that describes the tensors plus
// one entry of raw bytes per storage. Also covers .bin and .pth.
std::unique_ptr<TensorSource> open_torch_source(const std::vector<std::string>& files);

// Raw DEFLATE (RFC 1951), as stored inside those ZIP entries.
std::vector<std::uint8_t> inflate_raw(const std::uint8_t* src, std::size_t size, std::size_t expected_size);

}  // namespace vic
