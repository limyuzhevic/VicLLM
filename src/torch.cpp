#include "tensors.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <unordered_map>

#include "plat.hpp"
#include "vic.hpp"

namespace vic {
namespace {

// ------------------------------------------------------------------ inflate

class BitReader {
 public:
    BitReader(const std::uint8_t* data, std::size_t size) : data_(data), size_(size) {}

    std::uint32_t bits(int count) {
        while (have_ < count) {
            if (pos_ >= size_) throw CorruptModelError("deflate stream ends early");
            buffer_ |= std::uint64_t(data_[pos_++]) << have_;
            have_ += 8;
        }
        const std::uint32_t value = static_cast<std::uint32_t>(buffer_ & ((1ull << count) - 1));
        buffer_ >>= count;
        have_ -= count;
        return value;
    }
    void align() {
        buffer_ = 0;
        have_ = 0;
    }
    const std::uint8_t* cursor() const { return data_ + pos_; }
    std::size_t remaining() const { return size_ - pos_; }
    void skip(std::size_t n) { pos_ += n; }

 private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t pos_ = 0;
    std::uint64_t buffer_ = 0;
    int have_ = 0;
};

// Canonical Huffman table: counts per length plus the symbols in code order.
struct Huffman {
    std::uint16_t counts[16] = {0};
    std::vector<std::uint16_t> symbols;

    void build(const std::uint8_t* lengths, std::size_t n) {
        for (int i = 0; i < 16; ++i) counts[i] = 0;
        for (std::size_t i = 0; i < n; ++i) counts[lengths[i]]++;
        counts[0] = 0;
        std::uint16_t offsets[16] = {0};
        for (int len = 1; len < 16; ++len) offsets[len] = static_cast<std::uint16_t>(offsets[len - 1] + counts[len - 1]);
        symbols.assign(n, 0);
        for (std::size_t i = 0; i < n; ++i) {
            if (lengths[i] != 0) symbols[offsets[lengths[i]]++] = static_cast<std::uint16_t>(i);
        }
    }

    int decode(BitReader& br) const {
        int code = 0, first = 0, index = 0;
        for (int len = 1; len < 16; ++len) {
            code |= static_cast<int>(br.bits(1));
            const int count = counts[len];
            if (code - first < count) return symbols[static_cast<std::size_t>(index + (code - first))];
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        throw CorruptModelError("deflate stream has an invalid Huffman code");
    }
};

constexpr std::uint16_t kLenBase[29] = {3,  4,  5,  6,  7,  8,  9,  10, 11,  13,  15,  17,  19,  23, 27,
                                        31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
constexpr std::uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2,
                                        2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
constexpr std::uint16_t kDistBase[30] = {1,    2,    3,    4,    5,    7,     9,     13,    17,  25,
                                         33,   49,   65,   97,   129,  193,   257,   385,   513, 769,
                                         1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
constexpr std::uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2,  3,  3,  4,  4,  5,  5,  6,
                                         6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

void inflate_block_data(BitReader& br, const Huffman& lit, const Huffman& dist, std::vector<std::uint8_t>* out) {
    for (;;) {
        const int symbol = lit.decode(br);
        if (symbol < 256) {
            out->push_back(static_cast<std::uint8_t>(symbol));
            continue;
        }
        if (symbol == 256) return;
        const int len_index = symbol - 257;
        if (len_index < 0 || len_index >= 29) throw CorruptModelError("deflate stream has a bad length symbol");
        const std::size_t length = kLenBase[len_index] + br.bits(kLenExtra[len_index]);
        const int dist_symbol = dist.decode(br);
        if (dist_symbol < 0 || dist_symbol >= 30) throw CorruptModelError("deflate stream has a bad distance symbol");
        const std::size_t distance = kDistBase[dist_symbol] + br.bits(kDistExtra[dist_symbol]);
        if (distance > out->size()) throw CorruptModelError("deflate stream reaches before its own output");
        const std::size_t start = out->size() - distance;
        for (std::size_t i = 0; i < length; ++i) out->push_back((*out)[start + i]);
    }
}

}  // namespace

std::vector<std::uint8_t> inflate_raw(const std::uint8_t* src, std::size_t size, std::size_t expected_size) {
    BitReader br(src, size);
    std::vector<std::uint8_t> out;
    out.reserve(expected_size != 0 ? expected_size : size * 4);
    for (;;) {
        const std::uint32_t final_block = br.bits(1);
        const std::uint32_t type = br.bits(2);
        if (type == 0) {
            br.align();
            if (br.remaining() < 4) throw CorruptModelError("deflate stored block is truncated");
            const std::uint8_t* p = br.cursor();
            const std::size_t len = std::size_t(p[0]) | (std::size_t(p[1]) << 8);
            const std::size_t nlen = std::size_t(p[2]) | (std::size_t(p[3]) << 8);
            if ((len ^ 0xFFFF) != nlen) throw CorruptModelError("deflate stored block has a bad length");
            br.skip(4);
            if (br.remaining() < len) throw CorruptModelError("deflate stored block is truncated");
            const std::uint8_t* data = br.cursor();
            out.insert(out.end(), data, data + len);
            br.skip(len);
        } else if (type == 1) {
            std::uint8_t lit_lengths[288];
            for (int i = 0; i < 144; ++i) lit_lengths[i] = 8;
            for (int i = 144; i < 256; ++i) lit_lengths[i] = 9;
            for (int i = 256; i < 280; ++i) lit_lengths[i] = 7;
            for (int i = 280; i < 288; ++i) lit_lengths[i] = 8;
            std::uint8_t dist_lengths[30];
            for (int i = 0; i < 30; ++i) dist_lengths[i] = 5;
            Huffman lit, dist;
            lit.build(lit_lengths, 288);
            dist.build(dist_lengths, 30);
            inflate_block_data(br, lit, dist, &out);
        } else if (type == 2) {
            const int hlit = static_cast<int>(br.bits(5)) + 257;
            const int hdist = static_cast<int>(br.bits(5)) + 1;
            const int hclen = static_cast<int>(br.bits(4)) + 4;
            static const int kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            std::uint8_t code_lengths[19] = {0};
            for (int i = 0; i < hclen; ++i) code_lengths[kOrder[i]] = static_cast<std::uint8_t>(br.bits(3));
            Huffman code;
            code.build(code_lengths, 19);

            std::uint8_t lengths[320] = {0};
            int index = 0;
            while (index < hlit + hdist) {
                const int symbol = code.decode(br);
                if (symbol < 16) {
                    lengths[index++] = static_cast<std::uint8_t>(symbol);
                } else if (symbol == 16) {
                    if (index == 0) throw CorruptModelError("deflate stream repeats a length that is not set");
                    const std::uint8_t previous = lengths[index - 1];
                    const int repeat = 3 + static_cast<int>(br.bits(2));
                    for (int i = 0; i < repeat && index < hlit + hdist; ++i) lengths[index++] = previous;
                } else if (symbol == 17) {
                    const int repeat = 3 + static_cast<int>(br.bits(3));
                    for (int i = 0; i < repeat && index < hlit + hdist; ++i) lengths[index++] = 0;
                } else {
                    const int repeat = 11 + static_cast<int>(br.bits(7));
                    for (int i = 0; i < repeat && index < hlit + hdist; ++i) lengths[index++] = 0;
                }
            }
            Huffman lit, dist;
            lit.build(lengths, static_cast<std::size_t>(hlit));
            dist.build(lengths + hlit, static_cast<std::size_t>(hdist));
            inflate_block_data(br, lit, dist, &out);
        } else {
            throw CorruptModelError("deflate stream uses an invalid block type");
        }
        if (final_block != 0) break;
    }
    if (expected_size != 0 && out.size() != expected_size) {
        throw CorruptModelError("deflate stream unpacked to " + std::to_string(out.size()) + " bytes, expected " +
                                std::to_string(expected_size));
    }
    return out;
}

namespace {

// ---------------------------------------------------------------------- zip

std::uint16_t read_u16(const std::uint8_t* p) { return static_cast<std::uint16_t>(p[0] | (p[1] << 8)); }
std::uint32_t read_u32(const std::uint8_t* p) {
    return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) | (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
}
std::uint64_t read_u64(const std::uint8_t* p) {
    return std::uint64_t(read_u32(p)) | (std::uint64_t(read_u32(p + 4)) << 32);
}

struct ZipEntry {
    std::string name;
    std::uint16_t method = 0;
    std::uint64_t compressed = 0;
    std::uint64_t uncompressed = 0;
    std::uint64_t header_offset = 0;
};

class ZipArchive {
 public:
    explicit ZipArchive(const std::string& path) : path_(path) {
        fd_ = plat::open_read(path.c_str());
        if (fd_ < 0) throw VicError("cannot open '" + path + "': " + std::strerror(errno));
        std::uint64_t file_bytes = 0;
        if (!plat::fd_size(fd_, &file_bytes)) throw VicError("cannot stat '" + path + "'");
        size_ = static_cast<std::size_t>(file_bytes);
        plat::Mapping mapping;
        if (!plat::map_read_only(fd_, size_, &mapping)) throw VicError("cannot map '" + path + "'");
        map_ = mapping.data;
        map_handle_ = mapping.handle;
        if (size_ < 22) throw VicError("'" + path + "' is too small to be a PyTorch checkpoint");
        parse();
    }

    ~ZipArchive() {
        if (map_ != nullptr) {
            plat::Mapping mapping{map_, size_, map_handle_};
            plat::unmap(mapping);
        }
        plat::close_fd(fd_);
    }
    ZipArchive(const ZipArchive&) = delete;
    ZipArchive& operator=(const ZipArchive&) = delete;

    const std::vector<ZipEntry>& entries() const { return entries_; }

    std::vector<std::uint8_t> read(const ZipEntry& entry) const {
        // The local header repeats the name and carries its own extra field, so
        // the data offset has to be recomputed here.
        if (entry.header_offset + 30 > size_) throw CorruptModelError("zip entry '" + entry.name + "' is out of range");
        const std::uint8_t* local = map_ + entry.header_offset;
        if (read_u32(local) != 0x04034b50u) throw CorruptModelError("zip entry '" + entry.name + "' has a bad header");
        const std::size_t name_len = read_u16(local + 26);
        const std::size_t extra_len = read_u16(local + 28);
        const std::size_t begin = entry.header_offset + 30 + name_len + extra_len;
        if (begin + entry.compressed > size_) throw CorruptModelError("zip entry '" + entry.name + "' is truncated");
        if (entry.method == 0) {
            return std::vector<std::uint8_t>(map_ + begin, map_ + begin + entry.compressed);
        }
        if (entry.method == 8) {
            return inflate_raw(map_ + begin, static_cast<std::size_t>(entry.compressed),
                               static_cast<std::size_t>(entry.uncompressed));
        }
        throw UnsupportedModelError("zip entry '" + entry.name + "' uses compression method " +
                                    std::to_string(entry.method) + " (only stored and deflate are supported)");
    }

 private:
    void parse() {
        // The end-of-central-directory record sits in the last 64 KiB.
        const std::size_t window = std::min<std::size_t>(size_, 0x10000 + 22);
        std::size_t eocd = std::string::npos;
        for (std::size_t i = size_ - window; i + 4 <= size_; ++i) {
            if (read_u32(map_ + i) == 0x06054b50u) {
                eocd = i;
                break;
            }
        }
        if (eocd == std::string::npos) throw VicError("'" + path_ + "' is not a zip archive (no central directory)");
        const std::uint8_t* rec = map_ + eocd;
        std::uint64_t count = read_u16(rec + 10);
        std::uint64_t directory_offset = read_u32(rec + 16);
        std::uint64_t directory_size = read_u32(rec + 12);

        // Zip64: the real numbers live in a separate record when the 32-bit
        // fields are saturated.
        if (count == 0xFFFF || directory_offset == 0xFFFFFFFFu || directory_size == 0xFFFFFFFFu) {
            for (std::size_t i = eocd; i + 20 <= size_; --i) {
                if (read_u32(map_ + i) == 0x07064b50u) {
                    const std::uint64_t z64 = read_u64(map_ + i + 8);
                    if (z64 + 56 > size_) break;
                    const std::uint8_t* z = map_ + z64;
                    if (read_u32(z) != 0x06064b50u) break;
                    count = read_u64(z + 32);
                    directory_size = read_u64(z + 40);
                    directory_offset = read_u64(z + 48);
                    break;
                }
                if (i == 0) break;
            }
        }
        if (directory_offset + directory_size > size_) throw CorruptModelError("zip central directory is out of range");

        std::size_t pos = static_cast<std::size_t>(directory_offset);
        for (std::uint64_t i = 0; i < count; ++i) {
            if (pos + 46 > size_) throw CorruptModelError("zip central directory is truncated");
            const std::uint8_t* h = map_ + pos;
            if (read_u32(h) != 0x02014b50u) throw CorruptModelError("zip central directory entry is malformed");
            ZipEntry entry;
            entry.method = read_u16(h + 10);
            entry.compressed = read_u32(h + 20);
            entry.uncompressed = read_u32(h + 24);
            const std::size_t name_len = read_u16(h + 28);
            const std::size_t extra_len = read_u16(h + 30);
            const std::size_t comment_len = read_u16(h + 32);
            entry.header_offset = read_u32(h + 42);
            entry.name.assign(reinterpret_cast<const char*>(h + 46), name_len);

            // Zip64 extended information: only the fields that saturated are
            // present, in this fixed order.
            std::size_t extra = pos + 46 + name_len;
            const std::size_t extra_end = extra + extra_len;
            while (extra + 4 <= extra_end) {
                const std::uint16_t id = read_u16(map_ + extra);
                const std::uint16_t len = read_u16(map_ + extra + 2);
                if (id == 0x0001) {
                    std::size_t p = extra + 4;
                    if (entry.uncompressed == 0xFFFFFFFFu && p + 8 <= extra + 4 + len) {
                        entry.uncompressed = read_u64(map_ + p);
                        p += 8;
                    }
                    if (entry.compressed == 0xFFFFFFFFu && p + 8 <= extra + 4 + len) {
                        entry.compressed = read_u64(map_ + p);
                        p += 8;
                    }
                    if (entry.header_offset == 0xFFFFFFFFu && p + 8 <= extra + 4 + len) {
                        entry.header_offset = read_u64(map_ + p);
                    }
                }
                extra += 4 + len;
            }
            entries_.push_back(std::move(entry));
            pos += 46 + name_len + extra_len + comment_len;
        }
    }

    std::string path_;
    int fd_ = -1;
    const std::uint8_t* map_ = nullptr;
    void* map_handle_ = nullptr;
    std::size_t size_ = 0;
    std::vector<ZipEntry> entries_;
};

// ------------------------------------------------------------------- pickle
//
// Only what a state_dict needs: a dict of names to tensors, where every tensor
// is a `_rebuild_tensor_v2` call over a storage picked out by a persistent id.

struct PValue {
    enum class Kind { None, Bool, Int, Float, Str, Bytes, List, Tuple, Dict, Global, Tensor } kind = Kind::None;
    bool b = false;
    std::int64_t i = 0;
    double f = 0.0;
    std::string s;  // string, bytes, or "module\nname" for a global
    std::vector<PValue> items;                 // list / tuple
    std::vector<std::pair<PValue, PValue>> kv;  // dict
    // Tensor payload.
    std::string storage_key;
    std::string dtype;
    std::int64_t storage_offset = 0;
    std::vector<std::int64_t> sizes;
    std::vector<std::int64_t> strides;

    static PValue empty_container(Kind kind) {
        PValue v;
        v.kind = kind;
        return v;
    }
};

class PickleReader {
 public:
    explicit PickleReader(std::vector<std::uint8_t> data) : data_(std::move(data)) {}

    PValue read() {
        PValue result;
        bool done = false;
        while (pos_ < data_.size() && !done) {
            const std::uint8_t op = data_[pos_++];
            switch (op) {
                case 0x80:  // PROTO
                    pos_ += 1;
                    break;
                case 0x95:  // FRAME
                    pos_ += 8;
                    break;
                case 0x2E:  // STOP
                    result = stack_.empty() ? PValue() : stack_.back();
                    done = true;
                    break;
                case 0x28:  // MARK
                    marks_.push_back(stack_.size());
                    break;
                case 0x30:  // POP
                    if (!stack_.empty()) stack_.pop_back();
                    break;
                case 0x31:  // DUP
                    if (!stack_.empty()) stack_.push_back(stack_.back());
                    break;
                case 0x4E:  // NONE
                    stack_.push_back(PValue());
                    break;
                case 0x88: {  // NEWTRUE
                    PValue v;
                    v.kind = PValue::Kind::Bool;
                    v.b = true;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x89: {  // NEWFALSE
                    PValue v;
                    v.kind = PValue::Kind::Bool;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x4B: {  // BININT1
                    PValue v;
                    v.kind = PValue::Kind::Int;
                    v.i = data_.at(pos_++);
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x4D: {  // BININT2
                    PValue v;
                    v.kind = PValue::Kind::Int;
                    v.i = static_cast<std::int64_t>(read_u16(data_.data() + pos_));
                    pos_ += 2;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x4A: {  // BININT
                    PValue v;
                    v.kind = PValue::Kind::Int;
                    v.i = static_cast<std::int32_t>(read_u32(data_.data() + pos_));
                    pos_ += 4;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x47: {  // BINFLOAT (big-endian)
                    const std::uint8_t* p = data_.data() + pos_;
                    std::uint64_t bits = 0;
                    for (int k = 0; k < 8; ++k) bits = (bits << 8) | p[k];
                    pos_ += 8;
                    PValue v;
                    v.kind = PValue::Kind::Float;
                    std::memcpy(&v.f, &bits, 8);
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x8C: {  // SHORT_BINUNICODE
                    const std::size_t n = data_.at(pos_++);
                    stack_.push_back(string_value(n));
                    break;
                }
                case 0x8D: {  // BINUNICODE8
                    const std::uint64_t n = read_u64(data_.data() + pos_);
                    pos_ += 8;
                    stack_.push_back(string_value(static_cast<std::size_t>(n)));
                    break;
                }
                case 0x58: {  // BINUNICODE
                    const std::size_t n = read_u32(data_.data() + pos_);
                    pos_ += 4;
                    stack_.push_back(string_value(n));
                    break;
                }
                case 0x43: {  // SHORT_BINBYTES
                    const std::size_t n = data_.at(pos_++);
                    stack_.push_back(bytes_value(n));
                    break;
                }
                case 0x42: {  // BINBYTES
                    const std::size_t n = read_u32(data_.data() + pos_);
                    pos_ += 4;
                    stack_.push_back(bytes_value(n));
                    break;
                }
                case 0x63: {  // GLOBAL "module\nname"
                    PValue v;
                    v.kind = PValue::Kind::Global;
                    v.s = read_line();
                    pos_++;  // the newline
                    v.s += "\n" + read_line();
                    pos_++;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x93: {  // STACK_GLOBAL
                    const PValue name = pop();
                    const PValue module = pop();
                    PValue v;
                    v.kind = PValue::Kind::Global;
                    v.s = module.s + "\n" + name.s;
                    stack_.push_back(std::move(v));
                    break;
                }
                case 0x29:  // EMPTY_TUPLE
                    stack_.push_back(PValue::empty_container(PValue::Kind::Tuple));
                    break;
                case 0x7D:  // EMPTY_DICT
                    stack_.push_back(PValue::empty_container(PValue::Kind::Dict));
                    break;
                case 0x5D:  // EMPTY_LIST
                    stack_.push_back(PValue::empty_container(PValue::Kind::List));
                    break;
                case 0x74:  // TUPLE
                    stack_.push_back(take_marked(PValue::Kind::Tuple));
                    break;
                case 0x85:  // TUPLE1
                    stack_.push_back(pack(1, PValue::Kind::Tuple));
                    break;
                case 0x86:  // TUPLE2
                    stack_.push_back(pack(2, PValue::Kind::Tuple));
                    break;
                case 0x87:  // TUPLE3
                    stack_.push_back(pack(3, PValue::Kind::Tuple));
                    break;
                case 0x6C:  // LIST
                    stack_.push_back(take_marked(PValue::Kind::List));
                    break;
                case 0x64:  // DICT
                    stack_.push_back(take_marked(PValue::Kind::Dict));
                    break;
                case 0x61:  // APPEND
                    append_to_last(pop());
                    break;
                case 0x65:  // APPENDS
                    append_marked();
                    break;
                case 0x73: {  // SETITEM
                    const PValue value = pop();
                    const PValue key = pop();
                    set_item(key, value);
                    break;
                }
                case 0x75:  // SETITEMS
                    set_items_marked();
                    break;
                case 0x71:  // BINPUT
                    memo_[data_.at(pos_++)] = stack_.empty() ? PValue() : stack_.back();
                    break;
                case 0x72: {  // BINGET
                    const std::uint8_t id = data_.at(pos_++);
                    const auto it = memo_.find(id);
                    stack_.push_back(it == memo_.end() ? PValue() : it->second);
                    break;
                }
                case 0x94:  // MEMOIZE
                    memo_[next_memo_++] = stack_.empty() ? PValue() : stack_.back();
                    break;
                case 0x70: {  // PUT
                    const int id = std::stoi(read_line());
                    pos_++;
                    memo_[static_cast<std::uint8_t>(id)] = stack_.empty() ? PValue() : stack_.back();
                    break;
                }
                case 0x67: {  // GET
                    const int id = std::stoi(read_line());
                    pos_++;
                    const auto it = memo_.find(static_cast<std::uint8_t>(id));
                    stack_.push_back(it == memo_.end() ? PValue() : it->second);
                    break;
                }
                case 0x51: {  // BINPERSID
                    const PValue pid = pop();
                    stack_.push_back(storage_from_pid(pid));
                    break;
                }
                case 0x52: {  // REDUCE
                    const PValue args = pop();
                    const PValue callable = pop();
                    stack_.push_back(reduce(callable, args));
                    break;
                }
                case 0x62: {  // BUILD
                    pop();  // state is not needed for a state_dict
                    break;
                }
                case 0x81:  // NEWOBJ
                    [[fallthrough]];
                case 0x92: {  // NEWOBJ_EX
                    pop();
                    pop();
                    stack_.push_back(PValue());
                    break;
                }
                case 0x90:  // ADDITEMS
                    pop();
                    break;
                case 0x8F:  // EMPTY_SET
                    stack_.push_back(PValue::empty_container(PValue::Kind::List));
                    break;
                case 0x91:  // FROZENSET
                    stack_.push_back(take_marked(PValue::Kind::List));
                    break;
                default:
                    throw UnsupportedModelError("this PyTorch pickle uses an opcode VicLLM does not read (0x" +
                                                hex_byte(op) + " at byte " + std::to_string(pos_ - 1) + ")");
            }
        }
        return result;
    }

 private:
    static std::string hex_byte(std::uint8_t v) {
        const char* digits = "0123456789abcdef";
        return std::string{digits[v >> 4], digits[v & 0xF]};
    }

    PValue pop() {
        if (stack_.empty()) throw CorruptModelError("pickle stack underflow");
        PValue v = std::move(stack_.back());
        stack_.pop_back();
        return v;
    }

    std::string read_line() {
        std::string out;
        while (pos_ < data_.size() && data_[pos_] != '\n') out.push_back(static_cast<char>(data_[pos_++]));
        return out;
    }

    PValue string_value(std::size_t n) {
        if (pos_ + n > data_.size()) throw CorruptModelError("pickle string runs past the end of the file");
        PValue v;
        v.kind = PValue::Kind::Str;
        v.s.assign(reinterpret_cast<const char*>(data_.data() + pos_), n);
        pos_ += n;
        return v;
    }

    PValue bytes_value(std::size_t n) {
        if (pos_ + n > data_.size()) throw CorruptModelError("pickle bytes run past the end of the file");
        PValue v;
        v.kind = PValue::Kind::Bytes;
        v.s.assign(reinterpret_cast<const char*>(data_.data() + pos_), n);
        pos_ += n;
        return v;
    }

    PValue take_marked(PValue::Kind kind) {
        if (marks_.empty()) throw CorruptModelError("pickle MARK is missing");
        const std::size_t start = marks_.back();
        marks_.pop_back();
        PValue v;
        v.kind = kind;
        v.items.assign(std::make_move_iterator(stack_.begin() + static_cast<std::ptrdiff_t>(start)),
                       std::make_move_iterator(stack_.end()));
        stack_.erase(stack_.begin() + static_cast<std::ptrdiff_t>(start), stack_.end());
        return v;
    }

    PValue pack(int count, PValue::Kind kind) {
        PValue v;
        v.kind = kind;
        const std::size_t start = stack_.size() >= static_cast<std::size_t>(count) ? stack_.size() - count : 0;
        v.items.assign(std::make_move_iterator(stack_.begin() + static_cast<std::ptrdiff_t>(start)),
                       std::make_move_iterator(stack_.end()));
        stack_.erase(stack_.begin() + static_cast<std::ptrdiff_t>(start), stack_.end());
        return v;
    }

    void append_to_last(const PValue& value) {
        if (stack_.empty()) throw CorruptModelError("pickle APPEND without a list");
        stack_.back().items.push_back(value);
    }

    void append_marked() {
        if (marks_.empty() || marks_.back() == 0) throw CorruptModelError("pickle APPENDS without a list");
        const std::size_t start = marks_.back();
        marks_.pop_back();
        PValue list = std::move(stack_[start - 1]);
        for (std::size_t i = start; i < stack_.size(); ++i) list.items.push_back(std::move(stack_[i]));
        stack_.erase(stack_.begin() + static_cast<std::ptrdiff_t>(start - 1), stack_.end());
        stack_.push_back(std::move(list));
    }

    void set_item(const PValue& key, const PValue& value) {
        if (stack_.empty()) throw CorruptModelError("pickle SETITEM without a dict");
        stack_.back().kv.emplace_back(key, value);
    }

    void set_items_marked() {
        if (marks_.empty() || marks_.back() == 0) throw CorruptModelError("pickle SETITEMS without a dict");
        const std::size_t start = marks_.back();
        marks_.pop_back();
        PValue dict = std::move(stack_[start - 1]);
        for (std::size_t i = start; i + 1 < stack_.size(); i += 2) {
            dict.kv.emplace_back(stack_[i], stack_[i + 1]);
        }
        stack_.erase(stack_.begin() + static_cast<std::ptrdiff_t>(start - 1), stack_.end());
        stack_.push_back(std::move(dict));
    }

    static PValue storage_from_pid(const PValue& pid) {
        // ('storage', StorageType, key, location, numel)
        PValue storage;
        if (pid.kind == PValue::Kind::Tuple && pid.items.size() >= 3) {
            storage.kind = PValue::Kind::Tensor;
            if (pid.items[2].kind == PValue::Kind::Str) storage.storage_key = pid.items[2].s;
            if (pid.items[1].kind == PValue::Kind::Global) {
                const std::string& g = pid.items[1].s;
                const std::size_t nl = g.find('\n');
                storage.dtype = nl == std::string::npos ? g : g.substr(nl + 1);
            }
        }
        return storage;
    }

    static PValue reduce(const PValue& callable, const PValue& args) {
        PValue out;
        const std::string name = callable.kind == PValue::Kind::Global ? callable.s : std::string();
        const bool is_tensor = name.find("_rebuild_tensor") != std::string::npos;
        if (!is_tensor) {
            // OrderedDict() and friends: an empty container to fill with SETITEMS.
            if (name.find("OrderedDict") != std::string::npos) out.kind = PValue::Kind::Dict;
            return out;
        }
        out.kind = PValue::Kind::Tensor;
        if (args.kind != PValue::Kind::Tuple || args.items.size() < 4) {
            throw CorruptModelError("_rebuild_tensor_v2 was called with too few arguments");
        }
        out.storage_key = args.items[0].storage_key;
        out.dtype = args.items[0].dtype;
        if (args.items[1].kind == PValue::Kind::Int) out.storage_offset = args.items[1].i;
        for (const PValue& v : args.items[2].items) out.sizes.push_back(v.i);
        for (const PValue& v : args.items[3].items) out.strides.push_back(v.i);
        return out;
    }

    std::vector<std::uint8_t> data_;
    std::size_t pos_ = 0;
    std::vector<PValue> stack_;
    std::vector<std::size_t> marks_;
    std::map<std::uint8_t, PValue> memo_;
    std::uint8_t next_memo_ = 0;
};

}  // namespace

namespace {

// torch saves a state_dict as a zip whose pickle names each tensor and whose
// entries hold one raw storage per tensor.
class TorchSource : public TensorSource {
 public:
    explicit TorchSource(const std::vector<std::string>& files) {
        for (const std::string& file : files) {
            archives_.push_back(std::make_unique<ZipArchive>(file));
            const ZipArchive& zip = *archives_.back();
            const ZipEntry* pickle_entry = nullptr;
            for (const ZipEntry& entry : zip.entries()) {
                if (entry.name.size() >= 4 && entry.name.compare(entry.name.size() - 4, 4, ".pkl") == 0) {
                    pickle_entry = &entry;
                    break;
                }
            }
            if (pickle_entry == nullptr) {
                throw VicError("'" + file + "' is not a PyTorch checkpoint (no pickle inside the archive)");
            }
            PickleReader reader(zip.read(*pickle_entry));
            const PValue state = reader.read();
            if (state.kind != PValue::Kind::Dict) {
                throw VicError("'" + file + "' does not hold a state_dict (the pickle is not a dict)");
            }
            const std::size_t archive_index = archives_.size() - 1;
            for (const auto& kv : state.kv) {
                if (kv.first.kind != PValue::Kind::Str) continue;
                if (kv.second.kind != PValue::Kind::Tensor) continue;  // ints, buffers, optimiser state
                if (kv.second.storage_key.empty()) continue;
                SourceTensor t;
                t.name = kv.first.s;
                for (const std::int64_t d : kv.second.sizes) {
                    if (d < 0 || d > 0xFFFFFFFFll) {
                        throw CorruptModelError("tensor '" + t.name + "' has a bad dimension");
                    }
                    t.shape.push_back(static_cast<std::uint32_t>(d));
                }
                tensors_.push_back(std::move(t));
                where_.push_back(Stored{archive_index, kv.second});
            }
        }
    }

    const std::vector<SourceTensor>& tensors() const override { return tensors_; }
    std::string format() const override { return "pytorch"; }

    std::vector<float> get_f32(std::size_t index) const override {
        const Stored& stored = where_.at(index);
        const ZipArchive& zip = *archives_.at(stored.archive);
        const std::string suffix = "/data/" + stored.tensor.storage_key;
        const ZipEntry* data = nullptr;
        for (const ZipEntry& entry : zip.entries()) {
            if (entry.name.size() >= suffix.size() &&
                entry.name.compare(entry.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
                data = &entry;
                break;
            }
        }
        if (data == nullptr) {
            throw CorruptModelError("storage '" + stored.tensor.storage_key +
                                    "' is missing from the PyTorch archive");
        }
        const std::vector<std::uint8_t> raw = zip.read(*data);
        const std::size_t width = dtype_width(stored.tensor.dtype);
        std::size_t count = 1;
        for (const auto dim : tensors_.at(index).shape) count *= dim;
        std::vector<float> out(count);
        // Strides are in elements. Rows are contiguous in the common case, but
        // gathering through them also handles transposed views.
        std::vector<std::int64_t> cursor(stored.tensor.sizes.size(), 0);
        for (std::size_t flat = 0; flat < count; ++flat) {
            std::int64_t at = stored.tensor.storage_offset;
            for (std::size_t d = 0; d < cursor.size(); ++d) at += cursor[d] * stored.tensor.strides[d];
            out[flat] = read_element(raw, static_cast<std::size_t>(at), stored.tensor.dtype, width);
            for (std::size_t d = cursor.size(); d-- > 0;) {
                if (++cursor[d] < stored.tensor.sizes[d]) break;
                cursor[d] = 0;
            }
        }
        return out;
    }

 private:
    struct Stored {
        std::size_t archive = 0;
        PValue tensor;
    };

    static std::size_t dtype_width(const std::string& dtype) {
        if (dtype == "HalfStorage" || dtype == "BFloat16Storage") return 2;
        if (dtype == "FloatStorage") return 4;
        if (dtype == "DoubleStorage" || dtype == "LongStorage") return 8;
        if (dtype == "IntStorage") return 4;
        if (dtype == "ShortStorage") return 2;
        if (dtype == "CharStorage" || dtype == "ByteStorage" || dtype == "BoolStorage") return 1;
        throw UnsupportedModelError("PyTorch storage type '" + dtype + "' is not supported");
    }

    static float read_element(const std::vector<std::uint8_t>& raw, std::size_t at, const std::string& dtype,
                              std::size_t width) {
        const std::size_t offset = at * width;
        if (offset + width > raw.size()) throw CorruptModelError("a PyTorch tensor reads past its storage");
        const std::uint8_t* p = raw.data() + offset;
        if (dtype == "FloatStorage") {
            float v = 0.0f;
            std::memcpy(&v, p, 4);
            return v;
        }
        if (dtype == "HalfStorage") {
            std::uint16_t h = 0;
            std::memcpy(&h, p, 2);
            return half_to_float(h);
        }
        if (dtype == "BFloat16Storage") {
            std::uint16_t h = 0;
            std::memcpy(&h, p, 2);
            const std::uint32_t bits = std::uint32_t(h) << 16;
            float v = 0.0f;
            std::memcpy(&v, &bits, 4);
            return v;
        }
        if (dtype == "DoubleStorage") {
            double v = 0.0;
            std::memcpy(&v, p, 8);
            return static_cast<float>(v);
        }
        if (dtype == "LongStorage") {
            std::int64_t v = 0;
            std::memcpy(&v, p, 8);
            return static_cast<float>(v);
        }
        if (dtype == "IntStorage") {
            std::int32_t v = 0;
            std::memcpy(&v, p, 4);
            return static_cast<float>(v);
        }
        if (dtype == "ShortStorage") {
            std::int16_t v = 0;
            std::memcpy(&v, p, 2);
            return static_cast<float>(v);
        }
        return static_cast<float>(*p);
    }

    std::vector<std::unique_ptr<ZipArchive>> archives_;
    std::vector<Stored> where_;
    std::vector<SourceTensor> tensors_;
};

}  // namespace

std::unique_ptr<TensorSource> open_torch_source(const std::vector<std::string>& files) {
    return std::make_unique<TorchSource>(files);
}

}  // namespace vic
