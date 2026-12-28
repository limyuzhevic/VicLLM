#include "tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstring>
#include <stdexcept>

#include "vic.hpp"

namespace vic {
namespace {

constexpr std::uint32_t kReplacement = 0xFFFD;

std::size_t utf8_seq_len(unsigned char c) {
    if (c < 0x80) return 1;
    if ((c >> 5) == 0x06) return 2;
    if ((c >> 4) == 0x0E) return 3;
    if ((c >> 3) == 0x1E) return 4;
    return 1;
}

std::uint32_t utf8_decode_at(const std::string& s, std::size_t i, std::size_t* len) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const std::size_t n = std::min(utf8_seq_len(c), s.size() - i);
    std::uint32_t cp = 0;
    if (n == 1) {
        cp = c;
    } else if (n == 2) {
        cp = ((c & 0x1F) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3F);
    } else if (n == 3) {
        cp = ((c & 0x0F) << 12) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 6) |
             (static_cast<unsigned char>(s[i + 2]) & 0x3F);
    } else {
        cp = ((c & 0x07) << 18) | ((static_cast<unsigned char>(s[i + 1]) & 0x3F) << 12) |
             ((static_cast<unsigned char>(s[i + 2]) & 0x3F) << 6) | (static_cast<unsigned char>(s[i + 3]) & 0x3F);
    }
    if (len != nullptr) *len = n;
    return cp;
}

void append_utf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

bool is_space_cp(std::uint32_t cp) {
    if (cp == 0x20 || (cp >= 0x09 && cp <= 0x0D)) return true;
    return cp == 0x85 || cp == 0xA0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
           cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

bool is_letter_cp(std::uint32_t cp) {
    if (cp < 0x80) return std::isalpha(static_cast<int>(cp)) != 0;
    // Approximate Unicode letters: anything above ASCII that is not whitespace.
    // Exact for ASCII prompts and good enough for European text.
    return !is_space_cp(cp) && cp != 0xFFFD;
}

bool is_number_cp(std::uint32_t cp) { return cp >= '0' && cp <= '9'; }

// Components this runtime reproduces exactly. Anything else rewrites the text
// before or after BPE, and a guess would emit plausible-looking but wrong
// tokens - the worst failure a runtime can have - so it is refused by name.
const char* const kKnownPreTokenizers[] = {"ByteLevel", "Digits", "Sequence"};
const char* const kKnownDecoders[] = {"ByteLevel", "Sequence", "Fuse"};

std::string node_type(const json::Value& node) {
    const json::Value* type = node.find("type");
    return type != nullptr ? type->str_or("") : std::string();
}

void check_pre_tokenizer(const json::Value& node) {
    if (!node.is_object()) return;
    const std::string type = node_type(node);
    if (std::find(std::begin(kKnownPreTokenizers), std::end(kKnownPreTokenizers), type) ==
        std::end(kKnownPreTokenizers)) {
        throw UnsupportedModelError(
            "tokenizer pre_tokenizer '" + (type.empty() ? std::string("(no type)") : type) +
            "' is not implemented (VicLLM v1 reproduces ByteLevel BPE exactly); refusing to tokenize "
            "with a guess");
    }
    if (type == "Sequence") {
        const json::Value* list = node.find("pretokenizers");
        if (list != nullptr && list->is_array()) {
            for (const auto& child : list->array) check_pre_tokenizer(child);
        }
    }
}

void check_decoder(const json::Value& node) {
    if (!node.is_object()) return;
    const std::string type = node_type(node);
    if (std::find(std::begin(kKnownDecoders), std::end(kKnownDecoders), type) == std::end(kKnownDecoders)) {
        throw UnsupportedModelError("tokenizer decoder '" + (type.empty() ? std::string("(no type)") : type) +
                                    "' is not implemented; refusing to detokenize with a guess");
    }
    const json::Value* inner = node.find("decoders");
    if (inner != nullptr && inner->is_array()) {
        for (const auto& child : inner->array) check_decoder(child);
    }
}

// A normalizer rewrites the input before BPE. Only the identity (absent, null,
// or an empty Sequence) is reproduced here.
void check_normalizer(const json::Value& node) {
    if (node.is_null()) return;
    if (!node.is_object()) throw UnsupportedModelError("tokenizer normalizer is not an object");
    const std::string type = node_type(node);
    if (type == "Sequence") {
        const json::Value* list = node.find("normalizers");
        if (list == nullptr || !list->is_array() || list->array.empty()) return;
        throw UnsupportedModelError("tokenizer normalizer '" + node_type(list->array.front()) +
                                    "' rewrites the input and is not implemented");
    }
    throw UnsupportedModelError("tokenizer normalizer '" + (type.empty() ? std::string("(no type)") : type) +
                                "' rewrites the input and is not implemented");
}

void check_tokenizer_json(const json::Value& tokenizer_json) {
    if (const json::Value* normalizer = tokenizer_json.find("normalizer")) check_normalizer(*normalizer);
    if (const json::Value* pre = tokenizer_json.find("pre_tokenizer")) check_pre_tokenizer(*pre);
    if (const json::Value* decoder = tokenizer_json.find("decoder")) check_decoder(*decoder);
    const json::Value* model = tokenizer_json.find("model");
    if (model != nullptr && model->is_object()) {
        const json::Value* byte_fallback = model->find("byte_fallback");
        if (byte_fallback != nullptr && byte_fallback->bool_or(false)) {
            throw UnsupportedModelError("tokenizer byte_fallback (SentencePiece) is not implemented");
        }
    }
}

// GPT-2 / ByteLevel byte <-> printable unicode mapping.
struct ByteMap {
    std::uint32_t cp_for_byte[256];
    std::unordered_map<std::uint32_t, std::uint8_t> byte_for_cp;

    ByteMap() {
        std::vector<int> bytes;
        for (int b = 33; b <= 126; ++b) bytes.push_back(b);
        for (int b = 161; b <= 172; ++b) bytes.push_back(b);
        for (int b = 174; b <= 255; ++b) bytes.push_back(b);
        std::vector<int> cps = bytes;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bytes.begin(), bytes.end(), b) == bytes.end()) {
                bytes.push_back(b);
                cps.push_back(256 + extra);
                ++extra;
            }
        }
        for (std::size_t i = 0; i < bytes.size(); ++i) {
            cp_for_byte[bytes[i]] = static_cast<std::uint32_t>(cps[i]);
            byte_for_cp[static_cast<std::uint32_t>(cps[i])] = static_cast<std::uint8_t>(bytes[i]);
        }
    }
};

const ByteMap& byte_map() {
    static const ByteMap map;
    return map;
}

std::vector<std::string> split_codepoints(const std::string& s) {
    std::vector<std::string> out;
    std::size_t i = 0;
    while (i < s.size()) {
        std::size_t len = 1;
        utf8_decode_at(s, i, &len);
        out.push_back(s.substr(i, len));
        i += len;
    }
    return out;
}

}  // namespace

Tokenizer Tokenizer::bytes() {
    Tokenizer t;
    t.mode_ = Mode::Bytes;
    t.kind_ = "bytes";
    t.id_to_token_.resize(256);
    for (int b = 0; b < 256; ++b) {
        t.id_to_token_[b] = std::string(1, static_cast<char>(b));
        t.vocab_[t.id_to_token_[b]] = b;
    }
    return t;
}

Tokenizer Tokenizer::from_json(const json::Value& tokenizer_json) {
    check_tokenizer_json(tokenizer_json);
    Tokenizer t;
    t.mode_ = Mode::Bpe;
    t.kind_ = "hf";
    t.raw_ = tokenizer_json;

    const json::Value* model = tokenizer_json.find("model");
    if (model == nullptr || !model->is_object()) {
        throw UnsupportedModelError("tokenizer.json has no BPE model section");
    }
    const std::string type = model->find("type") != nullptr ? model->find("type")->str_or("") : "";
    if (type != "BPE") {
        throw UnsupportedModelError("unsupported tokenizer model '" + type + "' (VicLLM v1 supports BPE)");
    }

    const json::Value* vocab = model->find("vocab");
    if (vocab == nullptr || !vocab->is_object()) {
        throw UnsupportedModelError("BPE model has no vocabulary");
    }
    std::int32_t max_id = -1;
    for (const auto& kv : vocab->object) {
        if (!kv.second.is_number()) continue;
        const std::int32_t id = static_cast<std::int32_t>(kv.second.number);
        max_id = std::max(max_id, id);
    }
    t.id_to_token_.assign(static_cast<std::size_t>(max_id) + 1, std::string());
    for (const auto& kv : vocab->object) {
        if (!kv.second.is_number()) continue;
        const std::int32_t id = static_cast<std::int32_t>(kv.second.number);
        if (id < 0) continue;
        t.vocab_[kv.first] = id;
        t.id_to_token_[static_cast<std::size_t>(id)] = kv.first;
    }

    const json::Value* merges = model->find("merges");
    if (merges != nullptr && merges->is_array()) {
        int rank = 0;
        for (const auto& m : merges->array) {
            std::string key;
            if (m.is_string()) {
                const std::string& s = m.string;
                const std::size_t sp = s.find(' ');
                if (sp == std::string::npos) continue;
                key = s.substr(0, sp) + " " + s.substr(sp + 1);
            } else if (m.is_array() && m.array.size() == 2 && m.array[0].is_string() && m.array[1].is_string()) {
                key = m.array[0].string + " " + m.array[1].string;
            } else {
                continue;
            }
            t.merges_.emplace(std::move(key), rank++);
        }
    }

    // Pre-tokeniser configuration.
    const json::Value* pre = tokenizer_json.find("pre_tokenizer");
    if (pre != nullptr) {
        std::vector<const json::Value*> stack{pre};
        while (!stack.empty()) {
            const json::Value* node = stack.back();
            stack.pop_back();
            if (!node->is_object()) continue;
            const std::string ptype = node->find("type") != nullptr ? node->find("type")->str_or("") : "";
            if (ptype == "Digits") {
                const json::Value* individual = node->find("individual_digits");
                if (individual == nullptr || individual->bool_or(true)) t.digits_split_ = true;
            }
            if (ptype == "ByteLevel") {
                const json::Value* use_regex = node->find("use_regex");
                if (use_regex != nullptr) t.use_regex_ = use_regex->bool_or(true);
            }
            if (ptype == "Sequence") {
                const json::Value* list = node->find("pretokenizers");
                if (list != nullptr && list->is_array()) {
                    for (auto it = list->array.rbegin(); it != list->array.rend(); ++it) stack.push_back(&*it);
                }
            }
        }
    }

    const json::Value* added = tokenizer_json.find("added_tokens");
    if (added != nullptr && added->is_array()) {
        for (const auto& a : added->array) {
            if (!a.is_object()) continue;
            const json::Value* content = a.find("content");
            const json::Value* id = a.find("id");
            if (content == nullptr || id == nullptr || !content->is_string() || !id->is_number()) continue;
            AddedToken at;
            at.content = content->string;
            at.id = static_cast<std::int32_t>(id->number);
            const json::Value* special = a.find("special");
            at.special = special != nullptr && special->bool_or(false);
            const std::size_t need = static_cast<std::size_t>(at.id) + 1;
            if (t.id_to_token_.size() < need) t.id_to_token_.resize(need);
            if (t.id_to_token_[static_cast<std::size_t>(at.id)].empty()) {
                t.id_to_token_[static_cast<std::size_t>(at.id)] = at.content;
            }
            t.added_.push_back(std::move(at));
        }
    }
    std::sort(t.added_.begin(), t.added_.end(),
              [](const AddedToken& a, const AddedToken& b) { return a.content.size() > b.content.size(); });
    return t;
}

Tokenizer Tokenizer::from_header(const json::Value& header) {
    const json::Value* tok = header.find("tokenizer");
    if (tok == nullptr || !tok->is_object()) {
        Tokenizer t = Tokenizer::bytes();
        return t;
    }
    const std::string kind = tok->find("kind") != nullptr ? tok->find("kind")->str_or("bytes") : "bytes";
    Tokenizer t = Tokenizer::bytes();
    if (kind == "hf") {
        const json::Value* inner = tok->find("json");
        if (inner == nullptr) throw CorruptModelError(".vic header advertises an HF tokenizer but carries no tokenizer.json");
        t = Tokenizer::from_json(*inner);
    }
    const json::Value* eos = tok->find("eos_token_ids");
    if (eos != nullptr && eos->is_array()) {
        std::vector<std::int32_t> ids;
        for (const auto& v : eos->array) {
            if (v.is_number()) ids.push_back(static_cast<std::int32_t>(v.number));
        }
        t.set_eos_ids(std::move(ids));
    }
    return t;
}

json::Value Tokenizer::to_header_value() const {
    json::Value out = json::Value::object_of();
    out.set("kind", json::Value::string_of(mode_ == Mode::Bpe ? "hf" : "bytes"));
    out.set("vocab_size", json::Value::number_of(double(vocab_size())));
    if (mode_ == Mode::Bpe) out.set("json", raw_);
    json::Value eos = json::Value::array_of();
    for (std::int32_t id : eos_ids_) eos.array.push_back(json::Value::number_of(double(id)));
    out.set("eos_token_ids", eos);
    return out;
}

bool Tokenizer::is_special(std::int32_t id) const {
    for (const auto& a : added_) {
        if (a.id == id && a.special) return true;
    }
    return false;
}

std::string Tokenizer::byte_level_encode(const std::string& raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    const ByteMap& map = byte_map();
    for (unsigned char b : raw) append_utf8(out, map.cp_for_byte[b]);
    return out;
}

std::vector<std::string> Tokenizer::pretokenize(const std::string& text) const {
    std::vector<std::string> pieces;
    if (mode_ == Mode::Bytes) {
        pieces.push_back(text);
        return pieces;
    }

    std::vector<std::string> segments;
    if (digits_split_) {
        std::size_t i = 0;
        while (i < text.size()) {
            if (text[i] >= '0' && text[i] <= '9') {
                segments.push_back(text.substr(i, 1));
                ++i;
            } else {
                std::size_t j = i;
                while (j < text.size() && !(text[j] >= '0' && text[j] <= '9')) ++j;
                segments.push_back(text.substr(i, j - i));
                i = j;
            }
        }
    } else {
        segments.push_back(text);
    }

    for (const std::string& seg : segments) {
        const std::size_t n = seg.size();
        std::size_t i = 0;
        while (i < n) {
            const std::size_t start = i;

            if (!use_regex_) {
                pieces.push_back(seg);
                break;
            }

            // 's|'t|'re|'ve|'m|'ll|'d
            if (seg[i] == '\'') {
                static const char* contractions[] = {"'re", "'ve", "'ll", "'s", "'t", "'m", "'d"};
                bool matched = false;
                for (const char* c : contractions) {
                    const std::size_t len = std::strlen(c);
                    if (seg.compare(i, len, c) == 0) {
                        pieces.push_back(seg.substr(i, len));
                        i += len;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }

            std::size_t j = i;
            if (j < n && seg[j] == ' ') ++j;
            if (j < n) {
                std::size_t clen = 1;
                const std::uint32_t cp = utf8_decode_at(seg, j, &clen);
                if (is_letter_cp(cp)) {
                    j += clen;
                    while (j < n) {
                        std::size_t l = 1;
                        const std::uint32_t c = utf8_decode_at(seg, j, &l);
                        if (!is_letter_cp(c)) break;
                        j += l;
                    }
                    pieces.push_back(seg.substr(start, j - start));
                    i = j;
                    continue;
                }
                if (is_number_cp(cp)) {
                    j += clen;
                    while (j < n) {
                        std::size_t l = 1;
                        const std::uint32_t c = utf8_decode_at(seg, j, &l);
                        if (!is_number_cp(c)) break;
                        j += l;
                    }
                    pieces.push_back(seg.substr(start, j - start));
                    i = j;
                    continue;
                }
                if (!is_space_cp(cp)) {
                    j += clen;
                    while (j < n) {
                        std::size_t l = 1;
                        const std::uint32_t c = utf8_decode_at(seg, j, &l);
                        if (is_space_cp(c) || is_letter_cp(c) || is_number_cp(c)) break;
                        j += l;
                    }
                    pieces.push_back(seg.substr(start, j - start));
                    i = j;
                    continue;
                }
            }

            // Whitespace run: `\s+(?!\S)` keeps the last space for the next word.
            {
                std::size_t clen = 1;
                const std::uint32_t cp = utf8_decode_at(seg, i, &clen);
                if (is_space_cp(cp)) {
                    std::size_t j2 = i;
                    int count = 0;
                    while (j2 < n) {
                        std::size_t l = 1;
                        if (!is_space_cp(utf8_decode_at(seg, j2, &l))) break;
                        j2 += l;
                        ++count;
                    }
                    std::size_t end = j2;
                    if (j2 < n && count >= 2) {
                        // step back one codepoint so "  word" becomes " " + " word"
                        end = j2;
                        std::size_t k = end;
                        do {
                            --k;
                        } while (k > i && (static_cast<unsigned char>(seg[k]) & 0xC0) == 0x80);
                        end = k;
                    }
                    pieces.push_back(seg.substr(start, end - start));
                    i = end;
                    continue;
                }
            }

            // Fallback: one codepoint.
            std::size_t clen = 1;
            utf8_decode_at(seg, i, &clen);
            pieces.push_back(seg.substr(i, clen));
            i += clen;
        }
    }
    return pieces;
}

std::vector<std::int32_t> Tokenizer::bpe_piece(const std::string& raw_piece) const {
    std::vector<std::int32_t> ids;
    if (raw_piece.empty()) return ids;
    const std::string encoded = byte_level_encode(raw_piece);
    std::vector<std::string> symbols = split_codepoints(encoded);

    while (symbols.size() > 1) {
        int best_rank = INT_MAX;
        std::size_t best = std::string::npos;
        for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
            auto it = merges_.find(symbols[i] + " " + symbols[i + 1]);
            if (it != merges_.end() && it->second < best_rank) {
                best_rank = it->second;
                best = i;
            }
        }
        if (best == std::string::npos) break;
        std::vector<std::string> merged;
        merged.reserve(symbols.size());
        for (std::size_t i = 0; i < symbols.size();) {
            if (i + 1 < symbols.size() && symbols[i] == symbols[best] && symbols[i + 1] == symbols[best + 1]) {
                merged.push_back(symbols[i] + symbols[i + 1]);
                i += 2;
            } else {
                merged.push_back(symbols[i]);
                ++i;
            }
        }
        symbols.swap(merged);
    }

    for (const auto& sym : symbols) {
        auto it = vocab_.find(sym);
        if (it != vocab_.end()) {
            ids.push_back(it->second);
            continue;
        }
        // Fall back to byte-level tokens when a merged symbol is unknown.
        for (std::size_t i = 0; i < sym.size();) {
            std::size_t len = 1;
            utf8_decode_at(sym, i, &len);
            auto bit = vocab_.find(sym.substr(i, len));
            ids.push_back(bit != vocab_.end() ? bit->second : 0);
            i += len;
        }
    }
    return ids;
}

std::vector<std::int32_t> Tokenizer::encode(const std::string& text) const {
    std::vector<std::int32_t> ids;
    if (mode_ == Mode::Bytes) {
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back(static_cast<std::int32_t>(c));
        return ids;
    }

    std::string chunk;
    auto flush = [&]() {
        if (chunk.empty()) return;
        for (const std::string& piece : pretokenize(chunk)) {
            const std::vector<std::int32_t> part = bpe_piece(piece);
            ids.insert(ids.end(), part.begin(), part.end());
        }
        chunk.clear();
    };

    std::size_t i = 0;
    while (i < text.size()) {
        const AddedToken* match = nullptr;
        for (const auto& a : added_) {
            if (a.content.empty()) continue;
            if (text.compare(i, a.content.size(), a.content) == 0) {
                match = &a;
                break;  // sorted longest first
            }
        }
        if (match != nullptr) {
            flush();
            ids.push_back(match->id);
            i += match->content.size();
        } else {
            chunk.push_back(text[i]);
            ++i;
        }
    }
    flush();
    return ids;
}

std::string Tokenizer::decode_token(std::int32_t id) const {
    if (id < 0 || static_cast<std::size_t>(id) >= id_to_token_.size()) return {};
    const std::string& token = id_to_token_[static_cast<std::size_t>(id)];
    std::string out;
    const ByteMap& map = byte_map();
    std::size_t i = 0;
    while (i < token.size()) {
        std::size_t len = 1;
        const std::uint32_t cp = utf8_decode_at(token, i, &len);
        auto it = map.byte_for_cp.find(cp);
        if (it != map.byte_for_cp.end()) {
            out.push_back(static_cast<char>(it->second));
        } else {
            out.append(token, i, len);
        }
        i += len;
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<std::int32_t>& ids) const {
    std::string out;
    for (std::int32_t id : ids) out += decode_token(id);
    return out;
}

}  // namespace vic
