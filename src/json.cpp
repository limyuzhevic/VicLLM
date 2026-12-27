#include "json.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>

namespace vic::json {

Value Value::boolean_of(bool b) {
    Value v;
    v.type = Type::Bool;
    v.boolean = b;
    return v;
}
Value Value::number_of(double n) {
    Value v;
    v.type = Type::Number;
    v.number = n;
    return v;
}
Value Value::string_of(std::string s) {
    Value v;
    v.type = Type::String;
    v.string = std::move(s);
    return v;
}
Value Value::array_of() {
    Value v;
    v.type = Type::Array;
    return v;
}
Value Value::object_of() {
    Value v;
    v.type = Type::Object;
    return v;
}

const Value* Value::find(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : object) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}
Value* Value::find_mut(std::string_view key) {
    if (type != Type::Object) return nullptr;
    for (auto& kv : object) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}
Value& Value::set(std::string key, Value value) {
    if (type != Type::Object) {
        type = Type::Object;
        object.clear();
    }
    for (auto& kv : object) {
        if (kv.first == key) {
            kv.second = std::move(value);
            return kv.second;
        }
    }
    object.emplace_back(std::move(key), std::move(value));
    return object.back().second;
}

std::string Value::str_or(std::string fallback) const {
    return is_string() ? string : std::move(fallback);
}
double Value::num_or(double fallback) const { return is_number() ? number : fallback; }
std::int64_t Value::int_or(std::int64_t fallback) const {
    return is_number() ? static_cast<std::int64_t>(number) : fallback;
}
bool Value::bool_or(bool fallback) const { return is_bool() ? boolean : fallback; }

namespace {

struct Parser {
    std::string_view s;
    std::size_t i = 0;

    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("json: " + what + " at byte " + std::to_string(i));
    }
    void skip_ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\n' || s[i] == '\r')) ++i;
    }
    bool consume(char c) {
        skip_ws();
        if (i < s.size() && s[i] == c) {
            ++i;
            return true;
        }
        return false;
    }
    char peek() {
        skip_ws();
        return i < s.size() ? s[i] : '\0';
    }

    static void append_utf8(std::string& out, std::uint32_t cp) {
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

    std::uint32_t parse_hex4() {
        if (i + 4 > s.size()) fail("truncated \\u escape");
        std::uint32_t cp = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            cp <<= 4;
            if (c >= '0' && c <= '9') cp |= static_cast<std::uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') cp |= static_cast<std::uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') cp |= static_cast<std::uint32_t>(c - 'A' + 10);
            else fail("bad \\u escape");
        }
        return cp;
    }

    std::string parse_string() {
        if (!consume('"')) fail("expected string");
        std::string out;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= s.size()) fail("bad escape");
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    std::uint32_t cp = parse_hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (i + 1 < s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            i += 2;
                            std::uint32_t lo = parse_hex4();
                            if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            } else {
                                cp = 0xFFFD;
                            }
                        } else {
                            cp = 0xFFFD;
                        }
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        cp = 0xFFFD;
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }

    Value parse_value() {
        skip_ws();
        if (i >= s.size()) fail("unexpected end");
        char c = s[i];
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') return Value::string_of(parse_string());
        if (c == 't' || c == 'f') return parse_bool();
        if (c == 'n') {
            if (s.substr(i, 4) != "null") fail("bad literal");
            i += 4;
            return Value::null();
        }
        return parse_number();
    }

    Value parse_bool() {
        if (s.substr(i, 4) == "true") {
            i += 4;
            return Value::boolean_of(true);
        }
        if (s.substr(i, 5) == "false") {
            i += 5;
            return Value::boolean_of(false);
        }
        fail("bad literal");
    }

    Value parse_number() {
        std::size_t start = i;
        if (i < s.size() && (s[i] == '-' || s[i] == '+')) ++i;
        while (i < s.size() && ((s[i] >= '0' && s[i] <= '9') || s[i] == '.' || s[i] == 'e' ||
                                s[i] == 'E' || s[i] == '+' || s[i] == '-')) {
            ++i;
        }
        std::string token(s.substr(start, i - start));
        if (token.empty()) fail("expected value");
        char* end = nullptr;
        double v = std::strtod(token.c_str(), &end);
        if (end != token.c_str() + token.size()) fail("bad number");
        return Value::number_of(v);
    }

    Value parse_array() {
        consume('[');
        Value out = Value::array_of();
        if (consume(']')) return out;
        while (true) {
            out.array.push_back(parse_value());
            if (consume(']')) return out;
            if (!consume(',')) fail("expected , or ]");
        }
    }

    Value parse_object() {
        consume('{');
        Value out = Value::object_of();
        if (consume('}')) return out;
        while (true) {
            skip_ws();
            if (peek() != '"') fail("expected object key");
            std::string key = parse_string();
            if (!consume(':')) fail("expected :");
            out.object.emplace_back(std::move(key), parse_value());
            if (consume('}')) return out;
            if (!consume(',')) fail("expected , or }");
        }
    }
};

void dump_into(const Value& v, int indent, int level, std::string& out) {
    const bool pretty = indent >= 0;
    auto newline = [&](int lvl) {
        if (!pretty) return;
        out.push_back('\n');
        out.append(static_cast<std::size_t>(indent * lvl), ' ');
    };
    switch (v.type) {
        case Value::Type::Null: out += "null"; break;
        case Value::Type::Bool: out += v.boolean ? "true" : "false"; break;
        case Value::Type::Number: {
            char buf[40];
            if (std::isfinite(v.number) && v.number == std::floor(v.number) &&
                std::fabs(v.number) < 9.0e15) {
                std::snprintf(buf, sizeof buf, "%.0f", v.number);
            } else {
                std::snprintf(buf, sizeof buf, "%.17g", v.number);
            }
            out += buf;
            break;
        }
        case Value::Type::String: out += escape(v.string); break;
        case Value::Type::Array: {
            out.push_back('[');
            for (std::size_t k = 0; k < v.array.size(); ++k) {
                if (k) out.push_back(',');
                newline(level + 1);
                dump_into(v.array[k], indent, level + 1, out);
            }
            if (!v.array.empty()) newline(level);
            out.push_back(']');
            break;
        }
        case Value::Type::Object: {
            out.push_back('{');
            for (std::size_t k = 0; k < v.object.size(); ++k) {
                if (k) out.push_back(',');
                newline(level + 1);
                out += escape(v.object[k].first);
                out.push_back(':');
                if (pretty) out.push_back(' ');
                dump_into(v.object[k].second, indent, level + 1, out);
            }
            if (!v.object.empty()) newline(level);
            out.push_back('}');
            break;
        }
    }
}

}  // namespace

std::string escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

Value parse(std::string_view text) {
    Parser p{text};
    Value v = p.parse_value();
    p.skip_ws();
    if (p.i != text.size()) p.fail("trailing characters");
    return v;
}

std::string dump(const Value& value, int indent) {
    std::string out;
    dump_into(value, indent, 0, out);
    return out;
}

}  // namespace vic::json
