// Minimal, dependency-free JSON parser/serialiser used by the .vic container,
// the Hugging Face config/tokenizer reader and the converter.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vic::json {

struct Value {
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string string;
    std::vector<Value> array;
    std::vector<std::pair<std::string, Value>> object;

    Value() = default;

    static Value null() { return Value(); }
    static Value boolean_of(bool b);
    static Value number_of(double n);
    static Value string_of(std::string s);
    static Value array_of();
    static Value object_of();

    bool is_null() const { return type == Type::Null; }
    bool is_bool() const { return type == Type::Bool; }
    bool is_number() const { return type == Type::Number; }
    bool is_string() const { return type == Type::String; }
    bool is_array() const { return type == Type::Array; }
    bool is_object() const { return type == Type::Object; }

    const Value* find(std::string_view key) const;
    Value* find_mut(std::string_view key);
    Value& set(std::string key, Value value);

    const std::string& str() const { return string; }
    std::string str_or(std::string fallback = {}) const;
    double num_or(double fallback = 0.0) const;
    std::int64_t int_or(std::int64_t fallback = 0) const;
    bool bool_or(bool fallback = false) const;
};

Value parse(std::string_view text);
std::string dump(const Value& value, int indent = -1);
std::string escape(std::string_view s);

}  // namespace vic::json
