// Minimal JSON reader, enough for meta.json. Parses the whole document into a
// tree of Values; look up fields with value["key"] and read them with
// .number() / .string() / .integer().
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace cfb::json {

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type() const { return type_; }
    bool has(std::string_view key) const;

    // Object field lookup; throws if this is not an object or the key is missing.
    const Value& operator[](std::string_view key) const;

    double number() const;
    std::int32_t integer() const;  // a Number that holds a whole value
    const std::string& string() const;
    bool boolean() const;
    const std::vector<Value>& array() const;

private:
    friend class Parser;
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Value> array_;
    std::vector<std::pair<std::string, Value>> object_;  // keeps file order
};

Value parse(std::string_view text);

}  // namespace cfb::json
