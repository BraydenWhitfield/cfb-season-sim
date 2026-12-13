#include "json.hpp"

#include <charconv>
#include <cmath>
#include <stdexcept>

namespace cfb::json {

namespace {
[[noreturn]] void type_error(const char* wanted) {
    throw std::runtime_error(std::string("JSON value is not ") + wanted);
}
}  // namespace

bool Value::has(std::string_view key) const {
    if (type_ != Type::Object) return false;
    for (const auto& [k, v] : object_) {
        if (k == key) return true;
    }
    return false;
}

const Value& Value::operator[](std::string_view key) const {
    if (type_ != Type::Object) type_error("an object");
    for (const auto& [k, v] : object_) {
        if (k == key) return v;
    }
    throw std::runtime_error("JSON object has no key '" + std::string(key) + "'");
}

double Value::number() const {
    if (type_ != Type::Number) type_error("a number");
    return number_;
}

std::int32_t Value::integer() const {
    double v = number();
    if (v != std::floor(v) || v < INT32_MIN || v > INT32_MAX) type_error("an integer");
    return static_cast<std::int32_t>(v);
}

const std::string& Value::string() const {
    if (type_ != Type::String) type_error("a string");
    return string_;
}

bool Value::boolean() const {
    if (type_ != Type::Bool) type_error("a boolean");
    return bool_;
}

const std::vector<Value>& Value::array() const {
    if (type_ != Type::Array) type_error("an array");
    return array_;
}

// Recursive-descent parser: one function per JSON grammar rule.
class Parser {
public:
    explicit Parser(std::string_view text) : s_(text) {}

    Value document() {
        Value v = value();
        skip_ws();
        if (i_ != s_.size()) fail("unexpected text after the document");
        return v;
    }

private:
    [[noreturn]] void fail(const std::string& what) const {
        throw std::runtime_error("JSON parse error at byte " + std::to_string(i_) + ": " + what);
    }

    void skip_ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r')) ++i_;
    }

    bool consume(std::string_view word) {
        if (s_.substr(i_, word.size()) == word) {
            i_ += word.size();
            return true;
        }
        return false;
    }

    void expect(char c) {
        skip_ws();
        if (i_ >= s_.size() || s_[i_] != c) fail(std::string("expected '") + c + "'");
        ++i_;
    }

    Value value() {
        skip_ws();
        if (i_ >= s_.size()) fail("unexpected end of input");
        Value v;
        char c = s_[i_];
        if (c == '{') {
            v.type_ = Value::Type::Object;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == '}') { ++i_; return v; }
            for (;;) {
                skip_ws();
                std::string key = string_literal();
                expect(':');
                v.object_.emplace_back(std::move(key), value());
                skip_ws();
                if (consume(",")) continue;
                expect('}');
                return v;
            }
        }
        if (c == '[') {
            v.type_ = Value::Type::Array;
            ++i_;
            skip_ws();
            if (i_ < s_.size() && s_[i_] == ']') { ++i_; return v; }
            for (;;) {
                v.array_.push_back(value());
                skip_ws();
                if (consume(",")) continue;
                expect(']');
                return v;
            }
        }
        if (c == '"') {
            v.type_ = Value::Type::String;
            v.string_ = string_literal();
            return v;
        }
        if (consume("true")) { v.type_ = Value::Type::Bool; v.bool_ = true; return v; }
        if (consume("false")) { v.type_ = Value::Type::Bool; return v; }
        if (consume("null")) return v;
        v.type_ = Value::Type::Number;
        v.number_ = number_literal();
        return v;
    }

    double number_literal() {
        // JSON numbers are a subset of what from_chars accepts, except that
        // from_chars rejects a leading '+' (so does JSON) and allows "inf"/"nan"
        // (JSON does not, so check the first character).
        if (i_ >= s_.size() || !(s_[i_] == '-' || (s_[i_] >= '0' && s_[i_] <= '9'))) fail("invalid value");
        double v = 0.0;
        auto [end, ec] = std::from_chars(s_.data() + i_, s_.data() + s_.size(), v);
        if (ec != std::errc()) fail("invalid number");
        i_ = static_cast<std::size_t>(end - s_.data());
        return v;
    }

    unsigned hex4() {
        if (i_ + 4 > s_.size()) fail("short \\u escape");
        unsigned v = 0;
        auto [end, ec] = std::from_chars(s_.data() + i_, s_.data() + i_ + 4, v, 16);
        if (ec != std::errc() || end != s_.data() + i_ + 4) fail("bad \\u escape");
        i_ += 4;
        return v;
    }

    static void append_utf8(std::string& out, unsigned cp) {
        if (cp < 0x80) {
            out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    std::string string_literal() {
        if (i_ >= s_.size() || s_[i_] != '"') fail("expected a string");
        ++i_;
        std::string out;
        for (;;) {
            if (i_ >= s_.size()) fail("unterminated string");
            char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }  // UTF-8 bytes pass straight through
            if (i_ >= s_.size()) fail("unterminated escape");
            char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    if (cp >= 0xD800 && cp < 0xDC00) {  // UTF-16 surrogate pair
                        if (!consume("\\u")) fail("lone surrogate");
                        unsigned lo = hex4();
                        if (lo < 0xDC00 || lo >= 0xE000) fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("bad escape");
            }
        }
    }

    std::string_view s_;
    std::size_t i_ = 0;
};

Value parse(std::string_view text) { return Parser(text).document(); }

}  // namespace cfb::json
