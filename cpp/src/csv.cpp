#include "csv.hpp"

#include <charconv>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace cfb {

namespace {

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path.string());
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

// Splits the text into records of fields. A record ends at a newline that is
// not inside quotes. `lines` gets the 1-based line each record starts on.
std::vector<std::vector<std::string>> parse(std::string_view text, std::vector<std::size_t>& lines,
                                            const std::string& file) {
    if (text.substr(0, 3) == "\xEF\xBB\xBF") text.remove_prefix(3);  // UTF-8 byte-order mark

    std::vector<std::vector<std::string>> records;
    std::vector<std::string> record;
    std::string field;
    bool in_quotes = false;
    bool field_started = false;  // distinguishes an empty last line from an empty field
    std::size_t line = 1, record_line = 1;

    auto end_field = [&] {
        record.push_back(std::move(field));
        field.clear();
        field_started = false;
    };
    auto end_record = [&] {
        end_field();
        records.push_back(std::move(record));
        record.clear();
        lines.push_back(record_line);
    };

    for (std::size_t i = 0; i < text.size(); ++i) {
        char c = text[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') {
                    field += '"';  // "" inside quotes is a literal quote
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                if (c == '\n') ++line;
                field += c;
            }
            continue;
        }
        switch (c) {
            case '"': in_quotes = true; field_started = true; break;
            case ',': end_field(); field_started = true; break;
            case '\r': break;  // \r\n line ends
            case '\n':
                if (field_started || !field.empty() || !record.empty()) end_record();
                ++line;
                record_line = line;
                break;
            default: field += c; field_started = true; break;
        }
    }
    if (in_quotes) throw std::runtime_error(file + ": unterminated quoted field");
    if (field_started || !field.empty() || !record.empty()) end_record();  // no final newline
    return records;
}

}  // namespace

CsvTable CsvTable::read(const std::filesystem::path& path) {
    CsvTable t;
    t.file_ = path.filename().string();
    std::vector<std::size_t> lines;
    auto records = parse(read_file(path), lines, t.file_);
    if (records.empty()) throw std::runtime_error(t.file_ + ": empty file");

    t.header_ = std::move(records[0]);
    for (std::size_t r = 1; r < records.size(); ++r) {
        if (records[r].size() != t.header_.size()) {
            throw std::runtime_error(t.file_ + " line " + std::to_string(lines[r]) + ": expected " +
                                     std::to_string(t.header_.size()) + " fields, found " +
                                     std::to_string(records[r].size()));
        }
        t.rows_.push_back(std::move(records[r]));
    }
    t.lines_.assign(lines.begin() + 1, lines.end());
    return t;
}

std::size_t CsvTable::column(std::string_view name) const {
    for (std::size_t c = 0; c < header_.size(); ++c) {
        if (header_[c] == name) return c;
    }
    throw std::runtime_error(file_ + ": missing column '" + std::string(name) + "'");
}

void CsvTable::fail(std::size_t row, std::size_t col, const std::string& what) const {
    throw std::runtime_error(file_ + " line " + std::to_string(lines_[row]) + ", column '" +
                             header_[col] + "': " + what);
}

const std::string& CsvTable::str(std::size_t row, std::size_t col) const { return rows_[row][col]; }

std::int32_t CsvTable::i32(std::size_t row, std::size_t col) const {
    const std::string& s = rows_[row][col];
    std::int32_t v = 0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size() || s.empty()) {
        fail(row, col, "expected an integer, got '" + s + "'");
    }
    return v;
}

double CsvTable::f64(std::size_t row, std::size_t col) const {
    // std::from_chars rounds correctly, so "21.566628" becomes exactly the same
    // double that Python's float() and NumPy produce.
    const std::string& s = rows_[row][col];
    double v = 0.0;
    auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), v);
    if (ec != std::errc() || end != s.data() + s.size() || s.empty()) {
        fail(row, col, "expected a number, got '" + s + "'");
    }
    return v;
}

std::vector<std::string> CsvTable::str_col(std::string_view name) const {
    std::size_t c = column(name);
    std::vector<std::string> out;
    out.reserve(rows_.size());
    for (std::size_t r = 0; r < rows_.size(); ++r) out.push_back(str(r, c));
    return out;
}

std::vector<std::int32_t> CsvTable::i32_col(std::string_view name) const {
    std::size_t c = column(name);
    std::vector<std::int32_t> out;
    out.reserve(rows_.size());
    for (std::size_t r = 0; r < rows_.size(); ++r) out.push_back(i32(r, c));
    return out;
}

std::vector<double> CsvTable::f64_col(std::string_view name) const {
    std::size_t c = column(name);
    std::vector<double> out;
    out.reserve(rows_.size());
    for (std::size_t r = 0; r < rows_.size(); ++r) out.push_back(f64(r, c));
    return out;
}

std::vector<std::uint8_t> CsvTable::flag_col(std::string_view name) const {
    std::size_t c = column(name);
    std::vector<std::uint8_t> out;
    out.reserve(rows_.size());
    for (std::size_t r = 0; r < rows_.size(); ++r) out.push_back(i32(r, c) == 1 ? 1 : 0);
    return out;
}

}  // namespace cfb
