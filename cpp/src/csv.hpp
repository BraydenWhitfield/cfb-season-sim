// Minimal CSV reader for snapshot files: a header row, then data rows.
// Handles RFC 4180 quoting ("a,b" and "say ""hi""") and \n or \r\n line ends.
#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

namespace cfb {

class CsvTable {
public:
    static CsvTable read(const std::filesystem::path& path);

    std::size_t n_rows() const { return rows_.size(); }

    // Index of a header column; throws if the file has no such column.
    std::size_t column(std::string_view name) const;

    // Typed access to one cell. Errors name the file, line and column.
    const std::string& str(std::size_t row, std::size_t col) const;
    std::int32_t i32(std::size_t row, std::size_t col) const;
    double f64(std::size_t row, std::size_t col) const;

    // Whole columns, by header name.
    std::vector<std::string> str_col(std::string_view name) const;
    std::vector<std::int32_t> i32_col(std::string_view name) const;
    std::vector<double> f64_col(std::string_view name) const;
    // 0/1 flag columns. Matches the Python loader: only "1" is true
    // (ccg_neutral uses -1 for "no title game", which reads as false).
    std::vector<std::uint8_t> flag_col(std::string_view name) const;

private:
    [[noreturn]] void fail(std::size_t row, std::size_t col, const std::string& what) const;

    std::string file_;
    std::vector<std::string> header_;
    std::vector<std::vector<std::string>> rows_;
    std::vector<std::size_t> lines_;  // file line where each data row starts, for errors
};

}  // namespace cfb
