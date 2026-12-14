// In-memory signal log (plan 5) and trial folder writer.
//
// Columns are registered before the trial; memory for all rows is allocated
// up front, so the real-time loop only stores numbers (no allocation, no file
// I/O). Unset entries of a row stay NaN. The CSV is written after the trial.
//
// Trial folder: <log root>/<YYYYMMDD>/<trial id>/ with data.csv, params.yaml
// (copy of the file used) and meta.yaml (code hash, conditions, notes).
// An existing folder is never overwritten.
#pragma once

#include <yaml-cpp/yaml.h>

#include <cstddef>
#include <string>
#include <vector>

namespace core {

class Logger {
public:
  // Registers a column and returns its index. Only before start().
  int column(const std::string &name);
  void start(size_t max_rows);

  void set(int col, double v) {
    if (row_ < cap_)
      data_[row_ * names_.size() + size_t(col)] = v;
  }
  void commit();  // closes the current row

  size_t rows() const { return row_; }
  size_t dropped() const { return dropped_; }
  const std::vector<std::string> &names() const { return names_; }
  int index(const std::string &name) const;  // -1 if unknown
  double value(size_t row, int col) const { return data_[row * names_.size() + size_t(col)]; }

  // `comment` lines are written first, each prefixed with "# ".
  bool save_csv(const std::string &path, const std::vector<std::string> &comment) const;

private:
  std::vector<std::string> names_;
  std::vector<double> data_;
  size_t cap_ = 0, row_ = 0, dropped_ = 0;
  bool started_ = false;
};

// A number for meta.yaml with 15 significant digits (yaml-cpp would otherwise
// write 0.1 as 0.10000000000000001). Reads back as a double.
YAML::Node yaml_num(double v);

// Local time as text, e.g. fmt "%Y%m%d_%H%M%S".
std::string local_time(const char *fmt);

// Creates <root>/<YYYYMMDD>/<trial_id>/. Returns "" and sets *err on failure,
// including when the folder already exists.
std::string create_trial_dir(const std::string &root, const std::string &trial_id,
                             std::string *err);

bool copy_file(const std::string &src, const std::string &dst);

// Writes `meta` to `path`, after adding code_hash, code_files and written_at.
bool write_meta(const std::string &path, YAML::Node meta);

} // namespace core
