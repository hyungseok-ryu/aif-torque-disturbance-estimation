#include "core/logger.h"

#include "code_version.h"

#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <system_error>

namespace fs = std::filesystem;

namespace core {

int Logger::column(const std::string &name) {
  if (started_)
    throw std::logic_error("Logger::column after start: " + name);
  if (index(name) >= 0)
    throw std::logic_error("Logger: duplicate column " + name);
  names_.push_back(name);
  return int(names_.size()) - 1;
}

void Logger::start(size_t max_rows) {
  cap_ = max_rows;
  row_ = 0;
  dropped_ = 0;
  data_.assign(cap_ * names_.size(), std::numeric_limits<double>::quiet_NaN());
  started_ = true;
}

void Logger::commit() {
  if (row_ < cap_)
    row_++;
  else
    dropped_++;
}

int Logger::index(const std::string &name) const {
  for (size_t i = 0; i < names_.size(); i++)
    if (names_[i] == name)
      return int(i);
  return -1;
}

bool Logger::save_csv(const std::string &path,
                      const std::vector<std::string> &comment) const {
  FILE *f = std::fopen(path.c_str(), "w");
  if (!f)
    return false;
  for (const std::string &c : comment)
    std::fprintf(f, "# %s\n", c.c_str());
  for (size_t j = 0; j < names_.size(); j++)
    std::fprintf(f, "%s%s", j ? "," : "", names_[j].c_str());
  std::fputc('\n', f);
  for (size_t i = 0; i < row_; i++) {
    for (size_t j = 0; j < names_.size(); j++) {
      const double v = data_[i * names_.size() + j];
      if (std::isnan(v))
        std::fprintf(f, "%s", j ? "," : "");
      else
        std::fprintf(f, "%s%.9g", j ? "," : "", v);
    }
    std::fputc('\n', f);
  }
  return std::fclose(f) == 0;
}

YAML::Node yaml_num(double v) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.15g", v);
  return YAML::Node(std::string(buf));
}

std::string local_time(const char *fmt) {
  char buf[64];
  const std::time_t now = std::time(nullptr);
  std::tm tm{};
  localtime_r(&now, &tm);
  std::strftime(buf, sizeof(buf), fmt, &tm);
  return buf;
}

std::string create_trial_dir(const std::string &root, const std::string &trial_id,
                             std::string *err) {
  const fs::path dir = fs::path(root) / local_time("%Y%m%d") / trial_id;
  std::error_code ec;
  if (fs::exists(dir, ec)) {
    if (err)
      *err = "trial folder already exists: " + dir.string();
    return "";
  }
  fs::create_directories(dir, ec);
  if (ec) {
    if (err)
      *err = "cannot create " + dir.string() + ": " + ec.message();
    return "";
  }
  return dir.string();
}

bool copy_file(const std::string &src, const std::string &dst) {
  std::error_code ec;
  return fs::copy_file(src, dst, fs::copy_options::none, ec) && !ec;
}

bool write_meta(const std::string &path, YAML::Node meta) {
  meta["code_hash"] = AIF_CODE_HASH;
  meta["code_files"] = AIF_CODE_FILE_COUNT;
  meta["written_at"] = local_time("%Y-%m-%d %H:%M:%S");
  std::ofstream out(path);
  if (!out)
    return false;
  out << meta << "\n";
  return bool(out);
}

} // namespace core
