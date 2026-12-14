#include "ctrl/ident.h"

#include <algorithm>
#include <cmath>

namespace ctrl {

OpenLoopTorque::OpenLoopTorque(const core::IdentParams &ip, double dt) {
  // log-spaced lines on the 1/period grid, without duplicates
  const double df = 1.0 / ip.period;
  for (int i = 0; i < ip.lines; i++) {
    const double fl = ip.lines == 1 ? ip.f_min
                                    : ip.f_min * std::pow(ip.f_max / ip.f_min, double(i) / (ip.lines - 1));
    const double fr = std::max(df, std::round(fl / df) * df);
    if (f_.empty() || fr > f_.back() + 1e-9)
      f_.push_back(fr);
  }
  const size_t n = size_t(std::llround(ip.period / dt));
  const int N = int(f_.size());
  A_ = ip.rms * std::sqrt(2.0 / N);
  table_.assign(n, 0.0);
  for (size_t j = 0; j < n; j++) {
    const double t = double(j) * dt;
    double u = 0.0;
    for (int k = 0; k < N; k++) {
      const double phi = -M_PI * double(k + 1) * double(k) / N;  // Schroeder
      u += A_ * std::cos(2.0 * M_PI * f_[k] * t + phi);
    }
    table_[j] = u;
  }
  peak_ = 0.0;
  for (double u : table_)
    peak_ = std::max(peak_, std::fabs(u));
  if (peak_ > ip.max_peak) {
    const double s = ip.max_peak / peak_;
    for (double &u : table_)
      u *= s;
    A_ *= s;
    peak_ = ip.max_peak;
  }
  double ss = 0.0;
  for (double u : table_)
    ss += u * u;
  rms_ = std::sqrt(ss / double(n));
}

} // namespace ctrl
