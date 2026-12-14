// "ID": open-loop multisine torque for plant identification
// (06_parameter_selection.md, section 4). Not a controller: the measurement is
// ignored and the torque is a fixed periodic signal
//   u(t) = sum_k A cos(2 pi f_k t + phi_k)
// with f_k log-spaced in [f_min, f_max] and rounded to multiples of 1/period
// (so every line is periodic in the signal period), Schroeder phases
// phi_k = -pi k (k - 1) / N (low crest factor), and A set for the target rms.
// If the peak exceeds max_peak the whole signal is scaled down.
#pragma once

#include "core/params.h"
#include "ctrl/controller.h"

#include <cmath>
#include <vector>

namespace ctrl {

class OpenLoopTorque : public Controller {
public:
  OpenLoopTorque(const core::IdentParams &ip, double dt);

  std::string name() const override { return "ID"; }
  void reset() override { k_ = 0; }
  void add_columns(core::Logger &log) override { c_u_ = log.column("u_ident"); }
  double compute(const Measurement &, const core::Ref &) override {
    u_ = table_[k_ % table_.size()];
    k_++;
    return u_;
  }
  void update(double) override {}
  void log(core::Logger &log) const override { log.set(c_u_, u_); }

  const std::vector<double> &freqs() const { return f_; }
  double amplitude() const { return A_; }
  double rms() const { return rms_; }
  double peak() const { return peak_; }

private:
  std::vector<double> f_, table_;
  double A_ = 0, rms_ = 0, peak_ = 0, u_ = 0;
  size_t k_ = 0;
  int c_u_ = -1;
};

// "PULSE": open-loop torque pulses for the E0-c command -> sensor delay
// (plan E0-c). In every half period one pulse of `width`, centred in the half
// period: +amplitude in the first half, -amplitude in the second, so the link
// is pushed back and forth around theta = 0. Not a controller.
class TorquePulses : public Controller {
public:
  TorquePulses(const core::PulseParams &pp, double dt) : pp_(pp), dt_(dt) {}

  std::string name() const override { return "PULSE"; }
  void reset() override { k_ = 0; }
  void add_columns(core::Logger &log) override { c_u_ = log.column("u_pulse"); }
  double compute(const Measurement &, const core::Ref &) override {
    u_ = value(double(k_) * dt_);
    k_++;
    return u_;
  }
  void update(double) override {}
  void log(core::Logger &log) const override { log.set(c_u_, u_); }

  double value(double t) const {
    const double half = pp_.period / 2;
    const double lead = (half - pp_.width) / 2;
    const long i = long(std::floor(t / half + 1e-9));
    const double s = t - double(i) * half;
    if (s < lead - 1e-9 || s >= lead + pp_.width - 1e-9)
      return 0.0;
    return (i % 2 == 0) ? pp_.amplitude : -pp_.amplitude;
  }
  double duration() const { return pp_.cycles * pp_.period; }

private:
  core::PulseParams pp_;
  double dt_, u_ = 0;
  size_t k_ = 0;
  int c_u_ = -1;
};

// "ZERO": zero torque (torque off) for a set time, e.g. the 10 min sensor drift
// record of E0-c. Not a controller.
class ZeroTorque : public Controller {
public:
  std::string name() const override { return "ZERO"; }
  void reset() override {}
  void add_columns(core::Logger &) override {}
  double compute(const Measurement &, const core::Ref &) override { return 0.0; }
  void update(double) override {}
  void log(core::Logger &) const override {}
};

} // namespace ctrl
