// C1: nominal feedback linearization + PD, manuscript (8)-(9):
//   tau_base = M_hat (theta_d'' + Kp e + Kd e') + G_hat(theta) + F(v_F)
//   e = theta_d - theta,  e' = theta_d' - theta'
//   v_F = theta_d' (friction feedforward, default since 2026-12-04) or theta'
//   (as printed in (8)); params gains.friction_velocity.
// No internal state. C3 (NDOB) adds its estimate to the same tau_base.
#pragma once

#include "core/model.h"
#include "core/params.h"
#include "ctrl/controller.h"

namespace ctrl {

// Terms of (8), kept for logging.
struct BaseTerms {
  double e = 0, de = 0, G = 0, F = 0, tau_base = 0;
};

BaseTerms tau_base(const core::NominalModel &model, const core::GainParams &g,
                   const Measurement &m, const core::Ref &r);

class Baseline : public Controller {
public:
  Baseline(const core::NominalModel &model, const core::GainParams &gains)
      : model_(model), gains_(gains) {}

  std::string name() const override { return "C1"; }
  void reset() override { t_ = BaseTerms{}; }
  void add_columns(core::Logger &log) override;
  double compute(const Measurement &m, const core::Ref &r) override;
  void update(double) override {}
  void log(core::Logger &log) const override;

private:
  core::NominalModel model_;
  core::GainParams gains_;
  BaseTerms t_;
  int c_e_ = -1, c_de_ = -1, c_G_ = -1, c_F_ = -1, c_tau_ = -1;
};

} // namespace ctrl
