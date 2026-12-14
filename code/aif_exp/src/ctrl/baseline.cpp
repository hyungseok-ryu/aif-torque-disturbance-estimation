#include "ctrl/baseline.h"

namespace ctrl {

BaseTerms tau_base(const core::NominalModel &model, const core::GainParams &g,
                   const Measurement &m, const core::Ref &r) {
  BaseTerms t;
  t.e = r.pos - m.theta;                      // (9)
  t.de = r.vel - m.dtheta;
  t.G = model.G(m.theta);
  t.F = model.F(g.friction_ff ? r.vel : m.dtheta);
  t.tau_base = model.M_hat() * (r.acc + g.Kp * t.e + g.Kd * t.de) + t.G + t.F;  // (8)
  return t;
}

void Baseline::add_columns(core::Logger &log) {
  c_e_ = log.column("e");
  c_de_ = log.column("de");
  c_G_ = log.column("G_hat");
  c_F_ = log.column("F_hat");
  c_tau_ = log.column("tau_base");
}

double Baseline::compute(const Measurement &m, const core::Ref &r) {
  t_ = tau_base(model_, gains_, m, r);
  return t_.tau_base;
}

void Baseline::log(core::Logger &log) const {
  log.set(c_e_, t_.e);
  log.set(c_de_, t_.de);
  log.set(c_G_, t_.G);
  log.set(c_F_, t_.F);
  log.set(c_tau_, t_.tau_base);
}

} // namespace ctrl
