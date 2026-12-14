#include "ctrl/ndob.h"

namespace ctrl {

void Ndob::reset() {
  z_ = np_.z0;
  base_ = BaseTerms{};
  z_used_ = p_ = d_hat_ = tau_ = N_ = F_obs_ = tau_in_ = zdot_ = 0.0;
}

void Ndob::add_columns(core::Logger &log) {
  c_e_ = log.column("e");
  c_de_ = log.column("de");
  c_G_ = log.column("G_hat");
  c_F_ = log.column("F_hat");          // friction of tau_base
  c_base_ = log.column("tau_base");
  c_z_ = log.column("z");              // z used in this tick (before the update)
  c_p_ = log.column("p");
  c_dhat_ = log.column("d_hat");
  c_tauhat_ = log.column("tau_hat_d"); // -d_hat, compared with the reference
  c_N_ = log.column("N_hat");          // observer model G_hat + F
  c_Fobs_ = log.column("F_obs");       // friction inside N_hat
  c_in_ = log.column("tau_obs_in");    // observer input = applied tau_ctrl
  c_zdot_ = log.column("zdot");
}

double Ndob::compute(const Measurement &m, const core::Ref &r) {
  m_ = m;
  r_ = r;
  base_ = tau_base(model_, gains_, m, r);  // (8)
  p_ = np_.X_inv * m.dtheta;               // (11)
  z_used_ = z_;
  d_hat_ = z_ + p_;
  tau_ = base_.tau_base - d_hat_;          // (12)
  return tau_;
}

void Ndob::update(double tau_applied) {
  tau_in_ = tau_applied;
  F_obs_ = model_.F(np_.friction_ff ? r_.vel : m_.dtheta);
  N_ = model_.G(m_.theta) + F_obs_;                         // (10)
  zdot_ = -ell_ * z_ + ell_ * (N_ - tau_applied - p_);      // (11)
  z_ += dt_ * zdot_;
}

void Ndob::log(core::Logger &log) const {
  log.set(c_e_, base_.e);
  log.set(c_de_, base_.de);
  log.set(c_G_, base_.G);
  log.set(c_F_, base_.F);
  log.set(c_base_, base_.tau_base);
  log.set(c_z_, z_used_);
  log.set(c_p_, p_);
  log.set(c_dhat_, d_hat_);
  log.set(c_tauhat_, -d_hat_);
  log.set(c_N_, N_);
  log.set(c_Fobs_, F_obs_);
  log.set(c_in_, tau_in_);
  log.set(c_zdot_, zdot_);
}

} // namespace ctrl
