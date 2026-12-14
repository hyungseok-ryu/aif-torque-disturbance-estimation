#include "ctrl/aif.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace ctrl {

Aif::Aif(const core::NominalModel &model, const core::GainParams &gains,
         const core::AifParams &ap, double dt, double torque_limit)
    : model_(model), gains_(gains), ap_(ap), dt_(dt), lim_(torque_limit) {
  Pi_s_ = Eigen::Vector3d(ap.pi_s[0], ap.pi_s[1], ap.pi_s[2]).asDiagonal();
  Pi_x_ = Eigen::Vector3d(ap.pi_x[0], ap.pi_x[1], ap.pi_x[2]).asDiagonal();
  Pi_v_ = Eigen::Vector3d(ap.pi_v[0], ap.pi_v[1], ap.pi_v[2]).asDiagonal();
  da_s_ = Eigen::Vector3d(ap.da_s[0], ap.da_s[1], ap.da_s[2]);
  reset();
}

void Aif::reset() {
  mx_ = Eigen::Vector3d(ap_.init_mu_x[0], ap_.init_mu_x[1], ap_.init_mu_x[2]);
  mv_ = Eigen::Vector3d(ap_.init_mu_v[0], ap_.init_mu_v[1], ap_.init_mu_v[2]);
  a_ = ap_.init_a;
  mx_used_ = mx_;
  mv_used_ = mv_;
  es_.setZero();
  ex_.setZero();
  ev_.setZero();
  a_raw_ = adot_ = eta_ = f_ = G_ = F_ = free_ = 0.0;
}

void Aif::add_columns(core::Logger &log) {
  for (int i = 0; i < 3; i++) {
    c_mx_[i] = log.column("mu_x" + std::to_string(i));  // belief used in this tick
    c_mv_[i] = log.column("mu_v" + std::to_string(i));
  }
  for (int i = 0; i < 3; i++)
    c_es_[i] = log.column("eps_s" + std::to_string(i));
  for (int i = 0; i < 3; i++)
    c_ex_[i] = log.column("eps_x" + std::to_string(i));
  for (int i = 0; i < 3; i++)
    c_ev_[i] = log.column("eps_v" + std::to_string(i));
  c_a_ = log.column("a");            // action after the update and the limit (sent)
  c_araw_ = log.column("a_raw");     // before the limit
  c_adot_ = log.column("adot");      // (19)
  c_eta_ = log.column("eta");        // (15)
  c_f_ = log.column("f_gen");        // (14)
  c_G_ = log.column("G_hat");        // G_hat(mu_x)
  c_F_ = log.column("F_hat");        // F used in f and eta
  c_free_ = log.column("free_energy");
  c_tauhat_ = log.column("tau_hat_d");  // a - mu_v (21), both after this tick's update
}

double Aif::compute(const Measurement &m, const core::Ref &r) {
  const double M = model_.M_hat(), Kp = gains_.Kp, Kd = gains_.Kd;
  const double x0 = mx_(0), x1 = mx_(1), x2 = mx_(2);
  const double v0 = mv_(0), v1 = mv_(1), v2 = mv_(2);
  mx_used_ = mx_;
  mv_used_ = mv_;

  // generative model terms
  G_ = model_.G(x0);
  const double Gp = model_.dG(x0);
  F_ = model_.F(ap_.friction_ff ? r.vel : x1);
  const double Fp = ap_.friction_ff ? 0.0 : model_.dF_moving(x1);  // (7)
  f_ = (v0 - G_ - F_) / M;                                          // (14)
  eta_ = M * (r.acc + Kd * (r.vel - x1) + Kp * (r.pos - x0)) + G_ + F_;  // (15)

  // prediction errors (16)
  es_ = Eigen::Vector3d(m.theta - x0, m.dtheta - x1, 0.0 - x2);
  ex_ = Eigen::Vector3d(0.0, x2 - f_, (Gp * x1 + Fp * x2 - v1) / M);
  ev_ = Eigen::Vector3d(eta_ - v0, -v1, -v2);
  free_ = 0.5 * (es_.dot(Pi_s_ * es_) + ex_.dot(Pi_x_ * ex_) + ev_.dot(Pi_v_ * ev_));  // (17)

  // Jacobians of the errors (local linearization of f, decision S5-1)
  Eigen::Matrix3d dEx_dmx, dEx_dmv, dEv_dmx;
  dEx_dmx << 0, 0, 0,
             Gp / M, Fp / M, 1,
             0, Gp / M, Fp / M;
  dEx_dmv << 0, 0, 0,
             -1 / M, 0, 0,
             0, -1 / M, 0;
  dEv_dmx << -M * Kp + Gp, -M * Kd + Fp, 0,
             0, 0, 0,
             0, 0, 0;
  // d eps_s / d mu_x = -I, d eps_v / d mu_v = -I
  const Eigen::Vector3d gx = dEx_dmx.transpose() * (Pi_x_ * ex_) - Pi_s_ * es_ +
                             dEv_dmx.transpose() * (Pi_v_ * ev_);
  const Eigen::Vector3d gv = dEx_dmv.transpose() * (Pi_x_ * ex_) - Pi_v_ * ev_;
  const double ga = da_s_.dot(Pi_s_ * es_);  // dFree/da through the sensitivities

  // (18)-(20): forward Euler with the shift operator D
  const Eigen::Vector3d Dmx(x1, x2, 0.0), Dmv(v1, v2, 0.0);
  mx_ += dt_ * (Dmx - ap_.kappa_x * gx);
  mv_ += dt_ * (Dmv - ap_.kappa_v * gv);
  adot_ = -ap_.kappa_a * ga;  // (19)
  a_raw_ = a_ + dt_ * adot_;
  a_ = std::clamp(a_raw_, -lim_, lim_);  // (20)
  return a_;
}

std::string Aif::health(const Measurement &m) const {
  if (!mx_.allFinite() || !mv_.allFinite() || !std::isfinite(a_))
    return "AIF: non-finite belief or action";
  if (std::fabs(mx_(0) - m.theta) > ap_.guard_belief)
    return "AIF: belief diverged, |mu_x - theta| = " + std::to_string(std::fabs(mx_(0) - m.theta)) +
           " rad";
  return "";
}

void Aif::log(core::Logger &log) const {
  for (int i = 0; i < 3; i++) {
    log.set(c_mx_[i], mx_used_(i));
    log.set(c_mv_[i], mv_used_(i));
    log.set(c_es_[i], es_(i));
    log.set(c_ex_[i], ex_(i));
    log.set(c_ev_[i], ev_(i));
  }
  log.set(c_a_, a_);
  log.set(c_araw_, a_raw_);
  log.set(c_adot_, adot_);
  log.set(c_eta_, eta_);
  log.set(c_f_, f_);
  log.set(c_G_, G_);
  log.set(c_F_, F_);
  log.set(c_free_, free_);
  log.set(c_tauhat_, a_ - mv_(0));  // action sent and mu_v after this tick's update
}

} // namespace ctrl
