// C3: NDOB-based controller, manuscript (10)-(12), in the order of plan 3.2.
//
//   compute (step 3):  p = X^-1 theta'
//                      d_hat = z + p                  (estimate used in this tick)
//                      tau = tau_base - d_hat          (12); tau_base of (8), ctrl/baseline.h
//   update  (step 5):  z' = -l z + l (N_hat(theta, theta') - tau_ctrl - p),  l = X^-1 / M_hat
//                      z += dt z'                      (11), forward Euler, fixed dt
// tau_ctrl is the APPLIED torque (after the +-10 N*m limit, without d_inj).
// N_hat = G_hat + F (10) uses the same functions as tau_base; the velocity of F
// in N_hat is the measured one as printed (params ndob.friction_velocity).
// The estimate of the lumped disturbance compared in the Results is
// tau_hat_d = -d_hat (text after (12)).
#pragma once

#include "core/model.h"
#include "core/params.h"
#include "ctrl/baseline.h"
#include "ctrl/controller.h"

namespace ctrl {

class Ndob : public Controller {
public:
  Ndob(const core::NominalModel &model, const core::GainParams &gains,
       const core::NdobParams &np, double dt)
      : model_(model), gains_(gains), np_(np), dt_(dt),
        ell_(np.X_inv / model.M_hat()) {}

  std::string name() const override { return "C3"; }
  void reset() override;
  void add_columns(core::Logger &log) override;
  double compute(const Measurement &m, const core::Ref &r) override;
  void update(double tau_applied) override;
  void log(core::Logger &log) const override;

  double ell() const { return ell_; }
  double z() const { return z_; }

private:
  core::NominalModel model_;
  core::GainParams gains_;
  core::NdobParams np_;
  double dt_, ell_;

  // state and the values of the current tick (logged)
  double z_ = 0.0;
  BaseTerms base_;
  Measurement m_;
  core::Ref r_;
  double z_used_ = 0, p_ = 0, d_hat_ = 0, tau_ = 0;
  double N_ = 0, F_obs_ = 0, tau_in_ = 0, zdot_ = 0;

  int c_e_ = -1, c_de_ = -1, c_G_ = -1, c_F_ = -1, c_base_ = -1;
  int c_z_ = -1, c_p_ = -1, c_dhat_ = -1, c_tauhat_ = -1, c_N_ = -1, c_Fobs_ = -1,
      c_in_ = -1, c_zdot_ = -1;
};

} // namespace ctrl
