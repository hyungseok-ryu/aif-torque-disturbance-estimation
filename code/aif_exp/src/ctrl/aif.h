// C4: AIF-based controller, manuscript (13)-(20), Table 1.
//
// Generalized coordinates up to second order: mu_x = (mu_x, mu_x', mu_x''),
// mu_v = (mu_v, mu_v', mu_v''), sensory data s = (theta, theta', 0).
//   (13) g = mu_x
//   (14) f = (mu_v - G_hat(mu_x) - F(mu_x')) / M_hat
//   (15) eta = M_hat [theta_d'' + Kd (theta_d' - mu_x') + Kp (theta_d - mu_x)]
//              + G_hat(mu_x) + F(mu_x')
//   (16) eps_s = s - mu_x
//        eps_x = (0, mu_x'' - f, (G_hat' mu_x' + F' mu_x'' - mu_v') / M_hat)
//        eps_v = (eta - mu_v, -mu_v', -mu_v'')
//   (17) Free = 1/2 (eps_s' Pi_s eps_s + eps_x' Pi_x eps_x + eps_v' Pi_v eps_v)
//   (18) mu_x' = D mu_x - kappa_x dFree/dmu_x,  mu_v' = D mu_v - kappa_v dFree/dmu_v
//   (19) a'  = -kappa_a (pi_s0 eps_s0 + pi_s1 eps_s1)   (sensitivities 1, 1, 0)
//   (20) a_{k+1} = sat(a_k + dt a'), forward Euler with the fixed dt
// Gradients: local linearization of f, as in the first-submission code
// (decision S5-1): the G_hat'' and F'' terms of d eps_x / d mu_x are omitted.
// F' is the slope of the moving branch, (7). No precision switching and no
// belief clamp (plan 3.4). In each tick the beliefs and the action are updated
// from the latest measurement and the new action is sent (manuscript l. 259).
// The disturbance estimate is tau_hat_d = a - mu_v (21).
#pragma once

#include "core/model.h"
#include "core/params.h"
#include "ctrl/controller.h"

#include <Eigen/Dense>

namespace ctrl {

class Aif : public Controller {
public:
  Aif(const core::NominalModel &model, const core::GainParams &gains,
      const core::AifParams &ap, double dt, double torque_limit);

  std::string name() const override { return "C4"; }
  void reset() override;
  void add_columns(core::Logger &log) override;
  double compute(const Measurement &m, const core::Ref &r) override;
  void update(double) override {}  // the action is the state; nothing else to update
  void log(core::Logger &log) const override;
  std::string health(const Measurement &m) const override;  // non-finite, belief far from theta

  const Eigen::Vector3d &mu_x() const { return mx_; }
  const Eigen::Vector3d &mu_v() const { return mv_; }
  double action() const { return a_; }

private:
  core::NominalModel model_;
  core::GainParams gains_;
  core::AifParams ap_;
  double dt_, lim_;
  Eigen::Matrix3d Pi_s_, Pi_x_, Pi_v_;
  Eigen::Vector3d da_s_;

  // state
  Eigen::Vector3d mx_, mv_;
  double a_ = 0.0;

  // values of the current tick (logged): state used, errors, model terms
  Eigen::Vector3d mx_used_, mv_used_, es_, ex_, ev_;
  double a_raw_ = 0, adot_ = 0, eta_ = 0, f_ = 0, G_ = 0, F_ = 0, free_ = 0;

  int c_mx_[3], c_mv_[3], c_es_[3], c_ex_[3], c_ev_[3];
  int c_a_ = -1, c_araw_ = -1, c_adot_ = -1, c_eta_ = -1, c_f_ = -1, c_G_ = -1, c_F_ = -1,
      c_free_ = -1, c_tauhat_ = -1;
};

} // namespace ctrl
