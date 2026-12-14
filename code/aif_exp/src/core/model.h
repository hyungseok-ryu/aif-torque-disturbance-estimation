// Nominal model shared by every controller and by the analysis (plan 3.5:
// one friction function for everything).
//   M_hat = m1 L^2 / 3                       (T1)
//   G_hat(theta) = m1 g c sin(theta)         (text below (2); payload excluded)
//   F(v) = scale [tau_c + (tau_s - tau_c) exp(-(v/v_s)^2) + k_v |v|] s(v)
//          s(v) replaces sgn(v) of (6) by a continuous function (params friction.shape):
//          ramp: 0 for |v| <= v0, linear to +-1 at v1 (continuous dead zone, default)
//          tanh: tanh(v/eps) (plan 3.5; limit cycle in V1, 2026-12-04)
//   F'(v) = k_v - 2 (tau_s - tau_c) |v| / v_s^2 exp(-(v/v_s)^2)
//          slope of the moving branch only, (7) (plan 3.4); used by AIF
//   N_hat = G_hat + F                         (10)
#pragma once

#include "core/params.h"

namespace core {

class NominalModel {
public:
  NominalModel(const ModelParams &m, const FrictionParams &f) : m_(m), f_(f) {}

  double M_hat() const { return m_.M_hat; }
  double G(double theta) const;        // gravity torque, N*m
  double dG(double theta) const;       // dG/dtheta, N*m/rad
  double F(double vel) const;          // friction torque, N*m
  double dF_moving(double vel) const;  // (7), N*m*s/rad
  double N(double theta, double vel) const { return G(theta) + F(vel); }

private:
  ModelParams m_;
  FrictionParams f_;
};

} // namespace core
