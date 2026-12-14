// Parameters loaded from config/params.yaml (plan 3.1: one file, no numbers in
// the code). Every key is required: a missing or malformed key is an error,
// never a silent default.
#pragma once

#include "hw/rig.h"

#include <array>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace core {

struct ModelParams {
  double g, m1, L, c;
  double M_hat;  // derived: m1 L^2 / 3 (T1)
};

struct FrictionParams {
  double tau_c, tau_s, v_s, k_v;
  enum class Shape { Ramp, Tanh } shape;  // continuous replacement of sgn(v) in (6)
  double v0, v1;                          // ramp: 0 below v0, 1 above v1
  double eps;                             // tanh width
  double scale;                           // 1 in experiments
};

struct GainParams {
  double Kp, Kd;
  bool friction_ff;  // true: F(theta_d') in tau_base; false: F(theta') as printed in (8)
};

struct NdobParams {
  double X_inv;
  bool friction_ff;  // true: F(theta_d') in N_hat; false: F(theta') as printed in (10)
  double z0;         // initial observer state
};

struct AifParams {
  std::array<double, 3> pi_s, pi_x, pi_v;  // precisions (diagonals), already exp()
  std::array<double, 3> da_s;              // action sensitivities
  double kappa_x, kappa_v, kappa_a;
  bool friction_ff;                        // F(theta_d') instead of F(mu_x') in f and eta
  std::array<double, 3> init_mu_x, init_mu_v;
  double init_a;
  double guard_belief;                     // safety stop only
};

struct SineRef {
  double amplitude, period;
  int cycles;
  double hold_after;
  int eval_first, eval_last;  // evaluated cycles (1-based, inclusive)
};

struct StepRef {
  double amplitude, hold_before, hold_high, hold_low;
  double eval_window;  // s after the rise
};

struct TrialParams {
  double tare_s, init_hold, init_tol, init_speed;
};

struct HoldRef {
  double target, move_time, duration;
};

struct InjStep {
  double t_on, t_off, amplitude;
};

struct InjSine {
  double t_on, t_off, amplitude, freq;
};

struct IdentParams {
  double f_min, f_max;
  int lines;
  double period, rms, max_peak, duration;
};

// E0-c command -> sensor delay: open-loop torque pulses (ctrl::TorquePulses)
struct PulseParams {
  double amplitude, width, period;
  int cycles;
};

struct Load {
  double mass = 0.0;  // kg
  double r = 0.0;     // m, axis to the payload centre of mass
};

struct HomingParams {
  double kp, kd, speed, settle, tol, vel_tol, timeout;
};

struct Params {
  std::string source_path;  // file the values were read from
  hw::RigConfig rig;
  double control_hz, dt;    // dt = 1 / control_hz, used by every integrator
  ModelParams model;
  FrictionParams friction;
  GainParams gains;
  NdobParams ndob;
  AifParams aif;
  SineRef sine;
  StepRef step;
  HoldRef hold;
  InjStep inj_step;
  InjSine inj_sine;
  HomingParams homing;
  TrialParams trial;
  IdentParams ident;
  PulseParams pulse;
  std::map<std::string, Load> loads;  // "L0", "L1", "L2"
  std::string log_root;
};

// Throws std::runtime_error naming the offending key. `sets` overrides values
// before parsing, as ("friction.scale", "0"); an unknown key is an error.
Params load_params(const std::string &path,
                   const std::vector<std::pair<std::string, std::string>> &sets = {});

} // namespace core
