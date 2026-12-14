// Offline tests of stage S3 (no hardware). The loop runs on SimRig, which
// only exercises the software path (order of plan 3.2, logging, stops).

#include "core/logger.h"
#include "core/model.h"
#include "core/params.h"
#include "core/reference.h"
#include "ctrl/baseline.h"
#include "ctrl/aif.h"
#include "ctrl/homing.h"
#include "ctrl/ident.h"
#include "ctrl/loop.h"
#include "ctrl/ndob.h"
#include "hw/sim_rig.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace core;

static int failures = 0;

static void check(bool ok, const std::string &what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok)
    failures++;
}

static std::string fmt(const char *f, double a, double b = 0, double c = 0) {
  char buf[200];
  std::snprintf(buf, sizeof(buf), f, a, b, c);
  return buf;
}

// Reads a CSV written by Logger (comment lines start with '#').
static std::map<std::string, std::vector<double>> read_csv(const std::string &path) {
  std::ifstream in(path);
  std::string line;
  std::vector<std::string> names;
  std::map<std::string, std::vector<double>> cols;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#')
      continue;
    std::stringstream ss(line);
    std::string cell;
    if (names.empty()) {
      while (std::getline(ss, cell, ','))
        names.push_back(cell);
      continue;
    }
    for (size_t j = 0; j < names.size(); j++) {
      if (!std::getline(ss, cell, ','))
        cell.clear();
      cols[names[j]].push_back(cell.empty() ? NAN : std::stod(cell));
    }
  }
  return cols;
}

static hw::SimParams sim_params(const Params &p) {
  hw::SimParams sp;
  sp.dt = p.dt;
  sp.inertia = p.model.M_hat;
  sp.mgc = p.model.m1 * p.model.g * p.model.c;
  return sp;
}

int main() {
  const Params p = load_params(std::string(AIF_SOURCE_DIR) + "/config/params.yaml");
  const NominalModel model(p.model, p.friction);
  const fs::path tmp = fs::path(AIF_BINARY_DIR) / "test_tmp_ctrl";
  fs::remove_all(tmp);
  fs::create_directories(tmp);
  ctrl::LoopOptions opt;
  opt.dt = p.dt;
  opt.realtime = false;

  std::printf("C1: tau_base against (8)\n");
  {
    std::mt19937 rng(3);
    std::uniform_real_distribution<double> u(-1.5, 1.5);
    double worst = 0;
    for (int i = 0; i < 10000; i++) {
      const ctrl::Measurement m{u(rng), u(rng)};
      const Ref r{u(rng), u(rng), u(rng)};
      const ctrl::BaseTerms t = ctrl::tau_base(model, p.gains, m, r);
      const double want = p.model.M_hat * (r.acc + p.gains.Kp * (r.pos - m.theta) +
                                           p.gains.Kd * (r.vel - m.dtheta)) +
                          p.model.m1 * p.model.g * p.model.c * std::sin(m.theta) + model.F(r.vel);
      worst = std::fmax(worst, std::fabs(t.tau_base - want));
    }
    check(p.gains.friction_ff && worst < 1e-12,
          fmt("friction feedforward F(theta_d'): 10000 random inputs, max |diff| %.1e N*m", worst));
    core::GainParams gm = p.gains;
    gm.friction_ff = false;
    const ctrl::Measurement m{0.1, 0.3};
    const Ref r{0.2, -0.5, 0.0};
    check(ctrl::tau_base(model, gm, m, r).F == model.F(0.3) &&
              ctrl::tau_base(model, p.gains, m, r).F == model.F(-0.5),
          "friction_velocity measured uses theta', reference uses theta_d'");
  }

  std::printf("loop with C1 on SimRig: 0.3 rad step, gains 110 / 20 (V1 settings)\n");
  {
    Params q = p;
    // a low-gain 0.1 rad step cannot break away from static friction (PD 0.09 N*m
    // < 0.46 N*m), on the rig and in SimRig alike, so V1 uses 0.3 rad with full gains
    q.step.amplitude = 0.3;
    hw::SimRig sim(q.rig, sim_params(q));
    ctrl::Baseline c1(model, q.gains);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);  // first reply, as the pre-roll of run_trial
    const ctrl::LoopResult res =
        ctrl::run_loop(sim, c1, Trajectory::step(q.step), Injection::none(), log, opt);
    check(res.completed && res.ticks == 3500, fmt("completed, %.0f ticks (7 s)", double(res.ticks)));
    check(!sim.enabled(), "motor disabled at the end");
    const std::string csv = (tmp / "c1.csv").string();
    log.save_csv(csv, {});
    auto d = read_csv(csv);
    // tau_base recomputed from logged theta, dtheta and reference (S3 check)
    double worst = 0;
    for (size_t i = 0; i < d["t"].size(); i++) {
      const ctrl::Measurement m{d["theta"][i], d["dtheta"][i]};
      const Ref r{d["theta_d"][i], d["dtheta_d"][i], d["ddtheta_d"][i]};
      worst = std::fmax(worst, std::fabs(ctrl::tau_base(model, q.gains, m, r).tau_base -
                                         d["tau_base"][i]));
    }
    check(worst < 1e-6, fmt("tau_base recomputed from the CSV, max |diff| %.1e N*m", worst));
    // the step rises at t = 1 s; theta must move toward 0.3 rad (sign check) and stop
    // within the static-friction band |e| < tau_s / (M_hat Kp) = 0.12 rad
    const size_t i3 = size_t(3.9 / p.dt);
    check(d["theta"][i3] > 0.15 && std::fabs(d["theta"][i3] - 0.3) < 0.12,
          fmt("theta(3.9 s) = %.4f rad, moved toward the 0.3 rad target", d["theta"][i3]));
    bool order = true;
    for (size_t i = 0; i < d["t"].size(); i++) {
      const double raw = d["tau_raw"][i], ctl = d["tau_ctrl"][i], mot = d["tau_motor"][i];
      order = order && ctl == std::clamp(raw, -10.0, 10.0) && mot == ctl &&
              d["d_inj"][i] == 0.0 && raw == d["tau_base"][i];
    }
    check(order, "tau_raw = tau_base, tau_ctrl = sat(tau_raw), tau_motor = tau_ctrl, d_inj = 0");
    check(std::fabs(d["t"][1] - 0.002) < 1e-12 && d["t"].back() < 7.0, "t = k dt, 2 ms steps");
  }

  std::printf("loop: E4 injection reaches the motor only\n");
  {
    Params q = p;
    q.hold.duration = 12.0;
    hw::SimRig sim(q.rig, sim_params(q));
    ctrl::Baseline c1(model, q.gains);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    ctrl::run_loop(sim, c1, Trajectory::hold(q.hold), Injection::e4(q.inj_step, q.inj_sine),
                   log, opt);
    const std::string csv = (tmp / "e4.csv").string();
    log.save_csv(csv, {});
    auto d = read_csv(csv);
    // CSV values carry 9 significant digits, so compare with a tolerance
    double worst = 0, worst_raw = 0, dmax = 0;
    for (size_t i = 0; i < d["t"].size(); i++) {
      worst = std::fmax(worst, std::fabs(d["tau_motor"][i] -
                                         std::clamp(d["tau_ctrl"][i] + d["d_inj"][i], -10.0, 10.0)));
      worst_raw = std::fmax(worst_raw, std::fabs(d["tau_raw"][i] - d["tau_base"][i]));
      dmax = std::fmax(dmax, d["d_inj"][i]);
    }
    check(worst < 1e-6 && worst_raw == 0.0 && dmax == 1.0,
          fmt("tau_motor = sat(tau_ctrl + d_inj) (max |diff| %.1e), controller output excludes d_inj",
              worst));
  }

  std::printf("loop: stops\n");
  {
    Params q = p;
    hw::SimParams sp = sim_params(q);
    sp.inertia = 50.0;  // cannot follow the step -> long saturation
    q.gains.Kp = 5000.0;
    hw::SimRig sim(q.rig, sp);
    ctrl::Baseline c1(model, q.gains);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    const ctrl::LoopResult r =
        ctrl::run_loop(sim, c1, Trajectory::step(q.step), Injection::none(), log, opt);
    check(!r.completed && r.stop_reason.find("saturation") != std::string::npos &&
              std::fabs(r.longest_sat_s - 0.502) < 0.003 && !sim.enabled(),
          "saturation > 0.5 s stops the trial: \"" + r.stop_reason + "\" after " +
              fmt("%.3f s", r.longest_sat_s));
  }
  {
    hw::SimParams sp = sim_params(p);
    sp.theta0 = 1.6;
    hw::SimRig sim(p.rig, sp);
    ctrl::Baseline c1(model, p.gains);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    const ctrl::LoopResult r =
        ctrl::run_loop(sim, c1, Trajectory::zero(1.0), Injection::none(), log, opt);
    check(!r.completed && r.stop_reason.find("angle limit") != std::string::npos && r.ticks == 0,
          "angle limit stops before any command: \"" + r.stop_reason + "\"");
  }
  {
    hw::SimRig sim(p.rig, sim_params(p));
    ctrl::Baseline c1(model, p.gains);
    Logger log;
    std::atomic<bool> stop{true};
    sim.enable();
    sim.send_torque(0.0);
    const ctrl::LoopResult r =
        ctrl::run_loop(sim, c1, Trajectory::zero(1.0), Injection::none(), log, opt, &stop);
    check(!r.completed && r.stop_reason == "stopped by user" && !sim.enabled(), "user stop (Ctrl+C)");
  }

  std::printf("C3: NDOB (11)-(12) and the order of plan 3.2\n");
  {
    // hand recursion against the controller on random inputs, for both
    // observer friction velocities (params default: reference)
    check(p.ndob.friction_ff, "params: observer friction from theta_d' (ndob.friction_velocity reference)");
    for (int ff = 0; ff < 2; ff++) {
      core::NdobParams np = p.ndob;
      np.friction_ff = ff == 1;
      ctrl::Ndob c3(model, p.gains, np, p.dt);
      c3.reset();
      std::mt19937 rng(5);
      std::uniform_real_distribution<double> u(-1.0, 1.0);
      const double Xi = np.X_inv, ell = Xi / p.model.M_hat;
      double z = np.z0, worst = 0, worst_z = 0;
      for (int k = 0; k < 5000; k++) {
        const ctrl::Measurement m{u(rng), u(rng)};
        const Ref r{u(rng), u(rng), u(rng)};
        const double tau = c3.compute(m, r);
        const double pk = Xi * m.dtheta, d_hat = z + pk;
        const double want = ctrl::tau_base(model, p.gains, m, r).tau_base - d_hat;
        const double applied = std::clamp(tau, -10.0, 10.0);
        c3.update(applied);
        const double Fo = model.F(np.friction_ff ? r.vel : m.dtheta);
        z += p.dt * (-ell * z + ell * (model.G(m.theta) + Fo - applied - pk));
        worst = std::fmax(worst, std::fabs(tau - want));
        worst_z = std::fmax(worst_z, std::fabs(c3.z() - z));
      }
      check(worst < 1e-12 && worst_z < 1e-12,
            fmt(ff ? "observer F(theta_d'): 5000 random ticks, max |tau diff| %.1e, max |z diff| %.1e"
                   : "observer F(theta'):   5000 random ticks, max |tau diff| %.1e, max |z diff| %.1e",
                worst, worst_z));
      if (ff)
        check(std::fabs(c3.ell() - np.X_inv / p.model.M_hat) < 1e-12,
                fmt("ell = X^-1 / M_hat = %.2f 1/s", c3.ell()));
    }
  }
  {
    // saturation: the observer must receive the clamped torque, not tau_raw
    Params q = p;
    hw::SimParams sp = sim_params(q);
    sp.inertia = 5.0;  // slow plant -> the command saturates after the step
    hw::SimRig sim(q.rig, sp);
    ctrl::Ndob c3(model, q.gains, q.ndob, q.dt);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    ctrl::LoopOptions o = opt;
    o.sat_abort_s = 100.0;
    ctrl::run_loop(sim, c3, Trajectory::step(q.step), Injection::none(), log, o);
    const int craw = log.index("tau_raw"), cctl = log.index("tau_ctrl"), cin = log.index("tau_obs_in");
    size_t nsat = 0;
    bool ok = true;
    for (size_t i = 0; i < log.rows(); i++) {
      ok = ok && log.value(i, cin) == log.value(i, cctl);
      nsat += std::fabs(log.value(i, craw)) > 10.0;
    }
    check(ok && nsat > 100, fmt("observer input = tau_ctrl (after the limit) in all ticks, "
                                "%.0f saturated ticks", double(nsat)));
  }
  {
    // integral action with a constant payload (software version of V3)
    Params q = p;
    hw::SimParams sp = sim_params(q);
    const core::Load L1 = q.loads.at("L1");
    sp.inertia += L1.mass * L1.r * L1.r;
    sp.mgc += L1.mass * q.model.g * L1.r;
    double ess[2];
    for (int which = 0; which < 2; which++) {
      hw::SimRig sim(q.rig, sp);
      ctrl::Baseline c1(model, q.gains);
      ctrl::Ndob c3(model, q.gains, q.ndob, q.dt);
      ctrl::Controller &c = which ? static_cast<ctrl::Controller &>(c3) : c1;
      Logger log;
      sim.enable();
      sim.send_torque(0.0);
      ctrl::run_loop(sim, c, Trajectory::step(q.step), Injection::none(), log, opt);
      const int ce = log.index("e");
      double sum = 0;
      int n = 0;
      for (size_t i = size_t(3.5 / q.dt); i < size_t(4.0 / q.dt); i++, n++)
        sum += std::fabs(log.value(i, ce));
      ess[which] = sum / n;
    }
    check(ess[1] < 0.01 && ess[0] > 0.05,
          fmt("SimRig + L1, 1 rad step, e_ss (last 0.5 s at the top): C1 %.4f, C3 %.4f rad",
              ess[0], ess[1]));
  }

  std::printf("C4: AIF (13)-(20) against a scalar hand implementation\n");
  {
    const core::AifParams ap = p.aif;
    ctrl::Aif c4(model, p.gains, ap, p.dt, 10.0);
    c4.reset();
    const double M = p.model.M_hat, Kp = p.gains.Kp, Kd = p.gains.Kd, dt = p.dt;
    const double ps0 = ap.pi_s[0], ps1 = ap.pi_s[1], ps2 = ap.pi_s[2];
    const double px1 = ap.pi_x[1], px2 = ap.pi_x[2];
    const double pv0 = ap.pi_v[0], pv1 = ap.pi_v[1], pv2 = ap.pi_v[2];
    double x0 = 0, x1 = 0, x2 = 0, v0 = 0, v1 = 0, v2 = 0, a = 0;
    std::mt19937 rng(9);
    std::uniform_real_distribution<double> u(-0.3, 0.3);
    double worst_a = 0, worst_x = 0, worst_v = 0;
    for (int k = 0; k < 3000; k++) {
      const ctrl::Measurement m{x0 + u(rng), x1 + 2 * u(rng)};
      const Ref r{u(rng), u(rng), u(rng)};
      const double out = c4.compute(m, r);
      // (14)-(16)
      const double G = model.G(x0), Gp = model.dG(x0), F = model.F(x1), Fp = model.dF_moving(x1);
      const double f = (v0 - G - F) / M;
      const double eta = M * (r.acc + Kd * (r.vel - x1) + Kp * (r.pos - x0)) + G + F;
      const double es0 = m.theta - x0, es1 = m.dtheta - x1, es2 = -x2;
      const double ex1 = x2 - f, ex2 = (Gp * x1 + Fp * x2 - v1) / M;
      const double ev0 = eta - v0, ev1 = -v1, ev2 = -v2;
      // dFree/dmu, local linearization (written out per component)
      const double gx0 = (Gp / M) * px1 * ex1 - ps0 * es0 + (-M * Kp + Gp) * pv0 * ev0;
      const double gx1 = (Fp / M) * px1 * ex1 + (Gp / M) * px2 * ex2 - ps1 * es1 +
                         (-M * Kd + Fp) * pv0 * ev0;
      const double gx2 = px1 * ex1 + (Fp / M) * px2 * ex2 - ps2 * es2;
      const double gv0 = -(1 / M) * px1 * ex1 - pv0 * ev0;
      const double gv1 = -(1 / M) * px2 * ex2 - pv1 * ev1;
      const double gv2 = -pv2 * ev2;
      // (18)-(20)
      const double nx0 = x0 + dt * (x1 - ap.kappa_x * gx0), nx1 = x1 + dt * (x2 - ap.kappa_x * gx1),
                   nx2 = x2 + dt * (0 - ap.kappa_x * gx2);
      const double nv0 = v0 + dt * (v1 - ap.kappa_v * gv0), nv1 = v1 + dt * (v2 - ap.kappa_v * gv1),
                   nv2 = v2 + dt * (0 - ap.kappa_v * gv2);
      a = std::clamp(a + dt * (-ap.kappa_a * (ps0 * es0 + ps1 * es1)), -10.0, 10.0);
      x0 = nx0; x1 = nx1; x2 = nx2; v0 = nv0; v1 = nv1; v2 = nv2;
      worst_a = std::fmax(worst_a, std::fabs(out - a));
      worst_x = std::fmax(worst_x, (c4.mu_x() - Eigen::Vector3d(x0, x1, x2)).cwiseAbs().maxCoeff());
      worst_v = std::fmax(worst_v, (c4.mu_v() - Eigen::Vector3d(v0, v1, v2)).cwiseAbs().maxCoeff());
    }
    check(worst_a < 1e-9 && worst_x < 1e-9 && worst_v < 1e-9,
          fmt("3000 ticks: max |a diff| %.1e, |mu_x diff| %.1e, |mu_v diff| %.1e", worst_a, worst_x,
              worst_v));
  }
  {
    // closed loop on SimRig with L1: sign check, no divergence
    Params q = p;
    hw::SimParams sp = sim_params(q);
    const core::Load L1 = q.loads.at("L1");
    sp.inertia += L1.mass * L1.r * L1.r;
    sp.mgc += L1.mass * q.model.g * L1.r;
    q.step.amplitude = 0.3;
    hw::SimRig sim(q.rig, sp);
    ctrl::Aif c4(model, q.gains, q.aif, q.dt, q.rig.torque_limit);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    const ctrl::LoopResult r = ctrl::run_loop(sim, c4, Trajectory::step(q.step), Injection::none(), log, opt);
    const int ct = log.index("theta");
    const double th = log.value(size_t(3.9 / q.dt), ct);
    check(r.completed && std::fabs(th - 0.3) < 0.03,
          fmt("SimRig + L1, 0.3 rad step: completed, theta(3.9 s) = %.4f rad", th) + ", stop: " +
              (r.completed ? "none" : r.stop_reason));
  }
  {
    // safety: belief far from the measurement stops the trial (guard, not control law)
    // (pi_s0 = e^7 pulls the belief to theta by ~44 % in one tick, so start 1 rad off)
    core::AifParams ap = p.aif;
    ap.init_mu_x = {1.0, 0.0, 0.0};
    ap.guard_belief = 0.1;  // the test is about the guard, not about the parameter values
    hw::SimRig sim(p.rig, sim_params(p));
    ctrl::Aif c4(model, p.gains, ap, p.dt, p.rig.torque_limit);
    Logger log;
    sim.enable();
    sim.send_torque(0.0);
    const ctrl::LoopResult r = ctrl::run_loop(sim, c4, Trajectory::zero(1.0), Injection::none(), log, opt);
    check(!r.completed && r.stop_reason.find("belief diverged") != std::string::npos && !sim.enabled(),
          "belief guard stops: \"" + r.stop_reason + "\"");
  }
  {
    // safety: an action held at the limit (|tau_raw| == limit) stops after 0.5 s
    Params q = p;
    hw::SimParams sp = sim_params(q);
    sp.inertia = 50.0;
    q.aif.guard_belief = 100.0;  // isolate the saturation stop
    ctrl::Aif c4(model, q.gains, q.aif, q.dt, 2.0);
    q.rig.torque_limit = 2.0;
    hw::SimRig sim2(q.rig, sp);
    Logger log;
    sim2.enable();
    sim2.send_torque(0.0);
    const ctrl::LoopResult r = ctrl::run_loop(sim2, c4, Trajectory::step(q.step), Injection::none(), log, opt);
    check(!r.completed && r.stop_reason.find("saturation") != std::string::npos,
          "AIF held at the limit stops: \"" + r.stop_reason + "\"");
  }

  std::printf("homing on SimRig (software path)\n");
  {
    hw::SimParams sp = sim_params(p);
    sp.theta0 = 0.3;
    hw::SimRig sim(p.rig, sp);
    const ctrl::HomingResult h = ctrl::home(sim, p.homing, p.dt, false);
    check(h.ok && std::fabs(h.theta_end) < p.homing.tol && sim.enabled(),
          fmt("from 0.3 rad: ok, theta_end %.5f rad after %.2f s, motor left enabled", h.theta_end,
              h.duration));
    hw::SimParams sp2 = sim_params(p);
    sp2.theta0 = 0.3;
    hw::SimRig sim2(p.rig, sp2);
    core::HomingParams hp = p.homing;
    hp.timeout = 0.5;  // too short for the move
    const ctrl::HomingResult h2 = ctrl::home(sim2, hp, p.dt, false);
    check(!h2.ok && h2.reason.find("timeout") != std::string::npos, "timeout reported: " + h2.reason);
  }

  std::printf("PULSE: E0-c torque pulses\n");
  {
    const ctrl::TorquePulses tp(p.pulse, p.dt);
    const double A = p.pulse.amplitude, w = p.pulse.width, half = p.pulse.period / 2;
    const double lead = (half - w) / 2;
    int n_pos = 0, n_neg = 0, bad = 0;
    double prev = 0;
    int edges_up = 0;
    for (int k = 0; k < int(std::llround(tp.duration() / p.dt)); k++) {
      const double t = k * p.dt, u = tp.value(t);
      const long i = long(std::floor(t / half + 1e-9));
      const double s = t - i * half;
      const bool in = s >= lead - 1e-9 && s < lead + w - 1e-9;
      const double want = in ? (i % 2 == 0 ? A : -A) : 0.0;
      bad += std::fabs(u - want) > 1e-12;
      n_pos += u > 0;
      n_neg += u < 0;
      edges_up += (u > 0 && prev <= 0);
      prev = u;
    }
    const int per = int(std::llround(w / p.dt));
    check(bad == 0, "pulse value matches the definition at every tick");
    check(n_pos == p.pulse.cycles * per && n_neg == p.pulse.cycles * per,
          fmt("%.0f positive and %.0f negative ticks (want cycles x width / dt)", n_pos, n_neg));
    check(edges_up == p.pulse.cycles, fmt("%.0f positive pulses", edges_up));
    check(tp.value(0.0) == 0.0 && tp.value(tp.duration() - p.dt) == 0.0, "zero at start and end");
  }

  fs::remove_all(tmp);
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
