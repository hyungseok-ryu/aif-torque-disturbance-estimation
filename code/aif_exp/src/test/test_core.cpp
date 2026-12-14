// Offline tests of stage S2 (no hardware): parameters, nominal model,
// reference trajectories, injected disturbance, logger and trial folder.
// Numbers marked "manuscript" are printed in material/first_submission/main.tex;
// "plan" in material/04_experiment_plan.md.

#include "core/logger.h"
#include "core/model.h"
#include "core/params.h"
#include "core/reference.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>

namespace fs = std::filesystem;
using namespace core;

static int failures = 0;

static void check(bool ok, const std::string &what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what.c_str());
  if (!ok)
    failures++;
}

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static std::string fmt(const char *f, double a, double b = 0, double c = 0) {
  char buf[200];
  std::snprintf(buf, sizeof(buf), f, a, b, c);
  return buf;
}

// Largest |numerical derivative - analytic derivative| of a trajectory.
static double deriv_err(const Trajectory &tr, bool vel, double t0, double t1) {
  const double h = 1e-5;
  double worst = 0.0;
  for (double t = t0 + 2 * h; t < t1 - 2 * h; t += 0.01) {
    const Ref a = tr.at(t - h), b = tr.at(t + h), c = tr.at(t);
    const double num = vel ? (b.pos - a.pos) / (2 * h) : (b.vel - a.vel) / (2 * h);
    worst = std::fmax(worst, std::fabs(num - (vel ? c.vel : c.acc)));
  }
  return worst;
}

int main() {
  const std::string cfg = std::string(AIF_SOURCE_DIR) + "/config/params.yaml";
  const fs::path tmp = fs::path(AIF_BINARY_DIR) / "test_tmp";
  fs::remove_all(tmp);
  fs::create_directories(tmp);

  std::printf("params: config/params.yaml against manuscript Table 1\n");
  Params p;
  try {
    p = load_params(cfg);
    check(true, "loaded " + cfg);
  } catch (const std::exception &e) {
    check(false, e.what());
    return 1;
  }
  check(p.rig.ifname == "can1" && p.rig.motor_id == 10 && p.rig.sensor_id == 0x01,
        "rig: can1, motor 10, sensor 0x01 (hex parsed)");
  check(near(p.dt, 0.002, 1e-15) && p.rig.torque_limit == 10.0, "dt = 2 ms, torque limit 10 N*m");
  check(p.model.m1 == 0.591 && p.model.L == 0.45 && p.model.c == 0.178,
        "m1 0.591, L 0.45, c 0.178 (2026-12-04, measured; T1 0.605, 0.45, 0.184)");
  check(near(p.model.M_hat, 0.591 * 0.45 * 0.45 / 3, 1e-15),
        fmt("M_hat = m1 L^2/3 = %.6f (T1 0.0408 with m1 0.605)", p.model.M_hat));
  check(p.gains.Kp == 100.0 && p.gains.Kd == 20.0 && p.ndob.X_inv == 1.0,
        "Kp 100, Kd 20, X^-1 1.0 (06_parameter_selection.md; T1 110, 20, 2.5)");
  check(p.friction.tau_c == 0.462 && p.friction.tau_s == 0.537 && p.friction.v_s == 0.216 &&
            p.friction.k_v == 0.0125,
        "friction 0.462 / 0.537 / 0.216 / 0.0125");
  check(near(p.aif.pi_s[0], std::exp(7.0), 1e-9) && near(p.aif.pi_s[1], std::exp(6.0), 1e-9) &&
            p.aif.pi_s[2] == 0.0,
        "Pi_s = diag(e^7, e^6, 0)");
  check(p.aif.pi_x[0] == 1.0 && p.aif.pi_x[1] == 1.0 && p.aif.pi_x[2] == 1.0, "Pi_x = I3");
  check(near(p.aif.pi_v[0], std::exp(4.0), 1e-9) && p.aif.pi_v[1] == 1.0 && p.aif.pi_v[2] == 1.0,
        "Pi_v = diag(e^4, 1, 1) (06; T1 e^2)");
  check(p.aif.da_s[0] == 1.0 && p.aif.da_s[1] == 1.0 && p.aif.da_s[2] == 0.0, "da s = (1, 1, 0)");
  check(p.aif.kappa_x == 0.2 && p.aif.kappa_v == 0.4 && p.aif.kappa_a == 0.2,
        "kappa_x 0.2, kappa_v 0.4, kappa_a 0.2 (06; T1 0.4)");
  {
    // a missing key must be an error that names the key
    std::ifstream in(cfg);
    std::string s((std::istreambuf_iterator<char>(in)), {}), line, out;
    std::istringstream ss(s);
    while (std::getline(ss, line)) {
      const size_t k = line.find_first_not_of(' ');
      if (k == std::string::npos || line.compare(k, 4, "eps:") != 0)  // drop only the key line
        out += line + "\n";
    }
    const std::string bad = (tmp / "bad.yaml").string();
    std::ofstream(bad) << out;
    std::string msg;
    try {
      load_params(bad);
    } catch (const std::exception &e) {
      msg = e.what();
    }
    check(msg.find("friction.eps") != std::string::npos, "missing key rejected: \"" + msg + "\"");
  }

  std::printf("derived values against the manuscript and the plan\n");
  const double M = p.model.M_hat, Kp = 110.0, Kd = 20.0;
  const double Xi = 2.5;  // T1 values, to compare with the numbers printed in the manuscript and plan
  // new values after the 2026-12-04 m1 change; manuscript / plan values in brackets
  check(near(M * Kp, 4.388, 0.001) && near(M * Kd, 0.798, 0.001),
        fmt("M_hat Kp = %.3f, M_hat Kd = %.3f (manuscript 4.49, 0.82)", M * Kp, M * Kd));
  check(near(Xi / M, 62.67, 0.01), fmt("X^-1 2.5: ell = X^-1 / M_hat = %.2f 1/s (manuscript 61.2)", Xi / M));
  check(near(M * Kp + Xi * Kd, 54.39, 0.01) && near(M * Kd + Xi, 3.298, 0.001) && near(Xi * Kp, 275, 1e-9),
        fmt("X^-1 2.5: NDOB equivalent PID P %.2f, D %.3f, I %.0f (plan 54.5, 3.32, 275)", M * Kp + Xi * Kd,
            M * Kd + Xi, Xi * Kp));

  std::printf("model: gravity and friction\n");
  const NominalModel mdl(p.model, p.friction);
  check(near(mdl.G(M_PI / 2), 0.591 * 9.81 * 0.178, 1e-12),
        fmt("G(pi/2) = m1 g c = %.4f N*m (plan: model value 1.09; first-submission logs 0.99-1.14)",
            mdl.G(M_PI / 2)));
  {
    double worst = 0;
    for (double th = -1.5; th <= 1.5; th += 0.01)
      worst = std::fmax(worst, std::fabs((mdl.G(th + 1e-6) - mdl.G(th - 1e-6)) / 2e-6 - mdl.dG(th)));
    check(worst < 1e-6, fmt("dG matches numerical derivative (max err %.1e)", worst));
  }
  auto sgn_model = [&](double v) {  // (6) with sgn
    const double a = std::fabs(v), r = a / p.friction.v_s;
    return (p.friction.tau_c + (p.friction.tau_s - p.friction.tau_c) * std::exp(-r * r) +
            p.friction.k_v * a) * (v > 0 ? 1.0 : -1.0);
  };
  check(p.friction.shape == FrictionParams::Shape::Ramp && p.friction.v0 == 0.04 &&
            p.friction.v1 == 0.08 && p.friction.scale == 1.0,
        "params: friction shape ramp, v0 0.04, v1 0.08, scale 1");
  for (int shape = 0; shape < 2; shape++) {
    FrictionParams fp = p.friction;
    fp.shape = shape == 0 ? FrictionParams::Shape::Ramp : FrictionParams::Shape::Tanh;
    const NominalModel m(p.model, fp);
    const char *nm = shape == 0 ? "ramp" : "tanh";
    double odd = 0, jump = 0;
    for (double v = -1.0; v <= 1.0; v += 1e-4) {
      odd = std::fmax(odd, std::fabs(m.F(-v) + m.F(v)));
      jump = std::fmax(jump, std::fabs(m.F(v + 1e-4) - m.F(v)));
    }
    check(m.F(0.0) == 0.0 && odd < 1e-12, std::string(nm) + ": F(0) = 0 and F is odd");
    check(jump < 0.0015, std::string(nm) + fmt(": F continuous, largest change over 1e-4 rad/s "
                                               "= %.5f N*m", jump));
    if (shape == 0) {
      // first two velocity codes (0.0122, 0.0366 rad/s) and the dead band edge give 0
      check(m.F(0.0122) == 0.0 && m.F(-0.0366) == 0.0 && m.F(0.04) == 0.0,
            "ramp: F = 0 for |v| <= 0.04 (velocity quantization never switches it on)");
      check(std::fabs(m.F(0.06) - 0.5 * sgn_model(0.06)) < 1e-12 && m.F(0.08) == sgn_model(0.08) &&
                m.F(-0.3) == sgn_model(-0.3),
            "ramp: half at 0.06, equal to the sgn model (6) for |v| >= 0.08");
    } else {
      const double r01 = m.F(0.1) / sgn_model(0.1);
      check(std::fabs(r01 - std::tanh(2.5)) < 1e-12 && m.F(0.0366) > 0.35,
            fmt("tanh: F(0.1) %.2f%% below (6); F(0.0366) = %.2f N*m (why V1 oscillated)",
                100 * (1 - r01), m.F(0.0366)));
    }
  }
  {
    FrictionParams fp = p.friction;
    fp.scale = 0.0;
    const NominalModel m(p.model, fp);
    check(m.F(0.5) == 0.0 && m.dF_moving(0.5) == 0.0, "scale 0 switches the compensation off");
  }
  {
    double worst = 0, vmin = 0, fmin = 1e9, vzero = 0;
    for (double v = 0.05; v <= 1.0; v += 0.001) {
      auto mag = [&](double x) {
        const double r = x / p.friction.v_s;
        return p.friction.tau_c + (p.friction.tau_s - p.friction.tau_c) * std::exp(-r * r) + p.friction.k_v * x;
      };
      worst = std::fmax(worst, std::fabs((mag(v + 1e-6) - mag(v - 1e-6)) / 2e-6 - mdl.dF_moving(v)));
      if (mdl.dF_moving(v) < fmin) { fmin = mdl.dF_moving(v); vmin = v; }
      if (vzero == 0 && v > vmin && mdl.dF_moving(v) > 0) vzero = v;
    }
    check(worst < 1e-6, fmt("F' (7) = slope of the moving branch (max err %.1e)", worst));
    check(near(fmin, -0.29, 0.005) && near(vmin, 0.15, 0.005) && near(vzero, 0.47, 0.01),
          fmt("F' minimum %.3f at %.3f rad/s, negative up to %.2f (manuscript -0.29, 0.15, 0.47)",
              fmin, vmin, vzero));
  }

  std::printf("reference trajectories\n");
  {
    const Trajectory s = Trajectory::sine(p.sine);
    check(near(s.duration(), 42.0, 1e-12), "sine: 5 x 8 s + 2 s hold = 42 s");
    check(near(s.at(2.0).pos, 1.0, 1e-12) && near(s.at(0).vel, 2 * M_PI / 8, 1e-12),
          "sine: theta_d(2 s) = 1 rad, theta_d'(0) = A w = 0.785 rad/s");
    check(deriv_err(s, true, 0, 40) < 1e-5 && deriv_err(s, false, 0, 40) < 1e-4,
          "sine: vel and acc match numerical derivatives");
    const Ref e = s.at(41.0);
    check(e.pos == 0 && e.vel == 0 && e.acc == 0, "sine: theta_d = 0 after the 5th cycle");
  }
  {
    const Trajectory st = Trajectory::step(p.step);
    check(near(st.duration(), 7.0, 1e-12), "step: 1 + 3 + 3 = 7 s");
    check(st.at(0.999).pos == 0 && st.at(1.0).pos == 1.0 && st.at(3.999).pos == 1.0 &&
              st.at(4.0).pos == 0 && st.at(6.9).pos == 0,
          "step: 0 until 1 s, 1 rad until 4 s, then 0");
    bool zero = true;
    for (double t = 0; t < 7; t += 0.001)
      zero = zero && st.at(t).vel == 0 && st.at(t).acc == 0;
    check(zero, "step: theta_d' = theta_d'' = 0 everywhere (set directly)");
  }
  {
    const Trajectory h = Trajectory::hold(p.hold);
    const Ref a = h.at(0), b = h.at(2.0 - 1e-9), c = h.at(2.0), mid = h.at(1.0);
    check(a.pos == 0 && a.vel == 0 && a.acc == 0, "hold: starts at rest");
    check(near(b.pos, 0.5, 1e-6) && near(b.vel, 0, 1e-6) && near(b.acc, 0, 1e-5) &&
              c.pos == 0.5 && c.vel == 0 && c.acc == 0,
          "hold: reaches 0.5 rad at 2 s with zero velocity and acceleration (continuous)");
    check(near(mid.vel, 1.875 * 0.5 / 2.0, 1e-12),
          fmt("hold: peak velocity %.3f rad/s at 1 s", mid.vel));
    check(deriv_err(h, true, 0, 2) < 1e-5 && deriv_err(h, false, 0, 2) < 1e-4,
          "hold: vel and acc match numerical derivatives");
  }
  {
    const Injection none = Injection::none(), e4 = Injection::e4(p.inj_step, p.inj_sine);
    check(none.at(7.0) == 0.0, "injection off: 0");
    check(e4.at(4.999) == 0 && e4.at(5.0) == 1.0 && e4.at(9.999) == 1.0 && e4.at(10.0) == 0,
          "E4 step: +1 N*m for 5 <= t < 10 s");
    check(near(e4.at(15.0), 0, 1e-12) && near(e4.at(15.5), -0.5, 1e-12) && e4.at(25.0) == 0,
          "E4 sine: 0.5 sin(2 pi 0.5 t) for 15 <= t < 25 s, starts at 0");
  }

  std::printf("logger and trial folder\n");
  {
    Logger lg;
    const int a = lg.column("a"), b = lg.column("b");
    bool dup = false;
    try { lg.column("a"); } catch (const std::logic_error &) { dup = true; }
    check(dup, "duplicate column rejected");
    lg.start(3);
    for (int i = 0; i < 5; i++) {
      lg.set(a, i);
      if (i != 1)
        lg.set(b, 10.0 * i);
      lg.commit();
    }
    check(lg.rows() == 3 && lg.dropped() == 2, "capacity 3: 3 rows kept, 2 counted as dropped");
    check(std::isnan(lg.value(1, b)), "unset entry stays NaN");
    const std::string csv = (tmp / "log.csv").string();
    check(lg.save_csv(csv, {"test comment"}), "CSV written");
    std::ifstream in(csv);
    std::string l0, l1, l2, l3;
    std::getline(in, l0); std::getline(in, l1); std::getline(in, l2); std::getline(in, l3);
    check(l0 == "# test comment" && l1 == "a,b" && l2 == "0,0" && l3 == "1,",
          "CSV content: comment, header, rows, empty field for NaN");
  }
  {
    std::string err;
    const std::string dir = create_trial_dir(tmp.string(), "T0001", &err);
    check(!dir.empty(), "trial folder created: " + dir);
    std::string err2;
    check(create_trial_dir(tmp.string(), "T0001", &err2).empty() &&
              err2.find("already exists") != std::string::npos,
          "existing trial folder is never reused");
    check(copy_file(cfg, dir + "/params.yaml") && load_params(dir + "/params.yaml").model.c == 0.178,
          "params.yaml copied and loadable");
    YAML::Node meta;
    meta["trial_id"] = "T0001";
    check(write_meta(dir + "/meta.yaml", meta), "meta.yaml written");
    const YAML::Node back = YAML::LoadFile(dir + "/meta.yaml");
    check(back["trial_id"].as<std::string>() == "T0001" &&
              back["code_hash"].as<std::string>().size() == 64,
          "meta.yaml has trial id and the 64-hex code hash");
  }

  fs::remove_all(tmp);
  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
