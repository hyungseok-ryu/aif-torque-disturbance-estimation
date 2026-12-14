// run_trial: one trial with one controller (stage S3 onward).
//
//   ./run_trial --ctrl C1 --traj step [--load L0] [--kp 27.5 --kd 10]
//               [--amp 0.1] [--cycles N] [--inject] [--note "..."]
//               [--trial-id ID] [--tare-s 2] [--yes] [--dry-run] [--no-save]
//               [--no-sensor] [--log-sub NAME]
//
// Sequence (hardware): print the configuration and wait for Enter (unless
// --yes) -> sensor zero with the motor off (mean over --tare-s) -> motor on
// with zero torque for 0.2 s to read the state and check the initial
// condition -> control loop (ctrl/loop.h) -> zero torque, motor off -> save
// <log root>/<date>/<trial id>/{data.csv, params.yaml, meta.yaml}. Aborted
// trials are saved too (plan 4: never delete a failed trial).
//
// --kp/--kd/--amp/--cycles override params.yaml for this trial only (V1 low
// gains, small steps); every override is written to meta.yaml.
// --dry-run uses SimRig instead of the hardware: software-path test only.
// --no-sensor runs without torque-sensor frames (control test while the sensor
// is out of order): no sensor zero, sensor columns NaN, saved under
// <log root>/nosensor/. Not for experiment trials (plan 4 needs the sensor).
// --log-sub NAME saves under <log root>/NAME/ (e.g. precheck: trials with the
// same ids as experiment trials that must not count as experiment trials).

#include "code_version.h"
#include "core/logger.h"
#include "core/model.h"
#include "core/params.h"
#include "core/reference.h"
#include "ctrl/baseline.h"
#include "ctrl/homing.h"
#include "ctrl/ident.h"
#include "ctrl/loop.h"
#include "ctrl/aif.h"
#include "ctrl/ndob.h"
#include "hw/rig.h"
#include "hw/rt.h"
#include "hw/sim_rig.h"

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};

struct Args {
  std::string params = std::string(AIF_SOURCE_DIR) + "/config/params.yaml";
  std::string ctrl = "C1", traj, load = "L0", note, trial_id, log_sub;
  double kp = NAN, kd = NAN, amp = NAN;
  int cycles = -1;
  bool inject = false, yes = false, dry = false, save = true, home = true, no_sensor = false;
  std::vector<std::pair<std::string, std::string>> sets;  // --set key=value
  double tare_s = NAN;  // default: params trial.tare_s
  double duration = NAN;  // ZERO only
};

void usage() {
  std::printf(
      "usage: run_trial --ctrl C1|C3|C4 --traj step|sine|hold|zero [options]\n"
      "       run_trial --ctrl ID [options]   open-loop multisine (params ident)\n"
      "       run_trial --ctrl ZERO --duration S [options]   zero torque record (E0-c drift)\n"
      "       run_trial --ctrl PULSE [options]   open-loop torque pulses (E0-c delay, params pulse)\n"
      "  --load L0|L1|L2     payload (params.yaml loads; recorded, not used by the controllers)\n"
      "  --kp X --kd X       override gains for this trial (V1)\n"
      "  --amp X             override step/sine amplitude or hold target [rad]\n"
      "  --cycles N          override number of sine cycles\n"
      "  --set KEY=VALUE     override any params.yaml value, e.g. friction.scale=0\n"
      "  --inject            add the E4 injected disturbance\n"
      "  --note TEXT         free note for meta.yaml\n"
      "  --trial-id ID       default: <HHMMSS>_<ctrl>_<traj>_<load>\n"
      "  --tare-s S          sensor zero time with zero torque (default params trial.tare_s)\n"
      "  --yes               do not wait for Enter\n"
      "  --dry-run           SimRig instead of hardware (software path only)\n"
      "  --no-save           do not write a trial folder\n"
      "  --no-home           skip the return to theta = 0 before the trial\n"
      "  --no-sensor         control test without torque-sensor frames (saved under nosensor/)\n"
      "  --log-sub NAME      save under <log root>/NAME/ instead of <log root>/\n"
      "  --params FILE       default: config/params.yaml\n");
}

Args parse(int argc, char **argv) {
  Args a;
  for (int i = 1; i < argc; i++) {
    const std::string k = argv[i];
    auto v = [&]() -> std::string {
      if (i + 1 >= argc) { usage(); std::exit(1); }
      return argv[++i];
    };
    if (k == "--params") a.params = v();
    else if (k == "--ctrl") a.ctrl = v();
    else if (k == "--traj") a.traj = v();
    else if (k == "--load") a.load = v();
    else if (k == "--kp") a.kp = std::stod(v());
    else if (k == "--kd") a.kd = std::stod(v());
    else if (k == "--amp") a.amp = std::stod(v());
    else if (k == "--cycles") a.cycles = std::stoi(v());
    else if (k == "--set") {
      const std::string kv = v();
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) { usage(); std::exit(1); }
      a.sets.push_back({kv.substr(0, eq), kv.substr(eq + 1)});
    }
    else if (k == "--inject") a.inject = true;
    else if (k == "--note") a.note = v();
    else if (k == "--trial-id") a.trial_id = v();
    else if (k == "--tare-s") a.tare_s = std::stod(v());
    else if (k == "--duration") a.duration = std::stod(v());
    else if (k == "--yes") a.yes = true;
    else if (k == "--dry-run") a.dry = true;
    else if (k == "--no-save") a.save = false;
    else if (k == "--no-home") a.home = false;
    else if (k == "--no-sensor") a.no_sensor = true;
    else if (k == "--log-sub") a.log_sub = v();
    else { usage(); std::exit(k == "--help" ? 0 : 1); }
  }
  if (a.traj.empty() && a.ctrl != "ID" && a.ctrl != "ZERO" && a.ctrl != "PULSE") { usage(); std::exit(1); }
  return a;
}

std::unique_ptr<ctrl::Controller> make_controller(const std::string &name,
                                                  const core::Params &p) {
  const core::NominalModel model(p.model, p.friction);
  if (name == "C1")
    return std::make_unique<ctrl::Baseline>(model, p.gains);
  if (name == "C3")
    return std::make_unique<ctrl::Ndob>(model, p.gains, p.ndob, p.dt);
  if (name == "C4")
    return std::make_unique<ctrl::Aif>(model, p.gains, p.aif, p.dt, p.rig.torque_limit);
  if (name == "ID")  // open-loop identification signal, not a controller
    return std::make_unique<ctrl::OpenLoopTorque>(p.ident, p.dt);
  if (name == "ZERO")  // zero torque record (E0-c drift), not a controller
    return std::make_unique<ctrl::ZeroTorque>();
  if (name == "PULSE")  // open-loop torque pulses (E0-c delay), not a controller
    return std::make_unique<ctrl::TorquePulses>(p.pulse, p.dt);
  return nullptr;
}

} // namespace

int main(int argc, char **argv) {
  const Args a = parse(argc, argv);
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });

  core::Params p;
  try {
    p = core::load_params(a.params, a.sets);
  } catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }

  // ---- overrides (recorded in meta.yaml) ----
  YAML::Node overrides(YAML::NodeType::Map);
  for (const auto &kv : a.sets)
    overrides[kv.first] = kv.second;
  if (!std::isnan(a.kp)) { p.gains.Kp = a.kp; overrides["gains.Kp"] = core::yaml_num(a.kp); }
  if (!std::isnan(a.kd)) { p.gains.Kd = a.kd; overrides["gains.Kd"] = core::yaml_num(a.kd); }
  if (!std::isnan(a.amp)) {
    if (a.traj == "step") { p.step.amplitude = a.amp; overrides["reference.step.amplitude"] = core::yaml_num(a.amp); }
    else if (a.traj == "sine") { p.sine.amplitude = a.amp; overrides["reference.sine.amplitude"] = core::yaml_num(a.amp); }
    else if (a.traj == "hold") { p.hold.target = a.amp; overrides["reference.hold.target"] = core::yaml_num(a.amp); }
  }
  if (a.cycles > 0) { p.sine.cycles = a.cycles; overrides["reference.sine.cycles"] = a.cycles; }

  core::Trajectory traj;
  if (a.ctrl == "ID") traj = core::Trajectory::zero(p.ident.duration);  // reference unused
  else if (a.ctrl == "ZERO") traj = core::Trajectory::zero(std::isnan(a.duration) ? 600.0 : a.duration);
  else if (a.ctrl == "PULSE") traj = core::Trajectory::zero(p.pulse.cycles * p.pulse.period);
  else if (a.traj == "step") traj = core::Trajectory::step(p.step);
  else if (a.traj == "sine") traj = core::Trajectory::sine(p.sine);
  else if (a.traj == "hold") traj = core::Trajectory::hold(p.hold);
  else if (a.traj == "zero") traj = core::Trajectory::zero(5.0);
  else { usage(); return 1; }
  const core::Injection inj =
      a.inject ? core::Injection::e4(p.inj_step, p.inj_sine) : core::Injection::none();

  if (!p.loads.count(a.load)) {
    std::fprintf(stderr, "unknown load %s (params.yaml loads)\n", a.load.c_str());
    return 1;
  }
  const core::Load load = p.loads.at(a.load);
  std::unique_ptr<ctrl::Controller> controller = make_controller(a.ctrl, p);
  if (!controller) {
    std::fprintf(stderr, "controller %s is not implemented yet\n", a.ctrl.c_str());
    return 1;
  }
  const std::string trial_id = !a.trial_id.empty()
      ? a.trial_id
      : core::local_time("%H%M%S") + "_" + a.ctrl + "_" + a.traj + "_" + a.load +
            (a.dry ? "_dry" : "");

  std::printf("run_trial  code %s%s%s\n", AIF_CODE_HASH_SHORT, a.dry ? "  [DRY RUN: SimRig]" : "",
              a.no_sensor ? "  [NO SENSOR: control test, not an experiment trial]" : "");
  std::printf("  trial %s: %s, %s (%.1f s), load %s%s\n", trial_id.c_str(), a.ctrl.c_str(),
              traj.name().c_str(), traj.duration(), a.load.c_str(), a.inject ? ", E4 injection" : "");
  std::printf("  Kp %.2f  Kd %.2f  M_hat %.4f  torque limit %.1f  angle limit %.2f rad\n",
              p.gains.Kp, p.gains.Kd, p.model.M_hat, p.rig.torque_limit, p.rig.angle_limit);
  for (const auto &kv : overrides)
    std::printf("  override %s = %s\n", kv.first.as<std::string>().c_str(),
                kv.second.as<std::string>().c_str());
  if (!a.yes && !a.dry) {
    std::printf("Link free, theta = 0 hanging still? Press Enter to start, Ctrl+C to cancel.\n");
    std::string line;
    if (!std::getline(std::cin, line) || g_stop)
      return 1;
  }

  // ---- trial folder first, so an aborted trial is still recorded ----
  std::string dir;
  if (a.save) {
    std::string err;
    const std::string root = a.dry ? p.log_root + "/dryrun"
                             : !a.log_sub.empty() ? p.log_root + "/" + a.log_sub
                             : a.no_sensor ? p.log_root + "/nosensor" : p.log_root;
    dir = core::create_trial_dir(root, trial_id, &err);
    if (dir.empty()) {
      std::fprintf(stderr, "%s\n", err.c_str());
      return 1;
    }
  }

  // ---- plant ----
  std::unique_ptr<hw::Plant> plant;
  hw::Rig *rig = nullptr;
  if (a.dry) {
    hw::SimParams sp;
    sp.dt = p.dt;
    sp.inertia = p.model.M_hat + load.mass * load.r * load.r;
    sp.mgc = (p.model.m1 * p.model.c + load.mass * load.r) * p.model.g;
    plant = std::make_unique<hw::SimRig>(p.rig, sp);
  } else {
    auto r = std::make_unique<hw::Rig>(p.rig);
    if (!r->open())
      return 1;
    rig = r.get();
    plant = std::move(r);
  }

  YAML::Node meta;
  meta["trial_id"] = trial_id;
  meta["controller"] = a.ctrl;
  meta["trajectory"] = traj.name();
  meta["load"] = a.load;
  meta["load_mass"] = core::yaml_num(load.mass);
  meta["load_r"] = core::yaml_num(load.r);
  meta["injection"] = a.inject ? "E4" : "none";
  meta["dry_run"] = a.dry;
  meta["sensor"] = a.no_sensor ? "absent" : "present";
  meta["log_sub"] = a.log_sub;
  meta["params_file"] = a.params;
  meta["overrides"] = overrides;
  meta["started_at"] = core::local_time("%Y-%m-%d %H:%M:%S");
  meta["note"] = a.note;
  if (auto *id = dynamic_cast<ctrl::OpenLoopTorque *>(controller.get())) {
    YAML::Node in;
    for (double f : id->freqs())
      in["freqs"].push_back(core::yaml_num(f));
    in["amplitude"] = core::yaml_num(id->amplitude());
    in["rms"] = core::yaml_num(id->rms());
    in["peak"] = core::yaml_num(id->peak());
    meta["ident"] = in;
  }
  if (a.ctrl == "PULSE") {
    YAML::Node pu;
    pu["amplitude"] = core::yaml_num(p.pulse.amplitude);
    pu["width"] = core::yaml_num(p.pulse.width);
    pu["period"] = core::yaml_num(p.pulse.period);
    pu["cycles"] = p.pulse.cycles;
    meta["pulse"] = pu;
  }

  std::string pre_fail;

  const double tare_s = std::isnan(a.tare_s) ? p.trial.tare_s : a.tare_s;
  meta["tare_s"] = core::yaml_num(tare_s);

  // ---- plan 4, step 1: return to theta = 0 (driver position PD) ----
  if (a.home) {
    std::printf("homing to theta = 0...\n");
    const ctrl::HomingResult h = ctrl::home(*plant, p.homing, p.dt, !a.dry, &g_stop);
    YAML::Node hm;
    hm["ok"] = h.ok;
    hm["reason"] = h.reason;
    hm["theta_start"] = core::yaml_num(h.theta_start);
    hm["theta_end"] = core::yaml_num(h.theta_end);
    hm["mean_speed"] = core::yaml_num(h.dtheta_mean_abs);
    hm["theta_range"] = core::yaml_num(h.theta_range);
    hm["duration"] = core::yaml_num(h.duration);
    meta["homing"] = hm;
    std::printf("  %s: theta %.4f -> %.4f rad in %.2f s\n", h.ok ? "ok" : h.reason.c_str(),
                h.theta_start, h.theta_end, h.duration);
    if (!h.ok)
      pre_fail = "homing failed: " + h.reason;
  }

  // ---- plan 4, steps 2-3: torque off (zero torque command), sensor zero over
  // tare_s with the noise of sensor, theta, theta' (R3-9, R4-9), then the
  // initial condition over the last init_hold (judged from the position) ----
  if (pre_fail.empty() && !g_stop) {
    if (!plant->enabled())
      plant->enable();
    hw::PeriodicTimer timer(int64_t(std::llround(p.dt * 1e9)));
    timer.start();
    const int n = int(std::llround(tare_s / p.dt));
    const int n_hold = int(std::llround(std::min(p.trial.init_hold, tare_s) / p.dt));
    std::vector<double> sens, th, dth;
    sens.reserve(size_t(tare_s * 1100));
    th.reserve(size_t(n));
    dth.reserve(size_t(n));
    uint64_t last = 0;
    for (int i = 0; i < n && !g_stop; i++) {
      if (!a.dry)
        timer.wait();
      plant->send_torque(0.0);
      const hw::SensorSample sm = plant->sensor();
      if (sm.valid && sm.count != last) {
        sens.push_back(sm.torque_raw);
        last = sm.count;
      }
      const hw::MotorSample mm = plant->motor();
      if (mm.valid) {
        th.push_back(mm.reply.pos);
        dth.push_back(mm.reply.vel);
      }
    }
    auto mean_std = [](const std::vector<double> &x, size_t from = 0) {
      double m = 0, v = 0;
      const size_t k = x.size() > from ? x.size() - from : 0;
      for (size_t i = from; i < x.size(); i++) m += x[i] / k;
      for (size_t i = from; i < x.size(); i++) v += (x[i] - m) * (x[i] - m) / k;
      return std::make_pair(m, std::sqrt(v));
    };
    const auto zs = mean_std(sens);
    const auto ts = mean_std(th), vs = mean_std(dth);
    meta["sensor_zero"] = core::yaml_num(a.dry ? 0.0 : a.no_sensor ? NAN : zs.first);
    meta["sensor_zero_std"] = core::yaml_num(a.dry ? 0.0 : a.no_sensor ? NAN : zs.second);
    meta["sensor_zero_samples"] = int(sens.size());
    YAML::Node rest;
    rest["theta_mean"] = core::yaml_num(ts.first);
    rest["theta_std"] = core::yaml_num(ts.second);
    rest["dtheta_mean"] = core::yaml_num(vs.first);
    rest["dtheta_std"] = core::yaml_num(vs.second);
    rest["sensor_std"] = core::yaml_num(a.no_sensor ? NAN : zs.second);
    meta["rest_noise"] = rest;  // noise at rest, before the trial (R4-9)
    // one sensor value is read per tick (the newest of ~2 frames), so at most n;
    // the check is that the sensor stays alive during the zero, not every tick
    if (!a.dry && !a.no_sensor && double(sens.size()) < 0.95 * n)
      pre_fail = "too few sensor frames for the zero (" + std::to_string(sens.size()) + ")";
    else if (int(th.size()) < n_hold || n_hold < 2)
      pre_fail = "no motor reply during the zero";
    else {
      const size_t from = th.size() - size_t(n_hold);
      double lo = 1e9, hi = -1e9, amax = 0;
      for (size_t i = from; i < th.size(); i++) {
        lo = std::min(lo, th[i]);
        hi = std::max(hi, th[i]);
        amax = std::max(amax, std::fabs(th[i]));
      }
      const double speed = std::fabs(th.back() - th[from]) / (double(n_hold) * p.dt);
      meta["start_theta"] = core::yaml_num(th.back());
      meta["start_dtheta"] = core::yaml_num(dth.back());
      meta["start_mean_speed"] = core::yaml_num(speed);
      meta["start_theta_range"] = core::yaml_num(hi - lo);
      if (amax >= p.trial.init_tol || speed >= p.trial.init_speed)
        pre_fail = "initial condition not met over the last " + std::to_string(p.trial.init_hold) +
                   " s: max |theta| " + std::to_string(amax) + " rad, mean speed " +
                   std::to_string(speed) + " rad/s (plan 4: < " + std::to_string(p.trial.init_tol) +
                   ", < " + std::to_string(p.trial.init_speed) + ")";
    }
    if (g_stop)
      pre_fail = "stopped by user";
    std::printf("zero: sensor %.3f N*m (std %.3f, %zu frames); theta std %.5f rad, dtheta std %.3f rad/s\n",
                zs.first, zs.second, sens.size(), ts.second, vs.second);
  }

  // ---- control loop ----
  core::Logger log;
  ctrl::LoopResult res;
  if (pre_fail.empty()) {
    ctrl::LoopOptions opt;
    opt.dt = p.dt;
    opt.realtime = !a.dry;
    std::printf("running...\n");
    res = ctrl::run_loop(*plant, *controller, traj, inj, log, opt, &g_stop);
  } else {
    res.stop_reason = pre_fail;
  }
  if (plant->enabled())
    plant->disable();
  usleep(20000);
  if (rig)
    rig->close();

  // ---- plan 4, step 5: quick check of the evaluation window ----
  double ev0 = NAN, ev1 = NAN;
  if (traj.kind() == core::Trajectory::Kind::Sine) {
    ev0 = (p.sine.eval_first - 1) * p.sine.period;
    ev1 = p.sine.eval_last * p.sine.period;
  } else if (traj.kind() == core::Trajectory::Kind::Step) {
    ev0 = p.step.hold_before;
    ev1 = p.step.hold_before + p.step.eval_window;
  }
  size_t ev_sat = 0, ev_n = 0;
  double ev_max = 0;
  if (!std::isnan(ev0) && log.rows()) {
    const int ct = log.index("t"), cs = log.index("sat"), cr = log.index("tau_raw");
    for (size_t i = 0; i < log.rows(); i++) {
      const double t = log.value(i, ct);
      if (t < ev0 || t >= ev1)
        continue;
      ev_n++;
      ev_sat += log.value(i, cs) > 0.5;
      ev_max = std::max(ev_max, std::fabs(log.value(i, cr)));
    }
  }

  // ---- summary ----
  double max_e = 0, sq = 0, last_e = NAN;
  const int ce = log.index("theta"), cd = log.index("theta_d");
  for (size_t i = 0; i < log.rows(); i++) {
    const double e = log.value(i, cd) - log.value(i, ce);
    max_e = std::max(max_e, std::fabs(e));
    sq += e * e;
    last_e = e;
  }
  const double rms_e = log.rows() ? std::sqrt(sq / log.rows()) : NAN;
  std::printf("%s: %s\n", res.completed ? "COMPLETED" : "STOPPED",
              res.completed ? "whole trajectory" : res.stop_reason.c_str());
  std::printf("  %zu ticks, max |tau_raw| %.2f N*m, saturated %zu ticks (longest %.3f s), "
              "motor clamp %zu ticks, max dt %.0f us\n",
              res.ticks, res.max_abs_tau_raw, res.sat_ticks, res.longest_sat_s,
              res.sat_motor_ticks, res.max_dt_us);
  std::printf("  tracking error: max %.4f rad, RMS %.4f rad, last %.4f rad\n", max_e, rms_e, last_e);

  // ---- save ----
  if (a.save) {
    YAML::Node r;
    r["completed"] = res.completed;
    r["stop_reason"] = res.stop_reason;
    r["ticks"] = res.ticks;
    r["max_abs_tau_raw"] = core::yaml_num(res.max_abs_tau_raw);
    r["sat_ticks"] = res.sat_ticks;
    r["longest_sat_s"] = core::yaml_num(res.longest_sat_s);
    r["sat_motor_ticks"] = res.sat_motor_ticks;
    r["max_dt_us"] = core::yaml_num(res.max_dt_us);
    r["log_rows_dropped"] = log.dropped();
    if (!std::isnan(ev0)) {
      YAML::Node ev;
      ev["from"] = core::yaml_num(ev0);
      ev["to"] = core::yaml_num(ev1);
      ev["ticks"] = ev_n;
      ev["sat_ticks"] = ev_sat;
      ev["max_abs_tau_raw"] = core::yaml_num(ev_max);
      ev["complete"] = res.completed || (res.ticks * p.dt >= ev1);
      r["eval_window"] = ev;
    }
    meta["result"] = r;
    meta["ended_at"] = core::local_time("%Y-%m-%d %H:%M:%S");
    const bool ok = log.save_csv(dir + "/data.csv",
                                 {"trial " + trial_id + ", code " + AIF_CODE_HASH,
                                  "zero of sensor_raw in meta.yaml (sensor_zero)"}) &&
                    core::copy_file(a.params, dir + "/params.yaml") &&
                    core::write_meta(dir + "/meta.yaml", meta);
    std::printf("%s %s\n", ok ? "saved" : "SAVE FAILED:", dir.c_str());
    if (!ok)
      return 2;
  }
  return res.completed ? 0 : 3;
}
