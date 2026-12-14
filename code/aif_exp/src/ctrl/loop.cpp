#include "ctrl/loop.h"

#include "hw/rig.h"
#include "hw/rt.h"

#include <algorithm>
#include <cmath>

namespace ctrl {

LoopResult run_loop(hw::Plant &plant, Controller &ctrl, const core::Trajectory &traj,
                    const core::Injection &inj, core::Logger &log, const LoopOptions &opt,
                    const std::atomic<bool> *stop) {
  LoopResult res;
  const double lim = plant.config().torque_limit;
  const size_t n_ticks = size_t(std::ceil(traj.duration() / opt.dt - 1e-9));

  // --- log columns (plan 5); controller columns follow ---
  const int c_t = log.column("t");                  // k dt, s
  const int c_ta = log.column("t_actual");          // measured, s
  const int c_dt = log.column("dt_actual_us");
  const int c_th = log.column("theta");             // used by the controller
  const int c_dth = log.column("dtheta");
  const int c_thd = log.column("theta_d");
  const int c_dthd = log.column("dtheta_d");
  const int c_ddthd = log.column("ddtheta_d");
  const int c_raw = log.column("tau_raw");          // before the limit
  const int c_ctrl = log.column("tau_ctrl");        // after the limit
  const int c_sat = log.column("sat");              // 1 if |tau_raw| >= limit
  const int c_dinj = log.column("d_inj");
  const int c_mot = log.column("tau_motor");        // sat(tau_ctrl + d_inj)
  const int c_satm = log.column("sat_motor");       // 1 if the final clamp acted
  const int c_sent = log.column("tau_sent");        // as encoded (quantized)
  const int c_eff = log.column("effort");           // driver torque estimate
  const int c_temp = log.column("temp_c");
  const int c_mage = log.column("motor_age_us");
  const int c_mcnt = log.column("motor_count");
  const int c_sraw = log.column("sensor_raw");      // N*m, zero not removed
  const int c_sage = log.column("sensor_age_us");
  const int c_scnt = log.column("sensor_count");
  ctrl.add_columns(log);
  log.start(n_ticks + 8);

  ctrl.reset();
  if (opt.realtime)
    hw::make_realtime(opt.rt_prio, opt.rt_cpu);
  if (!plant.enabled())
    plant.enable();

  hw::PeriodicTimer timer(int64_t(std::llround(opt.dt * 1e9)));
  timer.start();
  const int64_t t0 = hw::now_ns();
  int64_t prev = t0;
  double sat_run = 0.0;

  for (size_t k = 0; k < n_ticks; k++) {
    if (opt.realtime)
      timer.wait();
    const int64_t now = hw::now_ns();
    if (stop && stop->load()) {
      res.stop_reason = "stopped by user";
      plant.disable();
      break;
    }

    // 1. measurement
    const hw::MotorSample m = plant.motor();
    const hw::SensorSample s = plant.sensor();
    const std::string unsafe = plant.check_safety(now);
    if (!unsafe.empty()) {
      plant.emergency_stop();
      res.stop_reason = unsafe;
      break;
    }
    if (!m.valid) {
      plant.emergency_stop();
      res.stop_reason = "no motor state at loop start";
      break;
    }
    const Measurement meas{m.reply.pos, m.reply.vel};

    // 2. reference
    const double t = double(k) * opt.dt;
    const core::Ref ref = traj.at(t);

    // 3.-5. controller
    const double tau_raw = ctrl.compute(meas, ref);
    if (!std::isfinite(tau_raw)) {
      plant.emergency_stop();
      res.stop_reason = "non-finite controller output";
      break;
    }
    const std::string sick = ctrl.health(meas);
    if (!sick.empty()) {
      plant.emergency_stop();
      res.stop_reason = sick;
      break;
    }
    const double tau_ctrl = std::clamp(tau_raw, -lim, lim);
    ctrl.update(tau_ctrl);

    // 6.-7. motor command
    const double d = inj.at(t);
    const double tau_motor = std::clamp(tau_ctrl + d, -lim, lim);
    const double tau_sent = plant.send_torque(tau_motor);

    // >= : the AIF limits its action itself (20), so |tau_raw| never exceeds lim
    const bool sat = std::fabs(tau_raw) >= lim;
    const bool sat_m = tau_motor != tau_ctrl + d;
    res.max_abs_tau_raw = std::max(res.max_abs_tau_raw, std::fabs(tau_raw));
    res.sat_ticks += sat;
    res.sat_motor_ticks += sat_m;
    sat_run = sat ? sat_run + opt.dt : 0.0;
    res.longest_sat_s = std::max(res.longest_sat_s, sat_run);
    if (k > 0)
      res.max_dt_us = std::max(res.max_dt_us, (now - prev) / 1e3);

    log.set(c_t, t);
    log.set(c_ta, (now - t0) / 1e9);
    log.set(c_dt, (now - prev) / 1e3);
    log.set(c_th, meas.theta);
    log.set(c_dth, meas.dtheta);
    log.set(c_thd, ref.pos);
    log.set(c_dthd, ref.vel);
    log.set(c_ddthd, ref.acc);
    log.set(c_raw, tau_raw);
    log.set(c_ctrl, tau_ctrl);
    log.set(c_sat, sat);
    log.set(c_dinj, d);
    log.set(c_mot, tau_motor);
    log.set(c_satm, sat_m);
    log.set(c_sent, tau_sent);
    log.set(c_eff, m.reply.torque);
    log.set(c_temp, m.reply.temp_c);
    log.set(c_mage, (now - m.t_rx_ns) / 1e3);
    log.set(c_mcnt, double(m.count));
    log.set(c_sraw, s.valid ? s.torque_raw : NAN);
    log.set(c_sage, s.valid ? (now - s.t_rx_ns) / 1e3 : NAN);
    log.set(c_scnt, double(s.count));
    ctrl.log(log);
    log.commit();
    res.ticks = k + 1;
    prev = now;

    if (sat_run > opt.sat_abort_s) {
      plant.emergency_stop();
      res.stop_reason = "saturation longer than " + std::to_string(opt.sat_abort_s) + " s";
      break;
    }
  }

  res.completed = res.stop_reason.empty();
  if (opt.disable_at_end && plant.enabled())
    plant.disable();
  return res;
}

} // namespace ctrl
