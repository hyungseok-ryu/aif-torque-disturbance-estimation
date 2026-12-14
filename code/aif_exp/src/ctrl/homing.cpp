#include "ctrl/homing.h"

#include "hw/rt.h"

#include <cmath>
#include <deque>

namespace ctrl {

HomingResult home(hw::Plant &plant, const core::HomingParams &hp, double dt, bool realtime,
                  const std::atomic<bool> *stop) {
  HomingResult res;
  hw::PeriodicTimer timer(int64_t(std::llround(dt * 1e9)));
  if (!plant.enabled())
    plant.enable();
  timer.start();

  // current angle: zero torque until the first reply
  for (int i = 0; i < 50 && !plant.motor().valid; i++) {
    if (realtime)
      timer.wait();
    plant.send_torque(0.0);
  }
  if (!plant.motor().valid) {
    res.reason = "no motor reply";
    return res;
  }
  res.theta_start = plant.motor().reply.pos;

  // quintic move of the set point; peak speed of a quintic = 1.875 distance / T
  const double T = std::fmax(1.0, 1.875 * std::fabs(res.theta_start) / hp.speed);
  const size_t n_move = size_t(T / dt), n_settle = size_t(hp.settle / dt),
               n_max = size_t(hp.timeout / dt), n_win = size_t(0.5 / dt);
  // Rest is judged from the position: the driver velocity has a 0.0244 rad/s
  // resolution with a half-code offset, so even a link at rest reads a mean
  // |theta'| of about 0.04 rad/s. Mean speed over the window = |delta theta| / 0.5 s.
  std::deque<double> pos;
  for (size_t k = 0; k < n_max; k++) {
    if (realtime)
      timer.wait();
    if (stop && stop->load()) {
      res.reason = "stopped by user";
      break;
    }
    const std::string unsafe = plant.check_safety(hw::now_ns());
    if (!unsafe.empty()) {
      plant.emergency_stop();
      res.reason = unsafe;
      break;
    }
    double p = 0.0;
    if (k < n_move) {
      const double s = double(k) / double(n_move), s3 = s * s * s;
      p = res.theta_start * (1.0 - (10 * s3 - 15 * s3 * s + 6 * s3 * s * s));
    }
    plant.send_position(p, hp.kp, hp.kd);

    const hw::MotorSample m = plant.motor();
    res.theta_end = m.reply.pos;
    pos.push_back(m.reply.pos);
    if (pos.size() > n_win)
      pos.pop_front();
    if (k >= n_move + n_settle && pos.size() == n_win) {
      double lo = pos.front(), hi = pos.front();
      for (double x : pos) {
        lo = std::fmin(lo, x);
        hi = std::fmax(hi, x);
      }
      res.dtheta_mean_abs = std::fabs(pos.back() - pos.front()) / (double(n_win) * dt);
      res.theta_range = hi - lo;
      if (std::fabs(res.theta_end) < hp.tol && res.dtheta_mean_abs < hp.vel_tol &&
          res.theta_range < hp.tol) {
        res.ok = true;
        res.duration = double(k + 1) * dt;
        return res;
      }
    }
    res.duration = double(k + 1) * dt;
  }
  if (res.reason.empty())
    res.reason = "timeout: theta " + std::to_string(res.theta_end) + " rad, mean speed " +
                 std::to_string(res.dtheta_mean_abs) + " rad/s, range " +
                 std::to_string(res.theta_range) + " rad";
  return res;
}

} // namespace ctrl
