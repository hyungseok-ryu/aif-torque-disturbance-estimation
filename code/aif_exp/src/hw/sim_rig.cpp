#include "hw/sim_rig.h"

#include "hw/rt.h"

#include <cmath>
#include <cstdio>

namespace hw {

SimRig::SimRig(const RigConfig &cfg, const SimParams &sp)
    : cfg_(cfg), sp_(sp), th_(sp.theta0) {
  sensor_.valid = true;
  sensor_.t_rx_ns = now_ns();
}

double SimRig::send_torque(double tau) {
  return step(tau, 0.0, 0.0, 0.0);
}

void SimRig::send_position(double p_des, double kp, double kd) {
  step(0.0, p_des, kp, kd);
}

double SimRig::step(double t_ff, double p_des, double kp, double kd) {
  t_ff = std::fmax(-cfg_.torque_limit, std::fmin(cfg_.torque_limit, t_ff));
  ak_v2::Command cmd, sent;
  cmd.t = t_ff;
  ak_v2::encode_mit(cfg_.motor_id, cmd, ak_v2::Limits{}, &sent);

  // reply to this command = state now (read by the loop in the next tick)
  motor_.valid = true;
  motor_.reply.id = cfg_.motor_id;
  motor_.reply.pos = th_;
  motor_.reply.vel = w_;
  motor_.reply.torque = enabled_ ? sent.t + kp * (p_des - th_) - kd * w_ : 0.0;
  motor_.t_rx_ns = now_ns();
  motor_.count++;

  const double h = sp_.dt / sp_.substeps;
  for (int i = 0; i < sp_.substeps; i++) {
    const double applied = enabled_ ? sent.t + kp * (p_des - th_) - kd * w_ : 0.0;
    const double a = std::fabs(w_), r = a / sp_.v_s;
    const double fr = (sp_.tau_c + (sp_.tau_s - sp_.tau_c) * std::exp(-r * r) + sp_.k_v * a) *
                      std::tanh(w_ / sp_.eps);
    acc_ = (applied - sp_.mgc * std::sin(th_) - fr) / sp_.inertia;
    w_ += h * acc_;
    th_ += h * w_;
  }
  sensor_.torque_raw = sp_.inertia * acc_ + sp_.mgc * std::sin(th_);
  sensor_.t_rx_ns = now_ns();
  sensor_.count += 2;  // 1 kHz sensor at a 500 Hz loop
  return sent.t;
}

std::string SimRig::check_safety(int64_t) const {
  char buf[96];
  if (motor_.valid && std::fabs(motor_.reply.pos) > cfg_.angle_limit) {
    std::snprintf(buf, sizeof(buf), "angle limit: |%.3f| > %.3f rad", motor_.reply.pos,
                  cfg_.angle_limit);
    return buf;
  }
  if (motor_.valid && std::fabs(motor_.reply.vel) > cfg_.velocity_limit) {
    std::snprintf(buf, sizeof(buf), "velocity limit: |%.3f| > %.3f rad/s", motor_.reply.vel,
                  cfg_.velocity_limit);
    return buf;
  }
  return "";
}

} // namespace hw
