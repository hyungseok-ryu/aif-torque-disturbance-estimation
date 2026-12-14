#include "hw/rig.h"

#include "hw/rt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unistd.h>

namespace hw {

Rig::Rig(const RigConfig &cfg) : cfg_(cfg) {}

Rig::~Rig() { close(); }

bool Rig::open() {
  if (!motor_sock_.open(cfg_.ifname, {uint32_t(cfg_.motor_id)}, 100))
    return false;
  if (!sensor_sock_.open(cfg_.ifname, {cfg_.sensor_id}, 100))
    return false;
  running_ = true;
  motor_th_ = std::thread(&Rig::motor_rx_loop, this);
  sensor_th_ = std::thread(&Rig::sensor_rx_loop, this);
  return true;
}

void Rig::close() {
  if (enabled_)
    disable();
  running_ = false;
  if (motor_th_.joinable())
    motor_th_.join();
  if (sensor_th_.joinable())
    sensor_th_.join();
  motor_sock_.close();
  sensor_sock_.close();
}

bool Rig::write(const can_frame &f) {
  if (motor_sock_.write(f))
    return true;
  tx_fail_++;
  return false;
}

void Rig::enable() {
  write(ak_v2::special(cfg_.motor_id, ak_v2::kMotorOn));
  armed_ns_ = now_ns();
  enabled_ = true;
}

void Rig::disable() {
  send_torque(0.0);
  usleep(2000);
  write(ak_v2::special(cfg_.motor_id, ak_v2::kMotorOff));
  enabled_ = false;
}

bool Rig::set_zero() {
  if (enabled_) {
    std::fprintf(stderr, "[rig] set_zero refused: motor is enabled\n");
    return false;
  }
  return write(ak_v2::special(cfg_.motor_id, ak_v2::kSetZero));
}

double Rig::send_torque(double tau) {
  tau = std::fmax(-cfg_.torque_limit, std::fmin(cfg_.torque_limit, tau));
  ak_v2::Command cmd, sent;
  cmd.t = tau;
  write(ak_v2::encode_mit(cfg_.motor_id, cmd, lim_, &sent));
  return sent.t;
}

void Rig::send_position(double p_des, double kp, double kd) {
  ak_v2::Command cmd;
  cmd.p = p_des;
  cmd.kp = kp;
  cmd.kd = kd;
  write(ak_v2::encode_mit(cfg_.motor_id, cmd, lim_));
}

MotorSample Rig::motor() const {
  std::lock_guard<std::mutex> lk(m_mtx_);
  return motor_;
}

SensorSample Rig::sensor() const {
  std::lock_guard<std::mutex> lk(s_mtx_);
  return sensor_;
}

std::string Rig::check_safety(int64_t now) const {
  const MotorSample m = motor();
  const int64_t last = std::max<int64_t>(armed_ns_.load(), m.valid ? m.t_rx_ns : 0);
  if (now - last > int64_t(cfg_.watchdog_ms) * 1000000LL) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "no motor reply for %.1f ms (watchdog)",
                  (now - last) / 1e6);
    return buf;
  }
  if (!m.valid)
    return "";
  char buf[96];
  if (std::fabs(m.reply.pos) > cfg_.angle_limit) {
    std::snprintf(buf, sizeof(buf), "angle limit: |%.3f| > %.3f rad",
                  m.reply.pos, cfg_.angle_limit);
    return buf;
  }
  if (std::fabs(m.reply.vel) > cfg_.velocity_limit) {
    std::snprintf(buf, sizeof(buf), "velocity limit: |%.3f| > %.3f rad/s", m.reply.vel,
                  cfg_.velocity_limit);
    return buf;
  }
  if (m.reply.temp_c > cfg_.max_temp_c) {
    std::snprintf(buf, sizeof(buf), "driver temperature %d C", m.reply.temp_c);
    return buf;
  }
  if (m.reply.error != 0) {
    std::snprintf(buf, sizeof(buf), "driver error code %d", m.reply.error);
    return buf;
  }
  return "";
}

void Rig::emergency_stop() {
  send_torque(0.0);
  write(ak_v2::special(cfg_.motor_id, ak_v2::kMotorOff));
  enabled_ = false;
}

void Rig::motor_rx_loop() {
  make_realtime(cfg_.rx_prio, cfg_.rx_cpu);
  can_frame f;
  ak_v2::Reply r;
  while (running_) {
    if (motor_sock_.read(f) != 1)
      continue;
    const int64_t t = now_ns();
    if (drop_motor_rx_ || !ak_v2::decode_reply(f, cfg_.motor_id, lim_, r))
      continue;
    std::lock_guard<std::mutex> lk(m_mtx_);
    motor_.valid = true;
    motor_.reply = r;
    motor_.t_rx_ns = t;
    motor_.count++;
  }
}

void Rig::sensor_rx_loop() {
  make_realtime(cfg_.rx_prio, cfg_.rx_cpu);
  can_frame f;
  while (running_) {
    if (sensor_sock_.read(f) != 1)
      continue;
    const int64_t t = now_ns();
    if (f.can_dlc < 2)
      continue;
    // ATSB50-D84: big-endian raw, torque = raw / 50 - 500 N*m
    const uint16_t raw = uint16_t((f.data[0] << 8) | f.data[1]);
    std::lock_guard<std::mutex> lk(s_mtx_);
    sensor_.valid = true;
    sensor_.torque_raw = raw / 50.0 - 500.0;
    sensor_.t_rx_ns = t;
    sensor_.count++;
  }
}

} // namespace hw
