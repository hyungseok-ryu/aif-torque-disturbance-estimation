// The test rig on one CAN bus: AK10-9 (V2, MIT mode) + ATSB50-D84 torque sensor.
//
// Two receive threads (motor replies, sensor frames) timestamp every frame on
// the monotonic clock and keep the latest sample. The control loop reads the
// latest samples once per tick and sends one command per tick, so the motor
// state used in tick k is the driver's reply to the command of tick k-1
// (one-sample delay, plan 3.7). Sensor frames arrive at 1 kHz; the latest one
// is used and the frame counter shows how many arrived since the last tick
// (plan 3.6: never read only one frame per tick).
#pragma once

#include "hw/ak_v2.h"
#include "hw/can_socket.h"
#include "hw/plant.h"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>

namespace hw {

struct RigConfig {
  std::string ifname = "can1";   // USB CANable (can0 = onboard CAN, unused)
  int motor_id = 10;             // AK10-9, V2 firmware
  uint32_t sensor_id = 0x01;     // ATSB50-D84
  double torque_limit = 10.0;    // N*m, final command clamp (manuscript)
  double angle_limit = 1.5;      // rad, |theta| beyond this stops the motor
  double velocity_limit = 6.0;   // rad/s, |theta'| beyond this stops the motor
  int watchdog_ms = 50;          // no motor reply for this long stops the motor
  double max_temp_c = 80.0;      // driver temperature limit
  int rx_prio = 70;              // SCHED_FIFO priority of the receive threads
  int rx_cpu = 3;                // CPU of the receive threads (-1 = any)
};

class Rig : public Plant {
public:
  explicit Rig(const RigConfig &cfg);
  ~Rig() override;  // disables the motor if enabled, stops the threads

  bool open();   // sockets + receive threads
  void close();

  void enable() override;   // motor on; arms the watchdog
  void disable() override;  // zero torque, then motor off
  bool set_zero();  // current position = 0 (only while disabled)
  bool enabled() const override { return enabled_; }

  // Pure torque command (p = v = kp = kd = 0). Clamped to +-torque_limit.
  // Returns the torque exactly as encoded in the frame (quantized).
  double send_torque(double tau) override;
  void send_position(double p_des, double kp, double kd) override;

  MotorSample motor() const override;
  SensorSample sensor() const override;

  // Returns "" if safe, otherwise the reason. Checks watchdog, angle,
  // temperature and driver error. Call once per tick while enabled.
  std::string check_safety(int64_t now_ns) const override;

  // Zero torque + motor off, used when check_safety fails.
  void emergency_stop() override;

  uint64_t tx_failures() const { return tx_fail_; }
  const RigConfig &config() const override { return cfg_; }

  // Test only: ignore motor replies from now on (exercises the watchdog).
  void debug_drop_motor_replies() { drop_motor_rx_ = true; }

private:
  void motor_rx_loop();
  void sensor_rx_loop();
  bool write(const can_frame &f);

  RigConfig cfg_;
  ak_v2::Limits lim_;
  CanSocket motor_sock_, sensor_sock_;
  std::thread motor_th_, sensor_th_;
  std::atomic<bool> running_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> drop_motor_rx_{false};
  std::atomic<int64_t> armed_ns_{0};
  std::atomic<uint64_t> tx_fail_{0};

  mutable std::mutex m_mtx_, s_mtx_;
  MotorSample motor_;
  SensorSample sensor_;
};

} // namespace hw
