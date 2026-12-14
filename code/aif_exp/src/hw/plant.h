// What the control loop needs from the hardware. Implemented by hw::Rig (the
// real rig) and hw::SimRig (software-path tests only, never for results).
#pragma once

#include "hw/ak_v2.h"

#include <cstdint>
#include <string>

namespace hw {

struct RigConfig;

struct MotorSample {
  bool valid = false;            // at least one reply received
  ak_v2::Reply reply;            // position, velocity, effort, temp, error
  int64_t t_rx_ns = 0;           // receive time of this reply
  uint64_t count = 0;            // replies received so far
};

struct SensorSample {
  bool valid = false;
  double torque_raw = 0.0;       // N*m, raw/50 - 500 (no zero offset)
  int64_t t_rx_ns = 0;
  uint64_t count = 0;            // frames received so far
};

class Plant {
public:
  virtual ~Plant() = default;
  virtual void enable() = 0;
  virtual void disable() = 0;
  virtual bool enabled() const = 0;
  // Pure torque command, clamped to +-torque_limit. Returns the torque as
  // encoded (quantized).
  virtual double send_torque(double tau) = 0;
  // Driver-side position PD (MIT mode, t_ff = 0, v_des = 0), used only for
  // returning to theta = 0 between trials (homing), never by the controllers.
  virtual void send_position(double p_des, double kp, double kd) = 0;
  virtual MotorSample motor() const = 0;
  virtual SensorSample sensor() const = 0;
  // "" if safe, otherwise the reason.
  virtual std::string check_safety(int64_t now_ns) const = 0;
  virtual void emergency_stop() = 0;
  virtual const RigConfig &config() const = 0;
};

} // namespace hw
