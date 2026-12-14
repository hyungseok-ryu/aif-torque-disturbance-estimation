// SimRig: a software stand-in for the rig, for testing the program path
// (loop order, logging, safety stops) without hardware. NOT a verification
// tool: the plan verifies the controllers on hardware only (plan, premises).
//
// Plant: I theta'' = tau - mgc sin(theta) - F(theta'), integrated with
// sub-steps over each control period. Like the real driver, the reply to the
// command of tick k carries the state at tick k and is read in tick k+1
// (one-sample delay). The "sensor" reports the link-side torque
// I theta'' + mgc sin(theta).
#pragma once

#include "hw/plant.h"
#include "hw/rig.h"

namespace hw {

struct SimParams {
  double inertia = 0.0399;  // kg m^2 (tests set it from params.yaml)
  double mgc = 1.032;       // N*m
  double tau_c = 0.462, tau_s = 0.537, v_s = 0.216, k_v = 0.0125, eps = 0.04;
  double dt = 0.002;        // control period (one plant step per command)
  int substeps = 20;
  double theta0 = 0.0;
};

class SimRig : public Plant {
public:
  SimRig(const RigConfig &cfg, const SimParams &sp);

  void enable() override { enabled_ = true; }
  void disable() override { send_torque(0.0); enabled_ = false; }
  bool enabled() const override { return enabled_; }
  double send_torque(double tau) override;
  void send_position(double p_des, double kp, double kd) override;
  MotorSample motor() const override { return motor_; }
  SensorSample sensor() const override { return sensor_; }
  std::string check_safety(int64_t now_ns) const override;
  void emergency_stop() override { enabled_ = false; }
  const RigConfig &config() const override { return cfg_; }

  double theta() const { return th_; }

private:
  // one control period with torque t_ff + kp (p_des - theta) - kd theta'
  double step(double t_ff, double p_des, double kp, double kd);
  RigConfig cfg_;
  SimParams sp_;
  bool enabled_ = false;
  double th_, w_ = 0.0, acc_ = 0.0;
  MotorSample motor_;
  SensorSample sensor_;
};

} // namespace hw
