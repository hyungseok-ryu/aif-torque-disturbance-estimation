// Reference trajectories (plan 2: E1 sine / step, E4 hold) and the injected
// disturbance of E4. t is the trial time in s (t = 0 at controller start).
#pragma once

#include "core/params.h"

#include <string>

namespace core {

struct Ref {
  double pos = 0.0, vel = 0.0, acc = 0.0;  // theta_d, theta_d', theta_d''
};

class Trajectory {
public:
  enum class Kind { Zero, Sine, Step, Hold };

  // theta_d = A sin(2 pi t / T) for `cycles` periods, then 0 for hold_after.
  static Trajectory sine(const SineRef &p);
  // 0 for hold_before, A for hold_high, 0 for hold_low; vel = acc = 0 set
  // directly (plan 3.1, manuscript: the jumps are not differentiated).
  static Trajectory step(const StepRef &p);
  // Quintic (minimum-jerk) move 0 -> target in move_time, then hold (E4).
  static Trajectory hold(const HoldRef &p);
  // theta_d = 0 for `duration` (return to zero, initial-condition wait).
  static Trajectory zero(double duration);

  Ref at(double t) const;
  double duration() const { return duration_; }
  Kind kind() const { return kind_; }
  std::string name() const;

private:
  Kind kind_ = Kind::Zero;
  double duration_ = 0.0;
  double a_ = 0.0;   // amplitude or target
  double t1_ = 0.0;  // sine: active time; step: rise time; hold: move time
  double t2_ = 0.0;  // step: fall time
  double w_ = 0.0;   // sine: angular frequency
};

// Torque added to the controller output in E4 (plan 3.2 step 6). Controllers
// never see it (plan E4 note): only the motor command includes it.
class Injection {
public:
  static Injection none() { return Injection(); }
  static Injection e4(const InjStep &step, const InjSine &sine);

  double at(double t) const;
  bool active() const { return on_; }

private:
  bool on_ = false;
  InjStep step_{};
  InjSine sine_{};
};

} // namespace core
