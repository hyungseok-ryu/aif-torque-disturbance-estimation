// Controller interface. The loop (ctrl/loop.h) calls, once per tick, in the
// order of plan 3.2:
//   compute()  step 3: torque from (theta, theta') and the reference
//   update()   step 5: internal state update with the APPLIED torque, i.e.
//              after the +-10 N*m limit and WITHOUT the injected disturbance
//   log()      step 7
// Controllers never see the injected disturbance d_inj (plan E4).
#pragma once

#include "core/logger.h"
#include "core/reference.h"

#include <string>

namespace ctrl {

struct Measurement {
  double theta = 0.0;   // rad, raw encoder position (driver reply)
  double dtheta = 0.0;  // rad/s, raw encoder velocity (driver reply)
};

class Controller {
public:
  virtual ~Controller() = default;
  virtual std::string name() const = 0;            // "C1", "C3", "C4"
  virtual void reset() = 0;                        // fixed initial state (plan 4, step 4)
  virtual void add_columns(core::Logger &log) = 0; // before Logger::start
  virtual double compute(const Measurement &m, const core::Ref &r) = 0;
  virtual void update(double tau_applied) = 0;
  virtual void log(core::Logger &log) const = 0;
  // Safety only (not part of any control law): "" if the controller's internal
  // state is sane, otherwise the reason to stop. Checked after compute().
  virtual std::string health(const Measurement &) const { return ""; }
};

} // namespace ctrl
