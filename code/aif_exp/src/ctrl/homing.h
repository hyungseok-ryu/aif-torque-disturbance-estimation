// Homing: bring the link to theta = 0 and at rest before a trial (plan 4,
// steps 1 and 3), the same way for every controller.
//
// Uses the driver's position PD (MIT kp, kd; t_ff = 0): the set point moves
// from the current angle to 0 along a quintic at a peak speed of `speed`, is
// held at 0 for `settle`, then held until, over the last 0.5 s, |theta| < tol,
// the mean speed |delta theta| / 0.5 s < vel_tol and the position range < tol
// (rest judged from the position: the driver velocity reads about 0.04 rad/s
// mean |theta'| even at rest), or the timeout. The motor stays enabled; the
// caller switches it off (torque off before the sensor zero, plan 4 step 2).
#pragma once

#include "core/params.h"
#include "hw/plant.h"

#include <atomic>
#include <string>

namespace ctrl {

struct HomingResult {
  bool ok = false;
  std::string reason;      // why it failed
  double theta_start = 0;  // rad
  double theta_end = 0;    // rad, last reply
  double dtheta_mean_abs = 0;  // rad/s, |delta theta| / 0.5 s over the last 0.5 s
  double theta_range = 0;      // rad, max - min over the last 0.5 s
  double duration = 0;     // s
};

HomingResult home(hw::Plant &plant, const core::HomingParams &hp, double dt, bool realtime,
                  const std::atomic<bool> *stop = nullptr);

} // namespace ctrl
