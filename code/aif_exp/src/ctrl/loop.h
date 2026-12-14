// The control loop of one trial, in the order of plan 3.2:
//   1. read theta, theta' (latest driver reply = reply to the previous command)
//   2. reference theta_d, theta_d', theta_d'' at t = k dt
//   3. tau_raw = controller output
//   4. tau_ctrl = sat(tau_raw)                       (+-torque_limit)
//   5. controller state update with tau_ctrl
//   6. tau_motor = sat(tau_ctrl + d_inj)             (d_inj = 0 unless E4)
//   7. send tau_motor, log every signal
// t = k dt is the trial time used by the reference and the injection (fixed
// step as in the manuscript); the measured time is logged as well.
// Stops early on: a safety stop of the plant, saturation |tau_raw| > limit for
// longer than sat_abort_s (plan 4 abort criterion), a non-finite torque, or the
// external stop flag.
#pragma once

#include "core/logger.h"
#include "core/reference.h"
#include "ctrl/controller.h"
#include "hw/plant.h"

#include <atomic>
#include <string>

namespace ctrl {

struct LoopOptions {
  double dt = 0.002;
  bool realtime = true;       // false: no timer, no RT priority (SimRig tests)
  int rt_prio = 80;
  int rt_cpu = 2;
  double sat_abort_s = 0.5;   // plan 4: abort on saturation longer than this
  bool disable_at_end = true; // zero torque + motor off when the loop ends
};

struct LoopResult {
  bool completed = false;     // ran the whole trajectory
  std::string stop_reason;    // empty if completed
  size_t ticks = 0;
  double max_abs_tau_raw = 0; // largest controller output before the limit
  size_t sat_ticks = 0;       // ticks with |tau_raw| >= limit
  double longest_sat_s = 0;
  size_t sat_motor_ticks = 0; // ticks where the final motor clamp acted
  double max_dt_us = 0;       // longest measured period
};

LoopResult run_loop(hw::Plant &plant, Controller &ctrl, const core::Trajectory &traj,
                    const core::Injection &inj, core::Logger &log, const LoopOptions &opt,
                    const std::atomic<bool> *stop = nullptr);

} // namespace ctrl
