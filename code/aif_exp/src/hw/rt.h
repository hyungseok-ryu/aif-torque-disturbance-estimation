// Real-time helpers: one monotonic clock for everything, SCHED_FIFO, and an
// absolute-time periodic timer.
#pragma once

#include <time.h>

#include <cstdint>

namespace hw {

// CLOCK_MONOTONIC in ns. Every timestamp in the program uses this clock.
inline int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return int64_t(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

// Locks memory (once per process), sets SCHED_FIFO `prio` and pins the calling
// thread to `cpu` (-1 = no pinning). Returns false if any step failed
// (typically: not run with sudo); the program still runs, without RT.
bool make_realtime(int prio, int cpu);

// Fixed-period timer on absolute deadlines (no drift).
class PeriodicTimer {
public:
  explicit PeriodicTimer(int64_t period_ns) : period_ns_(period_ns) {}
  void start();      // first deadline = now + period
  void wait();       // sleeps until the next deadline
  int64_t period_ns() const { return period_ns_; }

private:
  int64_t period_ns_;
  timespec next_{};
};

} // namespace hw
