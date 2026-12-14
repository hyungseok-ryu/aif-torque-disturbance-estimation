#include "hw/rt.h"

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstring>

namespace hw {

bool make_realtime(int prio, int cpu) {
  bool ok = true;
  static std::atomic<bool> locked{false};
  if (!locked.exchange(true) && mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::perror("[rt] mlockall");
    ok = false;
  }
  sched_param sp{};
  sp.sched_priority = prio;
  if (int e = pthread_setschedparam(pthread_self(), SCHED_FIFO, &sp)) {
    std::fprintf(stderr, "[rt] SCHED_FIFO %d: %s (run with sudo)\n", prio,
                 std::strerror(e));
    ok = false;
  }
  if (cpu >= 0) {
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu, &cs);
    if (int e = pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs)) {
      std::fprintf(stderr, "[rt] affinity cpu %d: %s\n", cpu, std::strerror(e));
      ok = false;
    }
  }
  return ok;
}

void PeriodicTimer::start() {
  clock_gettime(CLOCK_MONOTONIC, &next_);
}

void PeriodicTimer::wait() {
  next_.tv_nsec += period_ns_;
  while (next_.tv_nsec >= 1000000000L) {
    next_.tv_nsec -= 1000000000L;
    next_.tv_sec++;
  }
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_, nullptr) ==
         EINTR) {
  }
}

} // namespace hw
