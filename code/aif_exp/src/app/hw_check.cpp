// hw_check: stage S1 hardware check with ZERO torque.
//
// Runs the 500 Hz loop on the rig with a zero torque command, records every
// tick and prints a summary judged against the S1 pass criteria of
// material/05_code_stages.md. Sends only: motor on, zero-torque MIT commands,
// motor off (and set-zero if --set-zero is given).
//
//   sudo ./hw_check [--sec 60] [--if can1] [--set-zero] [--csv out.csv]
//                   [--test-watchdog SEC] [--no-sensor]
//
// --no-sensor: run without torque-sensor frames (sensor out of order); the
// sensor lines of the summary are skipped.

#include "code_version.h"
#include "hw/rig.h"
#include "hw/rt.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

std::atomic<bool> g_stop{false};

struct Row {
  int64_t t_ns;       // tick time
  double dt_us;       // measured period
  double pos, vel, effort;
  int temp_c, error;
  uint64_t m_count, s_count;
  double m_age_us, s_age_us;
  double sensor_raw;
  double tau_sent;    // torque as encoded in the frame
};

struct Stats {
  double mean = 0, std = 0, min = 0, p50 = 0, p99 = 0, max = 0;
};

Stats stats(std::vector<double> x) {
  Stats s;
  if (x.empty())
    return s;
  for (double v : x)
    s.mean += v / x.size();
  for (double v : x)
    s.std += (v - s.mean) * (v - s.mean) / x.size();
  s.std = std::sqrt(s.std);
  std::sort(x.begin(), x.end());
  s.min = x.front();
  s.max = x.back();
  s.p50 = x[x.size() / 2];
  s.p99 = x[size_t(0.99 * (x.size() - 1))];
  return s;
}

std::string hist(const std::vector<int> &v) {
  std::map<int, int> h;
  for (int x : v)
    h[x]++;
  std::string out;
  for (auto &kv : h)
    out += std::to_string(kv.first) + ":" + std::to_string(kv.second) + " ";
  return out;
}

void usage(const char *p) {
  std::printf("usage: sudo %s [--sec 60] [--hz 500] [--if can1] [--set-zero]\n"
              "                [--csv FILE] [--test-watchdog SEC] [--no-sensor]\n", p);
}

} // namespace

int main(int argc, char **argv) {
  hw::RigConfig cfg;
  double sec = 60.0, hz = 500.0, wd_test_sec = -1.0;
  bool set_zero = false, no_sensor = false;
  std::string csv;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto next = [&]() -> const char * {
      if (i + 1 >= argc) { usage(argv[0]); std::exit(1); }
      return argv[++i];
    };
    if (a == "--sec") sec = std::atof(next());
    else if (a == "--hz") hz = std::atof(next());
    else if (a == "--if") cfg.ifname = next();
    else if (a == "--set-zero") set_zero = true;
    else if (a == "--csv") csv = next();
    else if (a == "--test-watchdog") wd_test_sec = std::atof(next());
    else if (a == "--no-sensor") no_sensor = true;
    else { usage(argv[0]); return a == "--help" ? 0 : 1; }
  }
  std::signal(SIGINT, [](int) { g_stop = true; });
  std::signal(SIGTERM, [](int) { g_stop = true; });

  std::printf("hw_check  code %s  if=%s motor=%d sensor=0x%02X  %.0f Hz  %.1f s"
              "  ZERO torque\n", AIF_CODE_HASH_SHORT, cfg.ifname.c_str(),
              cfg.motor_id, cfg.sensor_id, hz, sec);

  hw::Rig rig(cfg);
  if (!rig.open())
    return 1;
  const bool rt = hw::make_realtime(80, 2);

  usleep(500000);  // let sensor frames arrive
  if (!no_sensor && !rig.sensor().valid) {
    std::fprintf(stderr, "no torque-sensor frames on %s (ID 0x%02X)\n",
                 cfg.ifname.c_str(), cfg.sensor_id);
    return 1;
  }
  if (set_zero) {
    rig.set_zero();
    usleep(100000);
    std::printf("set zero sent\n");
  }

  std::vector<Row> rows;
  rows.reserve(size_t(hz * sec) + 16);
  std::string stop_reason;
  const int64_t period = int64_t(1e9 / hz);
  hw::PeriodicTimer timer(period);

  rig.enable();
  timer.start();
  const int64_t t0 = hw::now_ns();
  int64_t prev = t0;
  bool wd_dropped = false;
  while (!g_stop) {
    timer.wait();
    const int64_t now = hw::now_ns();
    if (now - t0 >= int64_t(sec * 1e9))
      break;
    if (wd_test_sec >= 0 && !wd_dropped && now - t0 >= int64_t(wd_test_sec * 1e9)) {
      rig.debug_drop_motor_replies();
      wd_dropped = true;
      std::printf("[test] ignoring motor replies from t = %.3f s\n", (now - t0) / 1e9);
    }

    const hw::MotorSample m = rig.motor();
    const hw::SensorSample s = rig.sensor();
    stop_reason = rig.check_safety(now);
    if (!stop_reason.empty()) {
      rig.emergency_stop();
      std::printf("[STOP] t = %.3f s: %s\n", (now - t0) / 1e9, stop_reason.c_str());
      break;
    }
    const double tau_sent = rig.send_torque(0.0);

    rows.push_back({now, (now - prev) / 1e3, m.reply.pos, m.reply.vel,
                    m.reply.torque, m.reply.temp_c, m.reply.error, m.count,
                    s.count, m.valid ? (now - m.t_rx_ns) / 1e3 : NAN,
                    s.valid ? (now - s.t_rx_ns) / 1e3 : NAN, s.valid ? s.torque_raw : NAN, tau_sent});
    prev = now;
  }
  if (rig.enabled())
    rig.disable();
  usleep(20000);
  rig.close();

  if (!csv.empty()) {
    FILE *f = std::fopen(csv.c_str(), "w");
    if (f) {
      std::fprintf(f, "# hw_check code_hash=%s if=%s hz=%.0f\n", AIF_CODE_HASH,
                   cfg.ifname.c_str(), hz);
      std::fprintf(f, "t_s,dt_us,pos,vel,effort,temp_c,error,motor_count,"
                      "sensor_count,motor_age_us,sensor_age_us,sensor_raw,tau_sent\n");
      for (const Row &r : rows)
        std::fprintf(f, "%.6f,%.1f,%.6f,%.5f,%.5f,%d,%d,%llu,%llu,%.1f,%.1f,%.3f,%.5f\n",
                     (r.t_ns - t0) / 1e9, r.dt_us, r.pos, r.vel, r.effort,
                     r.temp_c, r.error, (unsigned long long)r.m_count,
                     (unsigned long long)r.s_count, r.m_age_us, r.s_age_us,
                     r.sensor_raw, r.tau_sent);
      std::fclose(f);
      std::printf("saved %zu rows to %s\n", rows.size(), csv.c_str());
    }
  }

  // ---- summary (skip the first 10 ticks: motor-on transient) ----
  const size_t skip = std::min<size_t>(10, rows.size());
  std::vector<double> dt, m_age, s_age, s_raw, pos, vel, eff;
  std::vector<int> m_per, s_per;
  int max_temp = -100, any_err = 0;
  for (size_t i = skip; i < rows.size(); i++) {
    const Row &r = rows[i];
    dt.push_back(r.dt_us);
    m_age.push_back(r.m_age_us);
    s_age.push_back(r.s_age_us);
    s_raw.push_back(r.sensor_raw);
    pos.push_back(r.pos);
    vel.push_back(r.vel);
    eff.push_back(r.effort);
    m_per.push_back(int(r.m_count - rows[i - 1].m_count));
    s_per.push_back(int(r.s_count - rows[i - 1].s_count));
    max_temp = std::max(max_temp, r.temp_c);
    any_err |= r.error;
  }
  if (dt.empty()) {
    std::printf("no data\n");
    return 1;
  }
  const Stats Sdt = stats(dt), Sma = stats(m_age), Ssa = stats(s_age),
              Ssr = stats(s_raw), Sp = stats(pos), Sv = stats(vel), Se = stats(eff);
  const int missed = int(std::count(m_per.begin(), m_per.end(), 0));
  const int extra = int(std::count_if(m_per.begin(), m_per.end(), [](int x) { return x > 1; }));
  double s_mean = 0;
  for (int x : s_per) s_mean += double(x) / s_per.size();

  auto verdict = [](bool ok) { return ok ? "PASS" : "FAIL"; };
  std::printf("\n== hw_check summary (%zu ticks, %.1f s, RT %s, code %s) ==\n",
              dt.size(), dt.size() / hz, rt ? "on" : "OFF", AIF_CODE_HASH_SHORT);
  std::printf("loop period [us]   mean %.1f  std %.1f  min %.1f  p99 %.1f  max %.1f   [%s] std < 50\n",
              Sdt.mean, Sdt.std, Sdt.min, Sdt.p99, Sdt.max, verdict(Sdt.std < 50));
  std::printf("motor replies/tick %s  missed %d  extra %d   [%s] 1 per tick\n",
              hist(m_per).c_str(), missed, extra, verdict(missed == 0 && extra == 0));
  std::printf("motor sample age   p50 %.0f  p99 %.0f  max %.0f us\n", Sma.p50, Sma.p99, Sma.max);
  if (no_sensor) {
    std::printf("sensor             not used (--no-sensor), %llu frames seen\n",
                (unsigned long long)rows.back().s_count);
  } else {
    std::printf("sensor frames/tick %s mean %.3f   [%s] mean ~2 (1 kHz)\n", hist(s_per).c_str(),
                s_mean, verdict(std::fabs(s_mean - 2.0) < 0.05));
    std::printf("sensor sample age  p50 %.0f  p99 %.0f  max %.0f us   [%s] max < 2000\n",
                Ssa.p50, Ssa.p99, Ssa.max, verdict(Ssa.max < 2000));
    std::printf("sensor raw [N*m]   mean %.4f  std %.4f   [%s] std < 0.05 (spec 0.03)\n",
                Ssr.mean, Ssr.std, verdict(Ssr.std < 0.05));
  }
  std::printf("position [rad]     mean %.5f  std %.5f  (resolution 3.8e-4)\n", Sp.mean, Sp.std);
  std::printf("velocity [rad/s]   mean %.4f  std %.4f  (resolution 0.0244)\n", Sv.mean, Sv.std);
  std::printf("effort [N*m]       mean %.4f  std %.4f   torque sent %.4f N*m\n", Se.mean,
              Se.std, rows.back().tau_sent);
  std::printf("driver temp max %d C, error flags 0x%X, TX failures %llu\n", max_temp, any_err,
              (unsigned long long)rig.tx_failures());
  std::printf("stop: %s\n", stop_reason.empty() ? "normal end" : stop_reason.c_str());
  return 0;
}
