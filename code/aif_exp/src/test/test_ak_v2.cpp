// Offline test of the AK V2 MIT codec (no hardware).
// Expected frames are taken from the CAN capture of 2026-12-02.

#include "hw/ak_v2.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace hw::ak_v2;

static int failures = 0;

static void check(bool ok, const char *what) {
  std::printf("  [%s] %s\n", ok ? "ok" : "FAIL", what);
  if (!ok)
    failures++;
}

static bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

static can_frame frame(uint32_t id, std::initializer_list<uint8_t> d) {
  can_frame f{};
  f.can_id = id;
  f.can_dlc = uint8_t(d.size());
  int i = 0;
  for (uint8_t b : d)
    f.data[i++] = b;
  return f;
}

int main() {
  const Limits lim;
  const double lsb_t = 2 * lim.t_max / 4095.0;

  std::printf("decode: reply captured on the rig\n");
  {
    Reply r;
    bool ok = decode_reply(frame(0x00A, {0x0A, 0x9B, 0x1A, 0x7F, 0xF7, 0xFF, 0x39, 0x00}),
                           10, lim, r);
    check(ok, "reply of motor 10 accepted");
    check(near(r.pos, 2.6470, 1e-3), "position 2.647 rad");
    check(near(r.vel, -0.0122, 1e-3), "velocity -0.012 rad/s");
    check(near(r.torque, -0.0159, 1e-3), "torque -0.016 N*m");
    check(r.temp_c == 17 && r.error == 0, "temperature 17 C, error 0");
    check(!decode_reply(frame(0x00A, {0x0B, 0x9B, 0x1A, 0x7F, 0xF7, 0xFF, 0x39, 0x00}),
                        10, lim, r),
          "reply with another motor id rejected");
    can_frame ext = frame(0x00A, {0x0A, 0, 0, 0, 0, 0, 0, 0});
    ext.can_id |= CAN_EFF_FLAG;
    check(!decode_reply(ext, 10, lim, r), "extended frame rejected");
  }

  std::printf("encode: zero-torque command\n");
  {
    Command sent;
    can_frame f = encode_mit(10, Command{}, lim, &sent);
    const uint8_t want[8] = {0x80, 0x00, 0x80, 0x00, 0x00, 0x00, 0x08, 0x00};
    check(f.can_id == 10 && f.can_dlc == 8, "id 10, dlc 8");
    check(std::memcmp(f.data, want, 8) == 0, "bytes 80 00 80 00 00 00 08 00 (rounded)");
    check(sent.kp == 0.0 && sent.kd == 0.0, "kp = kd = 0 exactly");
    check(near(sent.t, 0.0, lsb_t / 2 + 1e-12), "sent torque within 1/2 LSB of 0");
  }

  std::printf("encode: round trip and clamping\n");
  {
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(-10.0, 10.0);
    double worst = 0.0, mean_err = 0.0;
    const int n = 100000;
    for (int i = 0; i < n; i++) {
      Command c, sent;
      c.t = u(rng);
      encode_mit(10, c, lim, &sent);
      worst = std::fmax(worst, std::fabs(sent.t - c.t));
      mean_err += (sent.t - c.t) / n;
    }
    char msg[128];
    std::snprintf(msg, sizeof(msg), "max |sent - cmd| %.4f <= 1/2 LSB %.4f N*m", worst, lsb_t / 2);
    check(worst <= lsb_t / 2 + 1e-9, msg);
    std::snprintf(msg, sizeof(msg), "mean (sent - cmd) %.5f N*m ~ 0 (no truncation bias)", mean_err);
    check(std::fabs(mean_err) < lsb_t / 20, msg);

    Command big, sent;
    big.t = 100.0;
    encode_mit(10, big, lim, &sent);
    check(near(sent.t, lim.t_max, 1e-9), "torque clamped to +65 N*m by the codec");
  }

  std::printf("special frames\n");
  {
    can_frame f = special(10, kMotorOn);
    const uint8_t want[8] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFC};
    check(f.can_id == 10 && std::memcmp(f.data, want, 8) == 0, "motor on = FF..FC");
    check(special(10, kMotorOff).data[7] == 0xFD, "motor off = FF..FD");
    check(special(10, kSetZero).data[7] == 0xFE, "set zero = FF..FE");
  }

  std::printf("%s (%d failure%s)\n", failures ? "FAILED" : "PASSED", failures,
              failures == 1 ? "" : "s");
  return failures ? 1 : 0;
}
