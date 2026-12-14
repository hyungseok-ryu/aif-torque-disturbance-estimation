// CubeMars AK-series V2 firmware, MIT mode: CAN frame encoding/decoding.
//
// Command (standard ID = motor id, 8 bytes):
//   p 16 bit | v 12 bit | kp 12 bit | kd 12 bit | t_ff 12 bit
// The driver applies  tau = kp (p_des - p) + kd (v_des - v) + t_ff.
// Reply (standard ID = motor id, data[0] = motor id):
//   id | p 16 bit | v 12 bit | i (torque) 12 bit | temp + 40 | error
//
// Ranges are those of the AK10-9 with V2 firmware (verified on the rig
// 2026-12-02 and identical to the previous code): P +-12.5 rad, V +-50 rad/s,
// T +-65 N*m, Kp 0..500, Kd 0..5. Resolution: P 3.8e-4 rad, V 0.0244 rad/s,
// T 0.0317 N*m.
#pragma once

#include <linux/can.h>

#include <cstdint>

namespace hw::ak_v2 {

struct Limits {
  double p_max = 12.5;  // rad (symmetric)
  double v_max = 50.0;  // rad/s (symmetric)
  double t_max = 65.0;  // N*m (symmetric)
  double kp_max = 500.0;
  double kd_max = 5.0;
};

struct Command {
  double p = 0.0, v = 0.0, kp = 0.0, kd = 0.0, t = 0.0;
};

struct Reply {
  int id = 0;
  double pos = 0.0;    // rad
  double vel = 0.0;    // rad/s
  double torque = 0.0; // N*m, driver estimate from current ("effort")
  int temp_c = 0;      // driver temperature
  int error = 0;       // driver error code (0 = ok)
};

constexpr uint8_t kMotorOn = 0xFC;
constexpr uint8_t kMotorOff = 0xFD;
constexpr uint8_t kSetZero = 0xFE;

// Float <-> unsigned field. Rounds to the nearest code (the previous code
// truncated, which biased every command by -1/2 LSB).
uint32_t to_uint(double x, double lo, double hi, int bits);
double to_double(uint32_t u, double lo, double hi, int bits);

// Encodes an MIT command. If `sent` is given, it receives the command values
// exactly as the driver will decode them (after clamping and quantization).
can_frame encode_mit(int motor_id, const Command &cmd, const Limits &lim,
                     Command *sent = nullptr);

// Decodes a reply. Returns false if the frame is not a reply of `motor_id`.
bool decode_reply(const can_frame &frame, int motor_id, const Limits &lim,
                  Reply &out);

// Motor on / off / set zero (FF FF FF FF FF FF FF code).
can_frame special(int motor_id, uint8_t code);

} // namespace hw::ak_v2
