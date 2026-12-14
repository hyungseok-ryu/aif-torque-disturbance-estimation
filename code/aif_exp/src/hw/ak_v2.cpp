#include "hw/ak_v2.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace hw::ak_v2 {

uint32_t to_uint(double x, double lo, double hi, int bits) {
  const double full = double((1u << bits) - 1u);
  x = std::clamp(x, lo, hi);
  return uint32_t(std::lround((x - lo) * full / (hi - lo)));
}

double to_double(uint32_t u, double lo, double hi, int bits) {
  const double full = double((1u << bits) - 1u);
  return double(u) * (hi - lo) / full + lo;
}

can_frame encode_mit(int motor_id, const Command &cmd, const Limits &lim,
                     Command *sent) {
  const uint32_t p = to_uint(cmd.p, -lim.p_max, lim.p_max, 16);
  const uint32_t v = to_uint(cmd.v, -lim.v_max, lim.v_max, 12);
  const uint32_t kp = to_uint(cmd.kp, 0.0, lim.kp_max, 12);
  const uint32_t kd = to_uint(cmd.kd, 0.0, lim.kd_max, 12);
  const uint32_t t = to_uint(cmd.t, -lim.t_max, lim.t_max, 12);

  can_frame f{};
  f.can_id = uint32_t(motor_id) & CAN_SFF_MASK;
  f.can_dlc = 8;
  f.data[0] = uint8_t(p >> 8);
  f.data[1] = uint8_t(p & 0xFF);
  f.data[2] = uint8_t(v >> 4);
  f.data[3] = uint8_t(((v & 0xF) << 4) | (kp >> 8));
  f.data[4] = uint8_t(kp & 0xFF);
  f.data[5] = uint8_t(kd >> 4);
  f.data[6] = uint8_t(((kd & 0xF) << 4) | (t >> 8));
  f.data[7] = uint8_t(t & 0xFF);

  if (sent) {
    sent->p = to_double(p, -lim.p_max, lim.p_max, 16);
    sent->v = to_double(v, -lim.v_max, lim.v_max, 12);
    sent->kp = to_double(kp, 0.0, lim.kp_max, 12);
    sent->kd = to_double(kd, 0.0, lim.kd_max, 12);
    sent->t = to_double(t, -lim.t_max, lim.t_max, 12);
  }
  return f;
}

bool decode_reply(const can_frame &f, int motor_id, const Limits &lim,
                  Reply &out) {
  if (f.can_id & (CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_ERR_FLAG))
    return false;
  if (f.can_dlc < 6 || f.data[0] != uint8_t(motor_id))
    return false;
  const uint32_t p = (uint32_t(f.data[1]) << 8) | f.data[2];
  const uint32_t v = (uint32_t(f.data[3]) << 4) | (f.data[4] >> 4);
  const uint32_t i = (uint32_t(f.data[4] & 0xF) << 8) | f.data[5];
  out.id = f.data[0];
  out.pos = to_double(p, -lim.p_max, lim.p_max, 16);
  out.vel = to_double(v, -lim.v_max, lim.v_max, 12);
  out.torque = to_double(i, -lim.t_max, lim.t_max, 12);
  out.temp_c = f.can_dlc >= 7 ? int(f.data[6]) - 40 : 0;
  out.error = f.can_dlc >= 8 ? int(f.data[7]) : 0;
  return true;
}

can_frame special(int motor_id, uint8_t code) {
  can_frame f{};
  f.can_id = uint32_t(motor_id) & CAN_SFF_MASK;
  f.can_dlc = 8;
  std::memset(f.data, 0xFF, 7);
  f.data[7] = code;
  return f;
}

} // namespace hw::ak_v2
