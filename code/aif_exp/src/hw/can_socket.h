// SocketCAN raw socket with an exact 11-bit ID filter.
#pragma once

#include <linux/can.h>

#include <cstdint>
#include <string>
#include <vector>

namespace hw {

class CanSocket {
public:
  CanSocket() = default;
  ~CanSocket();
  CanSocket(const CanSocket &) = delete;
  CanSocket &operator=(const CanSocket &) = delete;

  // Opens a raw CAN socket on `ifname` that receives only standard frames whose
  // 11-bit ID equals one of `std_ids` (empty = receive nothing). Reads block
  // for at most `rcv_timeout_ms`. Returns false and prints the reason on error.
  bool open(const std::string &ifname, const std::vector<uint32_t> &std_ids,
            int rcv_timeout_ms);
  void close();
  bool is_open() const { return fd_ >= 0; }

  // Returns true if the whole frame was queued for transmission.
  bool write(const can_frame &frame);

  // Returns 1 if a frame was read, 0 on timeout, -1 on error.
  int read(can_frame &frame);

private:
  int fd_ = -1;
};

} // namespace hw
