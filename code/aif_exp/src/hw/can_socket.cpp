#include "hw/can_socket.h"

#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstring>

namespace hw {

CanSocket::~CanSocket() { close(); }

bool CanSocket::open(const std::string &ifname,
                     const std::vector<uint32_t> &std_ids, int rcv_timeout_ms) {
  close();
  fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd_ < 0) {
    std::perror("[can] socket");
    return false;
  }

  ifreq ifr{};
  std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd_, SIOCGIFINDEX, &ifr) < 0) {
    std::fprintf(stderr, "[can] interface %s: %s\n", ifname.c_str(),
                 std::strerror(errno));
    close();
    return false;
  }

  // Exact match on the 11-bit ID; extended and RTR frames are rejected.
  std::vector<can_filter> filters;
  for (uint32_t id : std_ids)
    filters.push_back({id & CAN_SFF_MASK,
                       CAN_EFF_FLAG | CAN_RTR_FLAG | CAN_SFF_MASK});
  if (::setsockopt(fd_, SOL_CAN_RAW, CAN_RAW_FILTER,
                   filters.empty() ? nullptr : filters.data(),
                   filters.size() * sizeof(can_filter)) < 0) {
    std::perror("[can] CAN_RAW_FILTER");
    close();
    return false;
  }

  sockaddr_can addr{};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(fd_, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) < 0) {
    std::perror("[can] bind");
    close();
    return false;
  }

  timeval tv{rcv_timeout_ms / 1000, (rcv_timeout_ms % 1000) * 1000};
  ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  return true;
}

void CanSocket::close() {
  if (fd_ >= 0) {
    ::close(fd_);
    fd_ = -1;
  }
}

bool CanSocket::write(const can_frame &frame) {
  if (fd_ < 0)
    return false;
  return ::write(fd_, &frame, sizeof(frame)) == (ssize_t)sizeof(frame);
}

int CanSocket::read(can_frame &frame) {
  if (fd_ < 0)
    return -1;
  ssize_t n = ::read(fd_, &frame, sizeof(frame));
  if (n == (ssize_t)sizeof(frame))
    return 1;
  if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR))
    return 0;
  return -1;
}

} // namespace hw
