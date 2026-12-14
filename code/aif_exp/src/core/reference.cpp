#include "core/reference.h"

#include <cmath>

namespace core {

Trajectory Trajectory::sine(const SineRef &p) {
  Trajectory r;
  r.kind_ = Kind::Sine;
  r.a_ = p.amplitude;
  r.w_ = 2.0 * M_PI / p.period;
  r.t1_ = p.cycles * p.period;
  r.duration_ = r.t1_ + p.hold_after;
  return r;
}

Trajectory Trajectory::step(const StepRef &p) {
  Trajectory r;
  r.kind_ = Kind::Step;
  r.a_ = p.amplitude;
  r.t1_ = p.hold_before;
  r.t2_ = p.hold_before + p.hold_high;
  r.duration_ = r.t2_ + p.hold_low;
  return r;
}

Trajectory Trajectory::hold(const HoldRef &p) {
  Trajectory r;
  r.kind_ = Kind::Hold;
  r.a_ = p.target;
  r.t1_ = p.move_time;
  r.duration_ = p.duration;
  return r;
}

Trajectory Trajectory::zero(double duration) {
  Trajectory r;
  r.kind_ = Kind::Zero;
  r.duration_ = duration;
  return r;
}

Ref Trajectory::at(double t) const {
  Ref r;
  if (t < 0.0)
    t = 0.0;
  switch (kind_) {
  case Kind::Zero:
    break;
  case Kind::Sine:
    if (t < t1_) {
      const double s = std::sin(w_ * t), c = std::cos(w_ * t);
      r.pos = a_ * s;
      r.vel = a_ * w_ * c;
      r.acc = -a_ * w_ * w_ * s;
    }
    break;
  case Kind::Step:
    r.pos = (t >= t1_ && t < t2_) ? a_ : 0.0;
    break;
  case Kind::Hold:
    if (t < t1_) {
      const double s = t / t1_, s2 = s * s, s3 = s2 * s;
      r.pos = a_ * (10.0 * s3 - 15.0 * s3 * s + 6.0 * s3 * s2);
      r.vel = a_ / t1_ * (30.0 * s2 - 60.0 * s3 + 30.0 * s3 * s);
      r.acc = a_ / (t1_ * t1_) * (60.0 * s - 180.0 * s2 + 120.0 * s3);
    } else {
      r.pos = a_;
    }
    break;
  }
  return r;
}

std::string Trajectory::name() const {
  switch (kind_) {
  case Kind::Sine: return "sine";
  case Kind::Step: return "step";
  case Kind::Hold: return "hold";
  default: return "zero";
  }
}

Injection Injection::e4(const InjStep &step, const InjSine &sine) {
  Injection r;
  r.on_ = true;
  r.step_ = step;
  r.sine_ = sine;
  return r;
}

double Injection::at(double t) const {
  if (!on_)
    return 0.0;
  double d = 0.0;
  if (t >= step_.t_on && t < step_.t_off)
    d += step_.amplitude;
  if (t >= sine_.t_on && t < sine_.t_off)
    d += sine_.amplitude * std::sin(2.0 * M_PI * sine_.freq * t);
  return d;
}

} // namespace core
