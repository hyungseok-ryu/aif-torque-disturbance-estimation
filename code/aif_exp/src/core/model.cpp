#include "core/model.h"

#include <algorithm>
#include <cmath>

namespace core {

double NominalModel::G(double theta) const {
  return m_.m1 * m_.g * m_.c * std::sin(theta);
}

double NominalModel::dG(double theta) const {
  return m_.m1 * m_.g * m_.c * std::cos(theta);
}

double NominalModel::F(double v) const {
  const double a = std::fabs(v);
  const double r = a / f_.v_s;
  const double mag = f_.tau_c + (f_.tau_s - f_.tau_c) * std::exp(-r * r) + f_.k_v * a;
  double sw;  // continuous replacement of sgn(v)
  if (f_.shape == FrictionParams::Shape::Tanh) {
    sw = std::tanh(v / f_.eps);
  } else {
    const double w = std::clamp((a - f_.v0) / (f_.v1 - f_.v0), 0.0, 1.0);
    sw = v > 0 ? w : -w;
  }
  return f_.scale * mag * sw;
}

double NominalModel::dF_moving(double v) const {
  const double a = std::fabs(v);
  const double r = a / f_.v_s;
  return f_.scale * (f_.k_v - 2.0 * (f_.tau_s - f_.tau_c) * a / (f_.v_s * f_.v_s) * std::exp(-r * r));
}

} // namespace core
