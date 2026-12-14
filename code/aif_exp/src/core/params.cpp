#include "core/params.h"

#include <yaml-cpp/yaml.h>

#include <cmath>
#include <stdexcept>
#include <vector>

namespace core {
namespace {

YAML::Node child(const YAML::Node &n, const std::string &key,
                 const std::string &path) {
  const YAML::Node c = n[key];
  if (!c)
    throw std::runtime_error("params: missing key '" + path + key + "'");
  return c;
}

template <class T>
T req(const YAML::Node &n, const std::string &key, const std::string &path) {
  const YAML::Node c = child(n, key, path);
  try {
    return c.as<T>();
  } catch (const YAML::Exception &) {
    throw std::runtime_error("params: bad value for '" + path + key + "'");
  }
}

double pos(const YAML::Node &n, const std::string &key, const std::string &path) {
  const double v = req<double>(n, key, path);
  if (!(v > 0.0) || !std::isfinite(v))
    throw std::runtime_error("params: '" + path + key + "' must be > 0");
  return v;
}

double nonneg(const YAML::Node &n, const std::string &key, const std::string &path) {
  const double v = req<double>(n, key, path);
  if (!(v >= 0.0) || !std::isfinite(v))
    throw std::runtime_error("params: '" + path + key + "' must be >= 0");
  return v;
}

std::vector<double> vec(const YAML::Node &n, const std::string &key,
                        const std::string &path, size_t size) {
  const auto v = req<std::vector<double>>(n, key, path);
  if (v.size() != size)
    throw std::runtime_error("params: '" + path + key + "' must have " +
                             std::to_string(size) + " entries");
  return v;
}

std::array<double, 3> exp3(const std::vector<double> &logs) {
  return {std::exp(logs[0]), std::exp(logs[1]), std::exp(logs[2])};
}

} // namespace

Params load_params(const std::string &path,
                   const std::vector<std::pair<std::string, std::string>> &sets) {
  YAML::Node root;
  try {
    root = YAML::LoadFile(path);
  } catch (const YAML::Exception &e) {
    throw std::runtime_error("params: cannot read " + path + ": " + e.what());
  }
  for (const auto &kv : sets) {
    // walk "a.b.c" with fresh node handles (yaml-cpp assignment would rebind them)
    std::vector<std::string> keys;
    size_t start = 0, dot;
    while ((dot = kv.first.find('.', start)) != std::string::npos) {
      keys.push_back(kv.first.substr(start, dot - start));
      start = dot + 1;
    }
    keys.push_back(kv.first.substr(start));
    // a numeric key indexes a list: "aif.log_pi_v.0"
    auto at = [&](const YAML::Node &n, const std::string &k) -> YAML::Node {
      if (n.IsSequence()) {
        if (k.empty() || k.find_first_not_of("0123456789") != std::string::npos ||
            std::stoul(k) >= n.size())
          throw std::runtime_error("params: --set unknown key '" + kv.first + "'");
        return n[std::stoul(k)];
      }
      return n[k];
    };
    std::vector<YAML::Node> chain{root};
    for (size_t i = 0; i + 1 < keys.size(); i++) {
      YAML::Node next = at(chain.back(), keys[i]);
      if (!next || !(next.IsMap() || next.IsSequence()))
        throw std::runtime_error("params: --set unknown key '" + kv.first + "'");
      chain.push_back(next);
    }
    YAML::Node leaf = at(chain.back(), keys.back());
    if (!leaf || !leaf.IsScalar())
      throw std::runtime_error("params: --set unknown key '" + kv.first + "'");
    leaf = kv.second;
  }
  Params p;
  p.source_path = path;

  const YAML::Node rig = child(root, "rig", "");
  p.rig.ifname = req<std::string>(rig, "can_if", "rig.");
  p.rig.motor_id = req<int>(rig, "motor_id", "rig.");
  p.rig.sensor_id = req<uint32_t>(rig, "sensor_id", "rig.");
  p.control_hz = pos(rig, "control_hz", "rig.");
  p.dt = 1.0 / p.control_hz;
  p.rig.torque_limit = pos(rig, "torque_limit", "rig.");
  p.rig.angle_limit = pos(rig, "angle_limit", "rig.");
  p.rig.velocity_limit = pos(rig, "velocity_limit", "rig.");
  p.rig.watchdog_ms = req<int>(rig, "watchdog_ms", "rig.");
  p.rig.max_temp_c = pos(rig, "max_temp_c", "rig.");

  const YAML::Node m = child(root, "model", "");
  p.model.g = pos(m, "g", "model.");
  p.model.m1 = pos(m, "m1", "model.");
  p.model.L = pos(m, "L", "model.");
  p.model.c = pos(m, "c", "model.");
  p.model.M_hat = p.model.m1 * p.model.L * p.model.L / 3.0;

  const YAML::Node f = child(root, "friction", "");
  p.friction.tau_c = nonneg(f, "tau_c", "friction.");
  p.friction.tau_s = nonneg(f, "tau_s", "friction.");
  p.friction.v_s = pos(f, "v_s", "friction.");
  p.friction.k_v = nonneg(f, "k_v", "friction.");
  const std::string shape = req<std::string>(f, "shape", "friction.");
  if (shape == "ramp")
    p.friction.shape = FrictionParams::Shape::Ramp;
  else if (shape == "tanh")
    p.friction.shape = FrictionParams::Shape::Tanh;
  else
    throw std::runtime_error("params: 'friction.shape' must be ramp or tanh");
  p.friction.v0 = nonneg(f, "v0", "friction.");
  p.friction.v1 = pos(f, "v1", "friction.");
  if (!(p.friction.v1 > p.friction.v0))
    throw std::runtime_error("params: 'friction.v1' must be > v0");
  p.friction.eps = pos(f, "eps", "friction.");
  p.friction.scale = nonneg(f, "scale", "friction.");

  const YAML::Node gn = child(root, "gains", "");
  p.gains.Kp = nonneg(gn, "Kp", "gains.");
  p.gains.Kd = nonneg(gn, "Kd", "gains.");
  const std::string fv = req<std::string>(gn, "friction_velocity", "gains.");
  if (fv != "reference" && fv != "measured")
    throw std::runtime_error("params: 'gains.friction_velocity' must be reference or measured");
  p.gains.friction_ff = fv == "reference";

  const YAML::Node nd = child(root, "ndob", "");
  p.ndob.X_inv = pos(nd, "X_inv", "ndob.");
  const std::string nfv = req<std::string>(nd, "friction_velocity", "ndob.");
  if (nfv != "reference" && nfv != "measured")
    throw std::runtime_error("params: 'ndob.friction_velocity' must be reference or measured");
  p.ndob.friction_ff = nfv == "reference";
  p.ndob.z0 = req<double>(nd, "z0", "ndob.");

  const YAML::Node a = child(root, "aif", "");
  const auto ls = vec(a, "log_pi_s", "aif.", 2);
  p.aif.pi_s = {std::exp(ls[0]), std::exp(ls[1]), 0.0};  // s'' unmeasured
  p.aif.pi_x = exp3(vec(a, "log_pi_x", "aif.", 3));
  p.aif.pi_v = exp3(vec(a, "log_pi_v", "aif.", 3));
  const auto da = vec(a, "da_s", "aif.", 3);
  p.aif.da_s = {da[0], da[1], da[2]};
  p.aif.kappa_x = pos(a, "kappa_x", "aif.");
  p.aif.kappa_v = pos(a, "kappa_v", "aif.");
  p.aif.kappa_a = pos(a, "kappa_a", "aif.");
  const std::string afv = req<std::string>(a, "friction_velocity", "aif.");
  if (afv != "belief" && afv != "reference")
    throw std::runtime_error("params: 'aif.friction_velocity' must be belief or reference");
  p.aif.friction_ff = afv == "reference";
  const auto ix = vec(a, "init_mu_x", "aif.", 3), iv = vec(a, "init_mu_v", "aif.", 3);
  p.aif.init_mu_x = {ix[0], ix[1], ix[2]};
  p.aif.init_mu_v = {iv[0], iv[1], iv[2]};
  p.aif.init_a = req<double>(a, "init_a", "aif.");
  p.aif.guard_belief = pos(a, "guard_belief", "aif.");

  const YAML::Node r = child(root, "reference", "");
  const YAML::Node rs = child(r, "sine", "reference.");
  p.sine.amplitude = req<double>(rs, "amplitude", "reference.sine.");
  p.sine.period = pos(rs, "period", "reference.sine.");
  p.sine.cycles = req<int>(rs, "cycles", "reference.sine.");
  p.sine.hold_after = nonneg(rs, "hold_after", "reference.sine.");
  if (p.sine.cycles < 1)
    throw std::runtime_error("params: 'reference.sine.cycles' must be >= 1");
  {
    const YAML::Node ec = child(rs, "eval_cycles", "reference.sine.");
    if (!ec.IsSequence() || ec.size() != 2)
      throw std::runtime_error("params: 'reference.sine.eval_cycles' must be [first, last]");
    p.sine.eval_first = ec[0].as<int>();
    p.sine.eval_last = ec[1].as<int>();
  }
  const YAML::Node rt = child(r, "step", "reference.");
  p.step.amplitude = req<double>(rt, "amplitude", "reference.step.");
  p.step.hold_before = nonneg(rt, "hold_before", "reference.step.");
  p.step.hold_high = pos(rt, "hold_high", "reference.step.");
  p.step.hold_low = nonneg(rt, "hold_low", "reference.step.");
  p.step.eval_window = pos(rt, "eval_window", "reference.step.");
  const YAML::Node rh = child(r, "hold", "reference.");
  p.hold.target = req<double>(rh, "target", "reference.hold.");
  p.hold.move_time = pos(rh, "move_time", "reference.hold.");
  p.hold.duration = pos(rh, "duration", "reference.hold.");
  if (p.hold.duration < p.hold.move_time)
    throw std::runtime_error("params: 'reference.hold.duration' < move_time");

  const YAML::Node in = child(root, "injection", "");
  const YAML::Node is = child(in, "step", "injection.");
  p.inj_step.t_on = nonneg(is, "t_on", "injection.step.");
  p.inj_step.t_off = nonneg(is, "t_off", "injection.step.");
  p.inj_step.amplitude = req<double>(is, "amplitude", "injection.step.");
  const YAML::Node iw = child(in, "sine", "injection.");
  p.inj_sine.t_on = nonneg(iw, "t_on", "injection.sine.");
  p.inj_sine.t_off = nonneg(iw, "t_off", "injection.sine.");
  p.inj_sine.amplitude = req<double>(iw, "amplitude", "injection.sine.");
  p.inj_sine.freq = pos(iw, "freq", "injection.sine.");

  const YAML::Node h = child(root, "homing", "");
  p.homing.kp = pos(h, "kp", "homing.");
  p.homing.kd = nonneg(h, "kd", "homing.");
  p.homing.speed = pos(h, "speed", "homing.");
  p.homing.settle = nonneg(h, "settle", "homing.");
  p.homing.tol = pos(h, "tol", "homing.");
  p.homing.vel_tol = pos(h, "vel_tol", "homing.");
  p.homing.timeout = pos(h, "timeout", "homing.");

  const YAML::Node tr = child(root, "trial", "");
  p.trial.tare_s = pos(tr, "tare_s", "trial.");
  p.trial.init_hold = pos(tr, "init_hold", "trial.");
  p.trial.init_tol = pos(tr, "init_tol", "trial.");
  p.trial.init_speed = pos(tr, "init_speed", "trial.");
  if (p.trial.init_hold > p.trial.tare_s)
    throw std::runtime_error("params: 'trial.init_hold' must be <= tare_s");

  const YAML::Node id = child(root, "ident", "");
  p.ident.f_min = pos(id, "f_min", "ident.");
  p.ident.f_max = pos(id, "f_max", "ident.");
  p.ident.lines = req<int>(id, "lines", "ident.");
  p.ident.period = pos(id, "period", "ident.");
  p.ident.rms = pos(id, "rms", "ident.");
  p.ident.max_peak = pos(id, "max_peak", "ident.");
  p.ident.duration = pos(id, "duration", "ident.");
  if (p.ident.lines < 1 || !(p.ident.f_max > p.ident.f_min))
    throw std::runtime_error("params: 'ident' needs lines >= 1 and f_max > f_min");

  const YAML::Node pu = child(root, "pulse", "");
  p.pulse.amplitude = pos(pu, "amplitude", "pulse.");
  p.pulse.width = pos(pu, "width", "pulse.");
  p.pulse.period = pos(pu, "period", "pulse.");
  p.pulse.cycles = req<int>(pu, "cycles", "pulse.");
  if (p.pulse.cycles < 1 || !(p.pulse.width < p.pulse.period / 2))
    throw std::runtime_error("params: 'pulse' needs cycles >= 1 and width < period / 2");

  const YAML::Node lds = child(root, "loads", "");
  for (const auto &kv : lds) {
    const std::string name = kv.first.as<std::string>();
    Load l;
    l.mass = nonneg(kv.second, "mass", "loads." + name + ".");
    l.r = nonneg(kv.second, "r", "loads." + name + ".");
    p.loads[name] = l;
  }
  if (!p.loads.count("L0"))
    throw std::runtime_error("params: 'loads.L0' is required");

  p.log_root = req<std::string>(child(root, "log", ""), "root", "log.");
  return p;
}

} // namespace core
