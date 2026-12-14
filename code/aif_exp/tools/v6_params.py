#!/usr/bin/env python3
"""V6: compare the params.yaml saved in trial folders with the selected values
(06_parameter_selection.md, section 5) and with the manuscript Table 1.

  python3 tools/v6_params.py <trial folder> [<trial folder> ...]

1. All given trials must have the same params.yaml (byte-identical) and the
   same code hash (meta.yaml); per-trial overrides (--set) are listed.
2. Every value in the saved params.yaml must equal the selected value
   (written here by hand from 06 section 5, as an independent check).
3. Values that differ from Table 1 are listed: each one needs a manuscript
   change (05_code_stages.md, "원고 문장" table).
"""
import hashlib
import math
import sys
from pathlib import Path

import yaml

E = math.e
# name, path in params.yaml, selected (06 section 5), Table 1, transform for display
ROWS = [
    ("m1 [kg]", "model.m1", 0.591, 0.605),
    ("c [m]", "model.c", 0.178, 0.184),
    ("L [m]", "model.L", 0.45, 0.45),
    ("M_hat = m1 L^2/3", None, 0.591 * 0.45 ** 2 / 3, 0.0408),
    ("K_p", "gains.Kp", 100.0, 110.0),
    ("K_d", "gains.Kd", 20.0, 20.0),
    ("X_inv (NDOB)", "ndob.X_inv", 1.0, 2.5),
    ("log pi_s0", "aif.log_pi_s.0", 7.0, 7.0),
    ("log pi_s1", "aif.log_pi_s.1", 6.0, 6.0),
    ("log Pi_x (diag)", "aif.log_pi_x", [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]),
    ("log pi_v0", "aif.log_pi_v.0", 4.0, 2.0),
    ("log pi_v1, pi_v2", "aif.log_pi_v.1:", [0.0, 0.0], [0.0, 0.0]),
    ("d_a s (s, s', s'')", "aif.da_s", [1.0, 1.0, 0.0], [1.0, 1.0, 0.0]),
    ("kappa_x (SIN / STEP)", "aif.kappa_x", 0.2, "0.2 / 0.25"),
    ("kappa_v", "aif.kappa_v", 0.4, 0.4),
    ("kappa_a", "aif.kappa_a", 0.2, 0.4),
    ("tau_c [N m]", "friction.tau_c", 0.462, 0.462),
    ("tau_s [N m]", "friction.tau_s", 0.537, 0.537),
    ("v_s [rad/s]", "friction.v_s", 0.216, 0.216),
    ("k_v [N m s/rad]", "friction.k_v", 0.0125, 0.0125),
    ("friction shape", "friction.shape", "ramp", "deadband 0.04"),
    ("ramp v0, v1 [rad/s]", None, [0.04, 0.08], None),
    ("friction velocity (C1 / C3 / C4)", None, ["reference", "reference", "belief"], "measured"),
    ("Delta t [s]", None, 0.002, 0.002),
    ("torque limit [N m]", "rig.torque_limit", 10.0, 10.0),
]


def get(p, path):
    node = p
    for k in path.split("."):
        if k.endswith(":"):  # list slice from index
            return node[int(k[:-1]):] if isinstance(node, list) else node[k[:-1]]
        node = node[int(k)] if isinstance(node, list) else node[k]
    return node


def value(p, name, path):
    if path:
        if path.endswith(":"):
            a, i = path.rsplit(".", 1)
            return get(p, a)[int(i[:-1]):]
        return get(p, path)
    if name.startswith("M_hat"):
        return p["model"]["m1"] * p["model"]["L"] ** 2 / 3
    if name.startswith("ramp"):
        return [p["friction"]["v0"], p["friction"]["v1"]]
    if name.startswith("friction velocity"):
        return [p["gains"]["friction_velocity"], p["ndob"]["friction_velocity"],
                p["aif"]["friction_velocity"]]
    if name.startswith("Delta"):
        return 1.0 / p["rig"]["control_hz"]
    raise KeyError(name)


def same(a, b):
    if isinstance(a, list) or isinstance(b, list):
        return isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and \
            all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(float(a) - float(b)) <= 1e-9 + 1e-3 * abs(float(b))


def show(v):
    if isinstance(v, list):
        return "[" + ", ".join(show(x) for x in v) + "]"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def main():
    folders = [Path(a) for a in sys.argv[1:]]
    if not folders:
        sys.exit(__doc__)
    digests, hashes = {}, {}
    for f in folders:
        digests.setdefault(hashlib.sha256((f / "params.yaml").read_bytes()).hexdigest()[:12], []).append(f.name)
        meta = yaml.safe_load((f / "meta.yaml").read_text())
        hashes.setdefault(str(meta.get("code_hash", ""))[:12], []).append(f.name)
        if meta.get("overrides"):
            print(f"  {f.name}: overrides {dict(meta['overrides'])}")
    ok = len(digests) == 1 and len(hashes) == 1
    print(f"{len(folders)} trials: params.yaml {len(digests)} version(s) {list(digests)}, "
          f"code hash {len(hashes)} version(s) {list(hashes)}  [{'ok' if ok else 'DIFFERENT'}]")

    p = yaml.safe_load((folders[0] / "params.yaml").read_text())
    print(f"\n{'parameter':34s} {'log':>26s} {'selected (06)':>26s}  {'Table 1':>16s}")
    n_bad, t1 = 0, []
    for name, path, sel, tab in ROWS:
        v = value(p, name, path)
        good = same(v, sel)
        n_bad += not good
        differs = tab is not None and not same(v, tab)
        if differs:
            t1.append(name)
        print(f"{name:34s} {show(v):>26s} {show(sel):>26s}  {show(tab) if tab is not None else '-':>16s}"
              f"  {'ok' if good else 'NOT SELECTED VALUE'}{'  (differs from Table 1)' if differs else ''}")
    print(f"\nTable 1 entries that change in the manuscript: {', '.join(t1)}")
    passed = ok and n_bad == 0
    print("V6 PASSED" if passed else f"V6 FAILED ({n_bad} values differ from the selection)")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
