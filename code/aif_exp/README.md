# aif_exp

Experiment code for the paper revision: 1-DoF link driven by an AK10-9 (V2 firmware, MIT mode),
torque measured by an ATSB50-D84, both on one CAN bus, controlled at 500 Hz from a single C++
program (no ROS). Stages, decisions and the manuscript-equation map are in
`material/05_code_stages.md`; the experiment plan is `material/04_experiment_plan.md`.

## Layout

| Path | Content | Stage |
|---|---|---|
| `src/hw/` | CAN bus, AK10-9 V2 motor, ATSB torque sensor, 500 Hz loop, safety | S1 |
| `src/core/` | parameters, nominal model (Ĝ, F, F′), reference trajectories, injected disturbance, logger | S2 |
| `src/ctrl/` | C1 baseline, C3 NDOB, C4 AIF | S3–S5 |
| `src/app/` | programs (`aif_exp`, later hardware check and trial runner) | S0– |
| `config/` | `params.yaml`: the single source of every numeric value | S2 |
| `tools/` | offline checks (V2 replay, V4 regression, timing summary) | S4– |
| `cmake/code_hash.cmake` | code hash, source archive | S0 |
| `archive/` | `<hash>.tar.gz` and `<hash>.manifest.txt` for every built source state (generated) | S0 |

## Build

```bash
cd code/aif_exp
cmake -S . -B build
cmake --build build -j4
./build/aif_exp --version
```

Offline tests (no hardware): `ctest --test-dir build`.

Hardware check with **zero torque** (stage S1): `./build/hw_check --sec 60 [--csv out.csv]`.
Options: `--set-zero` (current position becomes θ = 0, motor must hang still),
`--test-watchdog SEC` (ignores motor replies from SEC on; the watchdog must stop the motor).

Before running: `gs_usb` loaded and `can1` up at 1 Mbps (see `material/05_code_stages.md`).

One trial (stage S3 onward), saved to `<log.root>/<date>/<trial id>/`:

```bash
./build/run_trial --ctrl C1|C3|C4 --traj step|sine|hold|zero [--load L0|L1|L2] [--inject]
                  [--kp X --kd X --amp X --cycles N] [--set KEY=VALUE] [--note TEXT] [--trial-id ID]
python3 tools/check_trial.py <trial folder>  # replay the controller (C1, C3, C4), V2, V4, loop order
```

Blocks of an experiment (stage S6), one load at a time (definitions in `config/experiments/`):

```bash
python3 tools/run_block.py config/experiments/E1.yaml --load L0 --plan    # list the trials
python3 tools/run_block.py config/experiments/E1.yaml --load L0           # run (asks for Enter)
```

Notes are appended to `<log.root>/experiment_notes.csv`; stopped trials are kept and retried once;
completed trials are skipped when a block is rerun. Other programs: `run_trial --ctrl ID`
(identification), `--ctrl ZERO --duration S` (sensor drift), `tools/ident_frf.py`,
`tools/fit_plant.py`, `tools/linmodel.py` (parameter selection), `tools/sensor_drift.py`.

`--dry-run` runs the same program on `SimRig` (software path only, results are meaningless).
`--no-sensor` (run_trial, hw_check, run_block.py) runs the hardware without torque-sensor frames,
for control tests while the sensor is out of order: no sensor zero, sensor columns NaN,
`sensor: absent` in meta.yaml, saved under `<log.root>/nosensor/`. Never for experiment trials.
`--log-sub NAME` (run_trial) saves under `<log.root>/NAME/`; `run_block.py --precheck` uses it
(`precheck/`) for a check of a block before the experiment, e.g. `--reps 1`.
`python3 tools/v6_params.py <trial folders>`: V6, saved parameters against the selection and Table 1.
Every trial first returns to θ = 0 with the driver position PD (homing), switches the torque off,
zeroes the sensor and checks that the link is at rest. Safety stops: angle, velocity, watchdog,
temperature, driver error, saturation longer than 0.5 s, and the controller's own `health()`.

## Code hash

There is no git repository until the experiments are finished. Instead, every build computes a
**code hash**: SHA-256 over the sorted list of `<path> <SHA-256 of file>` for `CMakeLists.txt`,
`cmake/`, `config/`, `src/` and `tools/`. It is compiled into the program (`--version`) and will be
written to every trial's `meta.yaml`. The hashed sources are stored once per hash in `archive/`,
so each trial can be traced to its exact code. `README.md`, `build/` and `archive/` are not hashed.
