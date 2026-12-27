# Active inference for torque disturbance estimation in a single-joint robot

Code for the article "Quantitative experimental evaluation of active inference for torque disturbance
estimation and control in a single-joint robot" by Hyungseok Ryu and Pilwon Hur (Gwangju Institute of
Science and Technology).

The repository contains the real-time program that ran the three controllers of the article (baseline,
NDOB-based and AIF-based) on a torque-controlled joint, and the Python scripts that compute the results of
the article from the trial logs.

## Contents

| Path | Content |
|---|---|
| `code/aif_exp/` | Experiment program (C++17): hardware interface, nominal model, references, the three controllers, control loop, logger, offline tests and tools. `code/aif_exp/README.md` lists the programs and their options. |
| `code/aif_exp/config/params.yaml` | Every numeric value used in the experiments: model, friction, gains, precisions, references, injected disturbance. |
| `code/aif_exp/config/experiments/` | Trial lists of the experiments E0-c, E0-d and E1–E4. |
| `code/analysis/` | Analysis scripts (Python): trial metrics, statistics, estimates on the same runs, linear closed-loop model, Table 2 and Figs. 2–6. Each script states its inputs and outputs at the top. |

## Code hash

All trials reported in the article were run with one build of this code (code hash `6ed3e4d58038`,
recorded in every trial log).

The code hash is the SHA-256 of the sorted list of `<path> <SHA-256 of file>` over `CMakeLists.txt`,
`cmake/`, `config/`, `src/` and `tools/` of `code/aif_exp/` (`cmake/code_hash.cmake`). Every build
computes it, compiles it into the programs and writes it to the `meta.yaml` of each trial. The files in
this repository give the same hash. After building, `./build/aif_exp --version` prints it; without
building:

```bash
cd code/aif_exp
find CMakeLists.txt cmake config src tools -type f ! -path '*/.*' ! -path '*__pycache__*' \
  | LC_ALL=C sort | xargs sha256sum | awk '{print $2" "$1}' | sha256sum | cut -c1-12
# 6ed3e4d58038   (on macOS use shasum -a 256 instead of sha256sum)
```

Any change to these files, including `config/params.yaml`, changes the hash.

## Experimental setup

- Actuator: AK10-9 (CubeMars, V2 firmware), torque commands in MIT mode.
- Joint torque sensor: ATSB50-D84 (Aidin Robotics), between the actuator and a fixed bracket.
- Both on one CAN bus at 1 Mbps, through a USB CAN adapter (candleLight, `gs_usb` driver, interface `can1`).
- Computer: NVIDIA Jetson Orin Nano Developer Kit, JetPack 6.2.1 (L4T R36.4.4), real-time kernel
  5.15.148-rt-tegra. One process runs control, acquisition and logging in 2 ms cycles.

## Build and run

Requirements: Linux with SocketCAN, CMake 3.16 or later, a C++17 compiler, Eigen 3.3 or later and
yaml-cpp.

```bash
cd code/aif_exp
cmake -S . -B build
cmake --build build -j4
./build/aif_exp --version     # prints the code hash
ctest --test-dir build        # offline tests, no hardware needed
```

Running trials requires the rig. With the CAN interface up
(`sudo ip link set can1 type can bitrate 1000000 && sudo ip link set can1 up`), the trials of one
experiment and one payload condition are run with

```bash
python3 tools/run_block.py config/experiments/E1.yaml --load L0 --plan   # list the trials
python3 tools/run_block.py config/experiments/E1.yaml --load L0          # run them
```

Trials are saved under `log.root` of `config/params.yaml`, which is the folder on the computer of the
experiments; `run_trial` also accepts `--set log.root=<folder>`. `--dry-run` runs the same program on a
simulated rig, which checks the software path only.

The comments in the code refer to planning notes of the authors (for example `05_code_stages.md`) and to
reviewer comments of the manuscript (for example R3-9). These documents are not part of this repository.
Unless stated otherwise, equation and table numbers in the comments refer to the first submitted version
of the manuscript.

## Names in the code

| Code | Article |
|---|---|
| C1, C3, C4 | baseline, NDOB-based and AIF-based controller |
| L0, L1, L2 | without payload, light payload (0.172 kg), heavy payload (0.316 kg) |
| E0c, E0d, E1–E4 | experiments E0-c, E0-d, E1–E4 |
| R1 | sensor-side reference r_s |
| R3 | friction-neutral command-side residual r_c |

## Analysis

The scripts expect the trial logs in `data_r1/` at the root of the repository (`data_r1/<date>/<trial id>/`
with `data.csv`, `meta.yaml` and `params.yaml`, and the identified plant models in `data_r1/analysis/`).
Results are written to `data_r1/analysis/results/` and the figures of the article to
`material/revision/figure/`. Requirements: Python 3.10 with numpy, pandas, scipy, matplotlib and PyYAML.

```bash
cd code/analysis
python3 analyze_all.py             # trial metrics, planned tests
python3 analyze_extra.py           # regression, actuator friction, sensitivity
python3 linear_analysis.py         # linear closed-loop model
python3 analyze_estimation.py      # estimates on the same runs
python3 secondary_tests.py         # planned secondary comparisons
python3 robustness_analysis.py     # margins, accuracy-noise front of the model
python3 filtered_pid_check.py      # NDOB-based controller with a filtered velocity (model)
python3 estimation_conditions.py   # error by acceleration, E4 phases and lag
python3 static_residual_check.py   # static residual of the command (control without inference)
python3 matched_noise_check.py     # read-out filtered causally to the noise of the NDOB estimate
python3 accuracy_condition_check.py  # derived accuracy condition, also for other observer parameters
python3 e4_injection_check.py      # injected torque against the command-side residual and the estimates
python3 friction_sensitivity_check.py  # both estimators with the friction model scaled by 0.8 and 1.2
python3 e3_estimation_check.py     # both estimators on the runs with varied AIF parameters
python3 reference_checks.py        # re-identified friction, other settings of the residual, observed errors
python3 identity_terms_check.py    # terms of the error identity after the evaluation filter
python3 supplementary_tables.py    # tables of the Supplementary Information
python3 paper_table2.py            # Table 2
python3 paper_figures.py           # Figs. 2-6
```

`response_figures.py` draws the torque command and the measured torque in step tracking (Supplementary
Fig. S2; written to `material/revision/figure/response/`).

The other scripts are checks made during the experiments and further exploratory analyses.

## Data

The trial logs are not part of this repository. The datasets generated and analysed during the study are
available from the corresponding author on reasonable request.

## Versions

- v1.0.3: terms of the error identity after the evaluation filter (`identity_terms_check.py`) and standard
  deviations of the estimation errors (`supplementary_tables.py`) added; title of the article updated. The
  experiment code is unchanged (code hash `6ed3e4d58038`).
- v1.0.2: scripts of the Supplementary Information added (`reference_checks.py`, `supplementary_tables.py`);
  one more setting drawn in Fig. 6. The experiment code is unchanged (code hash `6ed3e4d58038`).
- v1.0.1: analysis scripts of the revised article added or updated (static residual, comparison at matched
  noise, accuracy condition, injected-torque check, Table 2, Fig. 6) and the scripts for the response to the
  reviewers added. The experiment code is unchanged (code hash `6ed3e4d58038`).
- v1.0.0: first release.

## License

MIT License, see `LICENSE`.

## Citation

Please cite the article. Citation metadata for this code is in `CITATION.cff`.
