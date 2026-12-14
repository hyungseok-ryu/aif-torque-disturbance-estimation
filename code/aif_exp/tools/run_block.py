#!/usr/bin/env python3
"""Run one load block of an experiment (plan 4), trial after trial.

  python3 tools/run_block.py config/experiments/E1.yaml --load L0 [--dry-run]
          [--reps N] [--plan] [--yes] [--no-sensor] [--precheck]

Order inside a block (plan 4, no randomization): for every repetition, the
controllers in the listed order (C1 -> C3 -> C4), for every controller its
variants, for every variant the trajectories (sine -> step).
Each trial is one `build/run_trial` call (homing, 5 s zero with zero torque,
initial condition, controller reset, run, save). After every trial a line is
appended to <log root>/experiment_notes.csv (plan 4 template). A trial that
stops is kept, recorded and retried once under a new id; if the retry stops
too, the block stops for a human check. Trials already completed (same id,
meta.yaml says completed) are skipped, so a block can be resumed.

--plan only prints the trial list. --reps overrides the repetitions (tests).
--no-sensor passes --no-sensor to run_trial (control test while the torque
sensor is out of order); trials and notes go to <log root>/nosensor/, so they
never count as experiment trials.
--precheck saves trials and notes under <log root>/precheck/ (a check of the
block before the experiment, e.g. --reps 1; same ids, never counted).
The load must be mounted by hand before the block; the script asks for Enter
unless --yes is given.
"""
import argparse
import csv
import datetime
import os
import re
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
RUN_TRIAL = ROOT / "build" / "run_trial"
PARAMS = ROOT / "config" / "params.yaml"
NOTE_FIELDS = ["trial_id", "datetime", "load", "controller", "condition", "repetition",
               "order", "code_hash", "params_file", "sensor_zero", "status", "notes"]


def trial_list(exp, load, reps):
    out = []
    order = 0
    variants = exp.get("variants", {})
    for rep in range(1, reps + 1):
        for ctrl in exp["controllers"]:
            for vname, sets in (variants.get(ctrl) or {"base": {}}).items():
                for traj in exp["trajectories"]:
                    order += 1
                    tag = "" if vname == "base" else f"_{vname}"
                    out.append({
                        "id": f"{exp['name']}_{load}_{ctrl}{tag}_{traj}_r{rep:02d}",
                        "ctrl": ctrl, "variant": vname, "sets": sets or {}, "traj": traj,
                        "rep": rep, "order": order,
                    })
    return out


def sub_root(args):
    if args.dry_run:
        return "dryrun"
    return "precheck" if args.precheck else "nosensor" if args.no_sensor else ""


def find_meta(log_root, trial_id, args):
    base = Path(log_root) / sub_root(args)
    hits = sorted(base.glob(f"*/{trial_id}/meta.yaml"))
    return hits[-1] if hits else None


def run_one(t, exp, load, args, log_root, trial_id):
    cmd = [str(RUN_TRIAL), "--ctrl", t["ctrl"], "--traj", t["traj"], "--load", load, "--yes",
           "--trial-id", trial_id,
           "--note", f"{exp['name']} block {load} order {t['order']} rep {t['rep']} variant {t['variant']}"]
    if exp.get("inject"):
        cmd.append("--inject")
    for k, v in t["sets"].items():
        cmd += ["--set", f"{k}={v}"]
    if args.dry_run:
        cmd.append("--dry-run")
    if args.no_sensor:
        cmd.append("--no-sensor")
    if sub_root(args) and not args.dry_run:
        cmd += ["--log-sub", sub_root(args)]
    p = subprocess.run(cmd, capture_output=True, text=True)
    out = p.stdout + p.stderr
    meta_path = find_meta(log_root, trial_id, args)
    meta = yaml.safe_load(open(meta_path)) if meta_path else None
    return p.returncode, out, meta, meta_path


def note_row(t, load, trial_id, meta, status, extra):
    r = (meta or {}).get("result", {}) or {}
    ev = r.get("eval_window") or {}
    notes = []
    if status != "completed":
        notes.append(f"stopped: {r.get('stop_reason', extra)}")
    if ev:
        notes.append(f"eval sat {ev.get('sat_ticks', '?')} ticks, max |tau| {float(ev.get('max_abs_tau_raw', 0)):.2f}")
    if meta and meta.get("homing"):
        notes.append(f"homing {float(meta['homing'].get('theta_end', 0)):+.4f} rad")
    if extra:
        notes.append(extra)
    cond = t["traj"] + ("" if t["variant"] == "base" else f" / {t['variant']}") + \
        ("".join(f" {k}={v}" for k, v in t["sets"].items()))
    return {
        "trial_id": trial_id,
        "datetime": (meta or {}).get("started_at", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "load": load, "controller": t["ctrl"], "condition": cond, "repetition": t["rep"],
        "order": t["order"], "code_hash": str((meta or {}).get("code_hash", ""))[:12],
        "params_file": (meta or {}).get("params_file", ""),
        "sensor_zero": (meta or {}).get("sensor_zero", ""),
        "status": status, "notes": "; ".join(notes),
    }


def append_note(path, row):
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=NOTE_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment")
    ap.add_argument("--load", required=True)
    ap.add_argument("--reps", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--yes", action="store_true")
    ap.add_argument("--no-sensor", action="store_true")
    ap.add_argument("--precheck", action="store_true")
    args = ap.parse_args()

    exp = yaml.safe_load(open(args.experiment))
    if args.load not in exp["loads"]:
        sys.exit(f"{args.load} is not a block of {exp['name']} (loads {exp['loads']})")
    params = yaml.safe_load(open(PARAMS))
    log_root = params["log"]["root"]
    reps = args.reps or exp["repetitions"]
    trials = trial_list(exp, args.load, reps)
    print(f"{exp['name']} block {args.load}: {len(trials)} trials ({reps} repetitions) - {exp['description']}")
    if args.plan:
        for t in trials:
            print(f"  {t['order']:3d} {t['id']}  {t['sets'] or ''}")
        return
    if not args.yes and not args.dry_run:
        input(f"Mount {args.load} (params loads), link hanging still. Enter to start, Ctrl+C to cancel. ")

    notes = Path(log_root) / sub_root(args) / "experiment_notes.csv"
    notes.parent.mkdir(parents=True, exist_ok=True)
    done = failed = 0
    for t in trials:
        meta_path = find_meta(log_root, t["id"], args)
        if meta_path and (yaml.safe_load(open(meta_path)).get("result") or {}).get("completed"):
            print(f"  {t['order']:3d} {t['id']}: already completed, skipped")
            continue
        attempt, trial_id = 0, t["id"]
        while True:
            if attempt:
                trial_id = f"{t['id']}_retry{attempt}"
            rc, out, meta, _ = run_one(t, exp, args.load, args, log_root, trial_id)
            completed = bool(meta and (meta.get("result") or {}).get("completed"))
            status = "completed" if completed else "stopped"
            extra = "" if meta else out.strip().splitlines()[-1] if out.strip() else "no output"
            append_note(notes, note_row(t, args.load, trial_id, meta, status, extra))
            r = (meta or {}).get("result", {}) or {}
            ev = r.get("eval_window") or {}
            flag = " SAT IN EVAL WINDOW" if ev and int(ev.get("sat_ticks", 0)) > 0 else ""
            print(f"  {t['order']:3d} {trial_id}: {status}"
                  f"{'' if completed else ' (' + str(r.get('stop_reason', extra)) + ')'}"
                  f", max |tau| {float(r.get('max_abs_tau_raw', 0)):.2f}{flag}")
            if completed:
                done += 1
                break
            failed += 1
            attempt += 1
            if attempt > 1:
                print(f"block stopped: {t['id']} stopped twice; check the rig, then rerun to resume")
                print(f"notes: {notes}")
                sys.exit(2)
    print(f"block {args.load} finished: {done} completed, {failed} stopped (kept, see notes)")
    print(f"notes: {notes}")


if __name__ == "__main__":
    main()
