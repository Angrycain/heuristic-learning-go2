"""Freeze first, draw once, then replay every seed including the failures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import sys

import mujoco
import numpy as np

from arena import DT, GOAL, PULSE_TICKS, RADIUS, draw, score
from dev import stats, write_rows
from policy import POLICIES

ROOT = Path(__file__).resolve().parent
FILES = ("PROTOCOL.md", "arena.py", "dev.py", "policy.py", "evaluate.py",
         "requirements.txt", "model/go2.xml", "model/LICENSE")
VERSIONS = ("V0", "V2", "V3")


def checksums():
    return {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in FILES}


def environment():
    return dict(python=platform.python_version(), system=platform.system(),
                arch=platform.machine(), mujoco=mujoco.__version__, numpy=np.__version__)


def make_draw(path):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    commit = git("rev-parse", "HEAD")
    if git("status", "--porcelain", "--", *FILES):
        raise RuntimeError("Commit the full evaluation package before drawing seeds")
    for name in FILES:
        if git("rev-parse", "HEAD:"+name) != git("hash-object", name):
            raise RuntimeError("File differs from frozen tree: " + name)
    seeds = random.SystemRandom().sample(range(1 << 30, 1 << 31), 130)
    manifest = dict(freeze=commit, sha256=checksums(), environment=environment(),
                    primary=seeds[:100], stress=seeds[100:], policies=list(VERSIONS))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
        fp.write("\n")
    print("Locked", commit, "with 100 primary and 30 stress cases")


def load_draw(path):
    meta = json.loads(path.read_text(encoding="utf-8"))
    if meta["sha256"] != checksums() or meta["policies"] != list(VERSIONS):
        raise RuntimeError("This is not the frozen evaluation package")
    a, b = meta["primary"], meta["stress"]
    if (len(a), len(b), len(set(a+b))) != (100, 30, 130) or any(
            type(x) is not int or not (1 << 30) <= x < (1 << 31) for x in a+b):
        raise ValueError("Invalid seed counts, overlap or out-of-range seeds")
    return meta


def run(job):
    version, seed, stress, keep = job
    case = draw(seed, stress)
    row, states, commands = score(case, POLICIES[version]())
    # Save sufficient data for independent 250 Hz scoring. No quantization.
    trajectory = states[:, [0, 1, 2, 3, 4, 5, 6, 19, 20]]
    payload = (states, commands) if keep else None
    return {"version": version, **row}, trajectory, payload


def replay(path, out, jobs):
    meta = load_draw(path)
    out.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in (
            "main.csv", "stress.csv", "main.npz", "stress.npz", "demo.json", "first.npz")):
        raise FileExistsError("Choose a fresh output directory")
    first = draw(meta["primary"][0])
    demo = dict(seed=first.seed, push_t=first.push_tick*DT, push_dur=PULSE_TICKS*DT,
                push_N=first.push_N, goal=list(GOAL), radius=RADIUS, dt=DT*5)
    full = {}
    for group, key in (("main", "primary"), ("stress", "stress")):
        cases = [(v, s, group == "stress", group == "main" and idx == 0)
                 for idx, s in enumerate(meta[key]) for v in VERSIONS]
        traces, rows = [], []
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for row, trajectory, payload in pool.map(run, cases):
                rows.append(row)
                traces.append(trajectory)
                if payload is not None:
                    version = row["version"]
                    states, commands = payload
                    full[version + "_states"] = states
                    full[version + "_torques"] = commands
                    label = {"V0": "baseline", "V2": "timed", "V3": "final"}[version]
                    demo[label] = dict(version=version, ok=row["ok"],
                                       frames=states[::5, :19].tolist())
        write_rows(out / (group+".csv"), rows)
        np.savez_compressed(out / (group+".npz"), tracks=np.stack(traces))
        print(group)
        for version in VERSIONS:
            stats([r for r in rows if r["version"] == version])
    np.savez_compressed(out/"first.npz", **full)
    (out/"demo.json").write_text(json.dumps(demo, separators=(",", ":"))+"\n", encoding="utf-8")
    (out/"environment.json").write_text(json.dumps(environment(), indent=2)+"\n", encoding="utf-8")


def cli(args):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    lock = actions.add_parser("draw", help="New experiment only. Requires a frozen Git tree")
    lock.add_argument("manifest", type=Path)
    redo = actions.add_parser("replay", help="Reproduce every saved condition in order")
    redo.add_argument("manifest", type=Path)
    redo.add_argument("output", type=Path)
    redo.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
    opts = parser.parse_args(args)
    if opts.action == "draw":
        make_draw(opts.manifest)
    else:
        replay(opts.manifest, opts.output, opts.jobs)


if __name__ == "__main__":
    cli(sys.argv[1:])
