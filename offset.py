"""Independent follow-up, preserving the original V3 experiment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess

import numpy as np

from arena import draw, score
from dev import write_rows
from evaluate import checksums, environment, ROOT
from policy import V3
from relative import V4

# Condition -> constant error in m, drift per s.
CONDITIONS = {"clean": (0., 0.), "plus15": (.15, 0.), "minus15": (-.15, 0.),
              "drift": (0., .025)}
MODELS = {"V3": V3, "V4": V4}


def files():
    extra = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
             for name in ("OFFSET.md", "offset.py", "relative.py")}
    return {**checksums(), **extra}


def sample(path):
    snapshot = files()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    for name, sha in snapshot.items():
        content = subprocess.check_output(["git", "show", rev+":"+name], cwd=ROOT)
        if hashlib.sha256(content).hexdigest() != sha:
            raise ValueError("Unfrozen file: "+name)
    manifest = dict(freeze=rev, sha256=snapshot, environment=environment(),
                    seeds=random.SystemRandom().sample(range(2**31, 2**32), 100))
    with path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print("Offset test frozen", rev)


def run(job):
    name, version, seed, keep = job
    bias, drift = CONDITIONS[name]
    controller = MODELS[version]()

    def sensor(obs):
        pose = obs.pose.copy()
        pose[0] += bias + drift*obs.t
        return controller(obs._replace(pose=pose))

    row, states, commands = score(draw(seed), sensor)
    saved = (states, commands) if keep else None
    return dict(condition=name, version=version, bias_m=bias, drift_m_s=drift, **row), saved


def replay(manifest, out):
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    seeds = meta["seeds"]
    if meta["sha256"] != files() or len(set(seeds)) != 100 or len(seeds) != 100 or any(
            type(s) is not int or not 2**31 <= s < 2**32 for s in seeds):
        raise ValueError("Manifest or code mismatch")
    out.mkdir(parents=True, exist_ok=True)
    if any((out/n).exists() for n in ("offset.csv", "offset-first.npz")):
        raise FileExistsError("Choose a fresh output location")
    rows, first = [], {}
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name in CONDITIONS:
            for version in MODELS:
                jobs = [(name, version, seed, name=="plus15" and idx==0)
                        for idx, seed in enumerate(seeds)]
                for row, saved in pool.map(run, jobs):
                    rows.append(row)
                    if saved is not None:
                        first[version+"_states"], first[version+"_torques"] = saved
                group = rows[-100:]
                print(name, version, sum(r["ok"] for r in group), "/100, median end error cm",
                      round(100*statistics.median(r["end_dist"] for r in group), 3), flush=True)
    write_rows(out/"offset.csv", rows)
    np.savez_compressed(out/"offset-first.npz", **first)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["draw", "replay"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    args = parser.parse_args()
    if args.action == "draw":
        sample(args.manifest)
    elif args.output is None:
        parser.error("replay expects the manifest and output directory")
    else:
        replay(args.manifest, args.output)
