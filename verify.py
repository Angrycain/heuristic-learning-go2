"""Recompute scores from the archived tracks without stepping the simulator."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess

import numpy as np

from arena import draw
from evaluate import load_draw, ROOT, VERSIONS


def require(condition, label):
    if not condition:
        raise ValueError("Audit mismatch: " + label)


def check_track(t, row):
    label = f"{row['seed']}/{row['version']}"
    require(t.shape == (2501, 9) and np.isfinite(t).all(), label+" samples")
    x, y, z, w, a, b, c, vx, vy = t.T
    require(np.allclose(w*w+a*a+b*b+c*c, 1., rtol=0, atol=1.e-10), label+" quaternion")
    # Rotation matrix entries for body up and the projected forward axis.
    up_z = w*w-a*a-b*b+c*c
    forward_x = w*w+a*a-b*b-c*c
    forward_y = 2*(a*b+w*c)
    yaw = np.degrees(np.arctan2(forward_y, forward_x))
    tilt = np.degrees(np.arccos(up_z.clip(-1, 1)))
    distance = np.hypot(x-2., y)
    speed = np.hypot(vx, vy)
    calculated = dict(end_x=x[-1], end_y=y[-1], end_dist=distance[-1],
                      z_min=z.min(), tilt_max=tilt.max(), hold_dist=distance[-251:].max(),
                      hold_yaw=abs(yaw[-251:]).max(), hold_speed=speed[-251:].max())
    for field, val in calculated.items():
        require(math.isclose(float(row[field]), val, rel_tol=1e-9, abs_tol=1e-9), label+" "+field)
    reasons = [key for key, failed in [
        ("height", np.any(z < .18)), ("tilt", np.any(tilt > 40.)),
        ("distance", np.any(distance[-251:] > .15)),
        ("yaw", np.any(abs(yaw[-251:]) > 12.)), ("speed", np.any(speed[-251:] > .1))]
        if failed]
    require((row["ok"], row["failure"]) == (str(not reasons), "+".join(reasons)), label+" verdict")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify(directory, manifest, compare=None):
    meta = load_draw(manifest)
    for filename, key in (("main", "primary"), ("stress", "stress")):
        rows = read_rows(directory/(filename+".csv"))
        with np.load(directory/(filename+".npz"), allow_pickle=False) as f:
            tracks = f["tracks"]
        count = len(meta[key])*len(VERSIONS)
        require(len(rows) == count and tracks.shape == (count, 2501, 9), filename+" count")
        for idx, row in enumerate(rows):
            case = draw(meta[key][idx//3], key=="stress")
            require(row["version"] == VERSIONS[idx%3], "version order")
            for name, value in asdict(case).items():
                require(row[name] == str(value), filename+" "+name)
            check_track(tracks[idx], row)
        if filename == "main":
            example = json.loads((directory/"demo.json").read_text(encoding="utf-8"))
            first = draw(meta[key][0])
            require(example["seed"] == first.seed and example["push_N"] == first.push_N
                    and example["push_t"] == first.push_tick*.004 and example["push_dur"] == .1
                    and example["dt"] == .02 and example["goal"] == [2., 0.]
                    and example["radius"] == .15, "first simulation")
            with np.load(directory/"first.npz", allow_pickle=False) as f:
                for i, label in enumerate(("baseline", "timed", "final")):
                    version = VERSIONS[i]
                    state, tau = f[version+"_states"], f[version+"_torques"]
                    digest = hashlib.sha256(state.astype("<f8").tobytes() + tau.astype("<f8").tobytes())
                    require(digest.hexdigest() == rows[i]["trace_sha256"], version+" trace")
                    require(np.array_equal(state[:, [0,1,2,3,4,5,6,19,20]], tracks[i]), version+" poses")
                    require(np.array_equal(example[label]["frames"], state[::5,:19])
                            and example[label]["version"] == version
                            and str(example[label]["ok"]) == rows[i]["ok"], version+" movie")
        if compare:
            other = read_rows(compare/(filename+".csv"))
            require(rows == other, filename+" exact replay, including full trajectory hashes")
        print(f"{filename}: {count} records match the seed list, inputs, metrics and verdicts")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT/"results")
    parser.add_argument("--manifest", type=Path, default=ROOT/"results/draw.json")
    parser.add_argument("--git", action="store_true", help="Check files against the frozen Git objects")
    parser.add_argument("--compare", type=Path, help="Require exact CSV and trace hash match with a replay")
    args = parser.parse_args()
    meta = verify(args.directory, args.manifest, args.compare)
    if args.git:
        rev = meta["freeze"]
        require(len(rev)==40 and set(rev) <= set("0123456789abcdef"), "commit ID")
        for name, sha in meta["sha256"].items():
            data = subprocess.check_output(["git", "show", rev+":"+name], cwd=ROOT)
            require(hashlib.sha256(data).hexdigest() == sha, "git "+name)
        print("Git snapshot verified:", rev)


if __name__ == "__main__":
    main()
