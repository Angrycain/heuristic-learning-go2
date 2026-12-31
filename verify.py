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


def verify_supplement(directory, primary, compare):
    """Validate archived trial summaries. Full traces need a simulation replay."""
    from offset import CONDITIONS, MODELS, files
    other = json.loads((directory/"offset-draw.json").read_text(encoding="utf-8"))
    seeds = other["seeds"]
    require(other["sha256"] == files(), "offset snapshot")
    require(len(seeds) == len(set(seeds)) == 100 and all(
        type(s) is int and 2**31 <= s < 2**32 for s in seeds), "new offset cases")
    groups = {
        "offset": [(name, v, bias, drift, s) for name, (bias, drift) in CONDITIONS.items()
                   for v in MODELS for s in seeds],
        "exploratory": [(name, "V3", bias, 0., s) for name, bias in
                        (("no_push", 0.), ("ahead_10cm", .10), ("ahead_15cm", .15))
                        for s in primary["primary"]],
    }
    for filename, expected in groups.items():
        rows = read_rows(directory/(filename+".csv"))
        require(len(rows) == len(expected), filename+" size")
        for row, (condition, version, bias, drift, seed) in zip(rows, expected):
            require(row["condition"] == condition, "condition order")
            case = asdict(draw(seed))
            if condition == "no_push":
                case["push_N"] = 0.
            require(all(row[k] == str(v) for k,v in case.items()), "case assignment")
            if filename == "offset":
                require(row["version"] == version and float(row["bias_m"]) == bias
                        and float(row["drift_m_s"]) == drift, "offset inputs")
            else:
                require(float(row["bias_x_m"]) == bias, "probe bias")
            require(math.isclose(math.hypot(float(row["end_x"])-2, float(row["end_y"])),
                                 float(row["end_dist"]), abs_tol=1e-10), "end distance")
            vals = [float(row[k]) for k in ("z_min", "tilt_max", "hold_dist", "hold_yaw", "hold_speed")]
            require(all(map(math.isfinite, vals)), "score finite")
            failed = [vals[0]<.18, vals[1]>40, vals[2]>.15, vals[3]>12, vals[4]>.10]
            names = ("height", "tilt", "distance", "yaw", "speed")
            reason = "+".join(name for name, fail in zip(names, failed) if fail)
            require((row["ok"], row["failure"]) == (str(not reason), reason), "summary verdict")
            if condition == "plus15" and seed == seeds[0]:
                with np.load(directory/"offset-first.npz", allow_pickle=False) as f:
                    state, tau = f[version+"_states"], f[version+"_torques"]
                    digest = hashlib.sha256(state.astype("<f8").tobytes() + tau.astype("<f8").tobytes())
                    require(digest.hexdigest() == row["trace_sha256"], "offset demonstration")
                    check_track(state[:, [0,1,2,3,4,5,6,19,20]], row)
        if compare:
            require(rows == read_rows(compare/(filename+".csv")), filename+" exact replay")
        print(f"{filename}: {len(rows)} summaries match case assignments and thresholds")
    return other


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=ROOT/"results")
    parser.add_argument("--manifest", type=Path, default=ROOT/"results/draw.json")
    parser.add_argument("--git", action="store_true", help="Check files against the frozen Git objects")
    parser.add_argument("--extended", action="store_true", help="Include post-hoc and V4 diagnostics")
    parser.add_argument("--compare", type=Path, help="Require exact CSV and trace hash match with a replay")
    args = parser.parse_args()
    meta = verify(args.directory, args.manifest, args.compare)
    snapshots = [meta]
    if args.extended:
        snapshots.append(verify_supplement(args.directory, meta, args.compare))
    for meta in snapshots if args.git else []:
        rev = meta["freeze"]
        require(len(rev)==40 and set(rev) <= set("0123456789abcdef"), "commit ID")
        for name, sha in meta["sha256"].items():
            data = subprocess.check_output(["git", "show", rev+":"+name], cwd=ROOT)
            require(hashlib.sha256(data).hexdigest() == sha, "git "+name)
        print("Git snapshot verified:", rev)


if __name__ == "__main__":
    main()
