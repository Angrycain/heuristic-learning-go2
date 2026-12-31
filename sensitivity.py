"""Post-hoc controls, separate from the frozen primary and stress tests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import statistics

import numpy as np

from arena import draw, score
from dev import write_rows
from evaluate import load_draw
from policy import V3


def probe(job):
    seed, condition, bias = job
    case = draw(seed)
    if condition == "no_push":
        case = replace(case, push_N=0.)
    controller = V3()

    def observe(obs):
        # The simulator and the scorer retain the true pose.
        noisy = obs.pose.copy()
        noisy[0] += bias
        return controller(obs._replace(pose=noisy))

    row, states, _ = score(case, observe)
    return {"condition": condition, "bias_x_m": bias, **row}, states[:, 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Directory with draw.json and main.npz")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Choose a new output file")
    manifest = load_draw(args.data/"draw.json")
    with np.load(args.data/"main.npz", allow_pickle=False) as f:
        original = f["tracks"][2::3, :, 1].copy()
    rows = []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for name, bias in [("no_push", 0.), ("ahead_10cm", .10), ("ahead_15cm", .15)]:
            jobs = [(seed, name, bias) for seed in manifest["primary"]]
            for i, (row, y) in enumerate(pool.map(probe, jobs)):
                row["max_delta_y_m"] = float(np.max(np.abs(y - original[i])))
                rows.append(row)
            group = rows[-len(jobs):]
            print(name, "pass", sum(r["ok"] for r in group), "/", len(group),
                  "median end error", round(statistics.median(r["end_dist"] for r in group), 5),
                  "median peak lateral difference", round(statistics.median(
                      r["max_delta_y_m"] for r in group), 5))
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
