"""Re-run a named policy only on the fixed development cases."""
import csv
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import statistics
from pathlib import Path
import sys

from arena import draw, score
from policy import POLICIES


def run(job):
    version, i = job
    row, _, _ = score(draw(i), POLICIES[version]())
    return {"version": version, **row}


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def stats(rows):
    print(rows[0]["version"], "pass", sum(r["ok"] for r in rows), "/", len(rows))
    print(Counter(r["failure"] for r in rows))
    for key in ("end_x", "end_y", "end_dist", "hold_yaw", "hold_speed", "z_min", "tilt_max"):
        vs = [r[key] for r in rows]
        print(key, "min/median/max", *(round(v, 4) for v in (min(vs), statistics.median(vs), max(vs))))


if __name__ == "__main__":
    version = sys.argv[1]
    with ProcessPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(run, [(version, i) for i in range(20)]))
    stats(results)
    if len(sys.argv) == 3:
        write_rows(Path(sys.argv[2]), results)
