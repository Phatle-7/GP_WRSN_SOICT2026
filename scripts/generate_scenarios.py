#!/usr/bin/env python3
"""Generate the 675 connected WRSN scenario files used in the experiments."""

import argparse
import math
import random
from pathlib import Path

DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "scenarios"

MAP_CONFIGS = [
    ("S", 100, 50, 50, [10, 15, 20, 25, 30]),
    ("M", 200, 100, 100, [25, 30, 35, 40, 45]),
    ("L", 500, 250, 250, [50, 75, 100, 125, 150]),
]

DISTRIBUTIONS = [
    ("Gau", "Gaussian"),
    ("Gam", "Gamma"),
    ("Uni", "Uniform"),
]

RC_VALUES = [30, 40, 50]
NUM_INSTANCES = 5
MAX_ITERATIONS = 30
MAX_FULL_RESAMPLE = 5
MAX_TRUNCATE_ATTEMPTS = 10000


def gen_gaussian(cx, cy, sigma, x_min, x_max, y_min, y_max):
    x, y = cx, cy
    for _ in range(MAX_TRUNCATE_ATTEMPTS):
        x = random.gauss(cx, sigma)
        y = random.gauss(cy, sigma)
        if x_min <= x <= x_max and y_min <= y <= y_max:
            return (x, y)
    return (max(x_min, min(x, x_max)), max(y_min, min(y, y_max)))


def gen_gamma(cx, cy, shape, scale, x_min, x_max, y_min, y_max):
    x, y = cx, cy
    for _ in range(MAX_TRUNCATE_ATTEMPTS):
        dx = random.gammavariate(shape, scale)
        dy = random.gammavariate(shape, scale)
        x = cx + random.choice([-1, 1]) * dx
        y = cy + random.choice([-1, 1]) * dy
        if x_min <= x <= x_max and y_min <= y <= y_max:
            return (x, y)
    return (max(x_min, min(x, x_max)), max(y_min, min(y, y_max)))


def gen_uniform(cx, cy, half):
    return (cx + random.uniform(-half, half), cy + random.uniform(-half, half))


def gen_points(dist_code, cx, cy, n, sigma, shape, scale, x_min, x_max, y_min, y_max, half):
    pts = []
    for _ in range(n):
        if dist_code == "Gau":
            pts.append(gen_gaussian(cx, cy, sigma, x_min, x_max, y_min, y_max))
        elif dist_code == "Gam":
            pts.append(gen_gamma(cx, cy, shape, scale, x_min, x_max, y_min, y_max))
        else:
            pts.append(gen_uniform(cx, cy, half))
    return pts


def check_connected(pts, cx, cy, thr):
    n = len(pts)
    visited = [False] * n
    stack = []
    for i in range(n):
        if math.hypot(pts[i][0] - cx, pts[i][1] - cy) <= thr:
            visited[i] = True
            stack.append(i)
    while stack:
        u = stack.pop()
        for v in range(n):
            if not visited[v] and math.hypot(pts[u][0] - pts[v][0], pts[u][1] - pts[v][1]) <= thr:
                visited[v] = True
                stack.append(v)
    return visited


def gen_scenario(map_size, cx, cy, num_sensors, dist_code, rc, seed):
    random.seed(seed)
    sigma = map_size / 6.0
    gamma_shape = 2.0
    gamma_scale = map_size / 8.0
    x_min, x_max = 0, map_size
    y_min, y_max = 0, map_size
    half = map_size / 2.0
    thr = 2.0 * rc

    for full_try in range(MAX_FULL_RESAMPLE + 1):
        if full_try > 0:
            random.seed(seed + 999999 + (full_try - 1) * 7777)
        pts = gen_points(dist_code, cx, cy, num_sensors, sigma, gamma_shape, gamma_scale,
                         x_min, x_max, y_min, y_max, half)
        for _ in range(MAX_ITERATIONS):
            visited = check_connected(pts, cx, cy, thr)
            isolated = [i for i in range(len(pts)) if not visited[i]]
            if not isolated:
                return pts
            new_pts = gen_points(dist_code, cx, cy, len(isolated), sigma, gamma_shape, gamma_scale,
                                 x_min, x_max, y_min, y_max, half)
            for idx, i in enumerate(isolated):
                pts[i] = new_pts[idx]
    return None


def format_scenario(map_type, map_size, cx, cy, num_sensors, dist_code, rc, instance, pts):
    dist_name = dict(DISTRIBUTIONS)[dist_code]
    lines = [
        f"type: {map_type}",
        f"map_size: {map_size}",
        f"depot: [{cx}, {cy}]",
        f"communication_range: {rc}",
        f"threshold: {2.0 * rc}",
        f"num_sensors: {num_sensors}",
        f"distribution: {dist_name}",
        f"instance: {instance}",
        "",
        "sensors:",
    ]
    for x, y in pts:
        lines.append(f"- [{x:.6f}, {y:.6f}]")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    ok = 0
    failed = []
    for map_type, map_size, cx, cy, counts in MAP_CONFIGS:
        for dist_code, _ in DISTRIBUTIONS:
            for n in counts:
                for rc in RC_VALUES:
                    for inst in range(1, NUM_INSTANCES + 1):
                        total += 1
                        seed = 42 + total * 1000 + inst
                        pts = gen_scenario(map_size, cx, cy, n, dist_code, rc, seed)
                        name = f"{map_type}_{dist_code}_{n}_{rc}_{inst}.txt"
                        if pts is not None:
                            (args.out_dir / name).write_text(
                                format_scenario(map_type, map_size, cx, cy, n, dist_code, rc, inst, pts),
                                encoding="utf-8",
                            )
                            ok += 1
                        else:
                            failed.append(name)

    print(f"Generated {ok}/{total} scenarios in {args.out_dir}")
    if failed:
        print(f"Failed ({len(failed)}): {', '.join(failed[:10])}")


if __name__ == "__main__":
    main()
