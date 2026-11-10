"""Critical ystar of properties 1-2 in Colin's paper units, for comparison with his Table 1.

The paper measures the distance from the line y = -x in chord lengths (the simulator's
units) on the grid 1, 2, ..., 45:
    property 1: x + y >= ystar   =>  e_x >= 0.5
    property 2: x + y <= -ystar  =>  e_x <= 0.5
This converts those regions to the network's normalised inputs with the normalisation
constants and finds the smallest proved ystar exactly with exact_bounds.py, by bisection
(a property proved at some ystar holds at every larger one). A ystar past the edge of the
input range is skipped: no input qualifies there, so it would hold without proving anything.

Usage: python Lab3/paper_units.py model.onnx [model.onnx ...]
"""
import multiprocessing as mp
import sys

import numpy as np

import drone_data as dd
import exact_bounds as eb

C, S = np.loadtxt(dd.NORMALISATION_CSV, delimiter=",")
L = np.array([0, 0, 0, 0, S[4], S[5]])   # raw x + y = L . (normalised inputs) + OFFSET
OFFSET = C[4] + C[5]
GRID = range(1, 46)


def critical(args):
    path, prop = args
    net = eb.ReluNet.from_onnx(path)
    # Over the input box, raw x + y runs from OFFSET to OFFSET + L.sum().
    grid = [g for g in GRID if (g < OFFSET + L.sum() if prop == "property1" else -g > OFFSET)]

    def holds(y):
        if prop == "property1":
            return eb.output_extreme(net, "min", linear=[(L, y - OFFSET, np.inf)]).bound >= 0.5 - eb.TOL
        return eb.output_extreme(net, "max", linear=[(L, -np.inf, -y - OFFSET)]).bound <= 0.5 + eb.TOL

    lo, hi = -1, len(grid)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if holds(grid[mid]) else (mid, hi)
    return grid[hi] if hi < len(grid) else "failed"


if __name__ == "__main__":
    paths = sys.argv[1:]
    jobs = [(p, prop) for p in paths for prop in ("property1", "property2")]
    with mp.get_context("spawn").Pool(max(1, min(len(jobs), mp.cpu_count() - 2))) as pool:
        results = pool.map(critical, jobs)
    print(f"Input range: x + y from {OFFSET:.1f} to {OFFSET + L.sum():.1f} chord lengths")
    proved = lambda y: "failed" if y == "failed" else f"from {y}"
    for k, path in enumerate(paths):
        print(f"{path}: property 1 {proved(results[2 * k])}, property 2 {proved(results[2 * k + 1])}")
