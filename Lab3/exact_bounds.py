"""Exact worst-case outputs of the Lab 3 networks, as mixed-integer linear programs.

Marabou answers yes/no questions ("is e_x >= 0.5 everywhere x + y >= 1.5?"), and some
take minutes: the notebook's caps (60 s, 300 s) then turn true properties into "not
proved". These networks are small (6 inputs, one hidden layer of ReLUs), so the exact
smallest or largest output over a region can instead be computed directly: each ReLU
becomes a binary choice (active / inactive) in a MILP, solved by HiGHS (part of SciPy).
One solve gives the exact limit that a binary search of Marabou queries approximates,
usually in 10-60 s. This is the standard complete encoding of ReLU networks (Tjeng et
al., "Evaluating robustness of neural networks with mixed integer programming", 2019).

Every answer comes with a witness: the input where the worst case happens, which the
network itself (onnxruntime / Keras) can be run on to check it. Results are reported
from the solver's proven bound (its "dual bound"), not just the best point found, so a
reported limit is guaranteed for the whole region.

Regions are boxes on the 6 normalised inputs (vx, vy, omega, theta, x, y) plus linear
constraints, e.g. x + y >= 1 + ystar.
"""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import multiprocessing as mp
import os
import pickle
import subprocess
import sys
import tempfile
import time

import numpy as np
import onnx
from onnx import numpy_helper
from scipy.optimize import Bounds, LinearConstraint, milp

# Colin's property 3 pitch band, in normalised units (see robustness.vcl).
P3_THETA = (0.19154150355108912, 0.2503992623516354)
SUM_XY = np.array([0, 0, 0, 0, 1, 1], float)   # coefficients of x + y
TOL = 1e-6                                      # solver tolerance when comparing with a limit


class ReluNet:
    """A dense ReLU network read from ONNX (MatMul, Add, Relu nodes, as tf2onnx writes them)."""

    def __init__(self, layers):
        self.layers = layers            # [(W (n_in, n_out), b (n_out,)), ...]; ReLU between layers

    @classmethod
    def from_onnx(cls, path):
        model = onnx.load(path)
        init = {t.name: numpy_helper.to_array(t).astype(float) for t in model.graph.initializer}
        layers, W = [], None
        for node in model.graph.node:
            if node.op_type == "MatMul":
                W = init[node.input[1]]
            elif node.op_type in ("Add", "BiasAdd"):
                b = init[node.input[1]] if node.input[1] in init else init[node.input[0]]
                layers.append((W, b.ravel()))
                W = None
            elif node.op_type == "Gemm":
                layers.append((init[node.input[1]].T if any(a.name == "transB" and a.i for a in node.attribute)
                               else init[node.input[1]], init[node.input[2]].ravel()))
            elif node.op_type not in ("Relu", "Identity", "Cast", "Reshape", "Flatten"):
                raise ValueError(f"unsupported ONNX node {node.op_type} in {path}")
        return cls(layers)

    def __call__(self, X):
        h = np.atleast_2d(np.asarray(X, float))
        for i, (W, b) in enumerate(self.layers):
            h = h @ W + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return h[:, 0]


@dataclass
class Extreme:
    value: float        # output at the witness (the worst case found)
    bound: float        # proven bound: no input in the region does better (lower for min, upper for max)
    x: np.ndarray       # witness input
    optimal: bool       # solver closed the gap (value and bound agree)
    seconds: float


def output_extreme(net, sense, lo=None, hi=None, linear=(), time_limit=600):
    """Smallest (sense="min") or largest ("max") output over {lo <= x <= hi} and each linear
    constraint (coeffs, low, high), meaning low <= coeffs . x <= high. None if the region is empty."""
    t0 = time.time()
    lo = np.zeros(6) if lo is None else np.asarray(lo, float)
    hi = np.ones(6) if hi is None else np.asarray(hi, float)
    # Variables: inputs, then per hidden layer its post-ReLU values, then one binary
    # per unstable ReLU (bounds straddling 0). Pre-activations are written in place.
    n_in = len(lo)
    var_lo, var_hi, integrality = list(lo), list(hi), [0] * n_in
    rows, row_lo, row_hi = [], [], []
    prev = list(range(n_in))                 # variable indices of the previous layer's outputs
    prev_lo, prev_hi = lo.copy(), hi.copy()
    *hidden, (W_out, b_out) = net.layers
    pending = []                              # rows built before the variable count is final

    def new_var(l, u, integer=False):
        var_lo.append(l); var_hi.append(u); integrality.append(int(integer))
        return len(var_lo) - 1

    for W, b in hidden:
        # interval bounds on each pre-activation z = W^T h + b
        z_lo = b + np.minimum(W * prev_lo[:, None], W * prev_hi[:, None]).sum(0)
        z_hi = b + np.maximum(W * prev_lo[:, None], W * prev_hi[:, None]).sum(0)
        out, out_lo, out_hi = [], np.maximum(z_lo, 0), np.maximum(z_hi, 0)
        for j in range(W.shape[1]):
            h = new_var(out_lo[j], out_hi[j])
            out.append(h)
            z = {p: W[k, j] for k, p in enumerate(prev)}
            if z_hi[j] <= 0:                                    # always off: h = 0 (by its bounds)
                continue
            if z_lo[j] >= 0:                                    # always on: h = z
                pending.append(({**z, h: -1.0}, -b[j], -b[j]))
                continue
            a = new_var(0, 1, integer=True)                     # unstable: a = 1 if on
            pending.append(({**z, h: -1.0}, -np.inf, -b[j]))               # h >= z
            pending.append(({**z, h: -1.0, a: z_lo[j]}, z_lo[j] - b[j], np.inf))  # h <= z - z_lo (1 - a)
            pending.append(({h: 1.0, a: -z_hi[j]}, -np.inf, 0.0))            # h <= z_hi a
        prev, prev_lo, prev_hi = out, out_lo, out_hi
    for coeffs, l, u in linear:
        pending.append(({k: float(c) for k, c in enumerate(coeffs) if c}, l, u))

    nv = len(var_lo)
    for terms, l, u in pending:
        r = np.zeros(nv)
        for k, c in terms.items():
            r[k] += c
        rows.append(r); row_lo.append(l); row_hi.append(u)
    sign = 1.0 if sense == "min" else -1.0
    c = np.zeros(nv)
    c[prev] = sign * W_out[:, 0]
    res = milp(c, constraints=LinearConstraint(np.array(rows), row_lo, row_hi) if rows else None,
               bounds=Bounds(var_lo, var_hi), integrality=integrality,
               options={"mip_rel_gap": 1e-9, "time_limit": time_limit})
    if res.x is None:
        if res.status == 2:     # infeasible: the region is empty
            return None
        raise RuntimeError(f"HiGHS gave no solution ({res.message})")
    value = sign * res.fun + b_out[0]
    dual = getattr(res, "mip_dual_bound", None)
    bound = value if dual is None or not np.isfinite(dual) else sign * dual + b_out[0]
    # The bound must be on the safe side of the witness value.
    bound = min(bound, value) if sense == "min" else max(bound, value)
    return Extreme(value, bound, res.x[:n_in], res.status == 0, time.time() - t0)


# ---- regions ---------------------------------------------------------------------------

def above(t):
    """x + y >= t"""
    return [(SUM_XY, t, np.inf)]


def below(t):
    """x + y <= t"""
    return [(SUM_XY, -np.inf, t)]


# Realistic flight states: motion (vx, vy, omega, theta) inside the range of the training
# data along its 4 principal directions, with a 2% margin. It keeps 26% of the [0, 1]^4
# motion box, contains every real flight state, and leaves out impossible combinations
# (e.g. both velocities at the bottom of their range). Rows: (coefficients, low, high).
# A guarantee over this region is "for every realistic flight state", not "for every
# input": Colin should agree it is the right region before it is used as a result.
REALISTIC_MOTION = [
    (np.array([-0.6567782060871874, -0.49886807572985814, -0.017587843780589033, 0.565211198383077, 0, 0]),
     -1.20086108325774, 0.5619783207479214),
    (np.array([-0.0195444073046649, 0.2492617341061755, 0.9413530388879461, 0.22658565759977117, 0, 0]),
     0.1760186326109251, 1.2840318546037248),
    (np.array([-0.5813496821102575, -0.1224771239388756, 0.20742911618839072, -0.7771776264016267, 0, 0]),
     -0.8060102087631067, -0.4972313441525506),
    (np.array([-0.47988847794285244, 0.8209741683144676, -0.2655527926512572, 0.15871413929823197, 0, 0]),
     -0.12394490841838202, 0.5719120179822326),
]


def p3_box():
    lo, hi = np.zeros(6), np.ones(6)
    lo[3], hi[3] = P3_THETA
    return lo, hi


# ---- properties ------------------------------------------------------------------------

def _solve(args):
    net, sense, lo, hi, linear, *time_limit = args
    net = net if isinstance(net, ReluNet) else ReluNet.from_onnx(net)
    return output_extreme(net, sense, lo, hi, linear, *time_limit)


def solve_many(jobs, workers=None, isolated=False):
    """Run output_extreme for many (network or onnx_path, sense, lo, hi, linear[, time_limit])
    jobs in parallel processes.

    Worker processes are started fresh ("spawn") and re-import the calling script. That is
    fine from a notebook or a script with an `if __name__ == "__main__"` guard; from a script
    that does its work at import time (pdt_training.py), pass isolated=True to solve in a
    separate Python process instead.
    """
    workers = workers or max(1, mp.cpu_count() - 2)
    if isolated:
        with tempfile.TemporaryDirectory() as d:
            src, dst = os.path.join(d, "jobs.pkl"), os.path.join(d, "results.pkl")
            with open(src, "wb") as f:
                pickle.dump((jobs, workers), f)
            subprocess.run([sys.executable, "-c", "import sys, exact_bounds; exact_bounds._solve_file(*sys.argv[1:])",
                            src, dst], check=True, cwd=os.path.dirname(os.path.abspath(__file__)))
            with open(dst, "rb") as f:
                return pickle.load(f)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
        return list(pool.map(_solve, jobs))


def _solve_file(src, dst):
    with open(src, "rb") as f:
        jobs, workers = pickle.load(f)
    with open(dst, "wb") as f:
        pickle.dump(solve_many(jobs, workers), f)


def property_jobs(path, ystar_values, extra=()):
    """Jobs for Colin's three properties at each ystar; extra = more linear constraints (e.g. realistic states)."""
    jobs = []
    for y in ystar_values:
        jobs.append((path, "min", None, None, above(1 + y) + list(extra)))                  # P1: e_x >= 0.5
        jobs.append((path, "max", None, None, below(1 - y) + list(extra)))                  # P2: e_x <= 0.5
        lo, hi = p3_box()
        band = [(SUM_XY, 1 - y, 1 + y)] + list(extra)
        jobs.append((path, "min", lo, hi, band))                                             # P3: e_x >= -0.1
        jobs.append((path, "max", lo, hi, band))                                             # P3: e_x <= 1.1
    return jobs


def property_verdicts(ystar_values, results):
    """{ystar: {"property1": (proved, bound), ...}} from property_jobs results (same order)."""
    out = {}
    for i, y in enumerate(ystar_values):
        p1, p2, p3lo, p3hi = results[4 * i:4 * i + 4]
        out[y] = {
            "property1": (p1 is None or p1.bound >= 0.5 - TOL, None if p1 is None else p1.bound),
            "property2": (p2 is None or p2.bound <= 0.5 + TOL, None if p2 is None else p2.bound),
            "property3": ((p3lo is None or p3lo.bound >= -0.1 - TOL) and (p3hi is None or p3hi.bound <= 1.1 + TOL),
                          None if p3lo is None else (p3lo.bound, p3hi.bound)),
        }
    return out


def critical_ystar(verdicts):
    """Same summary as the Marabou sweep: smallest ystar proved for properties 1-2, largest for 3."""
    ys = sorted(verdicts)
    ok = {p: [y for y in ys if verdicts[y][p][0]] for p in ("property1", "property2", "property3")}
    return {"property1 critical ystar": min(ok["property1"]) if ok["property1"] else "failed",
            "property2 critical ystar": min(ok["property2"]) if ok["property2"] else "failed",
            "property3 largest ystar": max(ok["property3"]) if ok["property3"] else "failed"}


def envelope_jobs(path, thresholds_above, thresholds_below, extra=()):
    """Step 10: smallest e_x for x + y >= t, largest for x + y <= t."""
    return ([(path, "min", None, None, above(t) + list(extra)) for t in thresholds_above] +
            [(path, "max", None, None, below(t) + list(extra)) for t in thresholds_below])


def envelope_limits(thresholds_above, thresholds_below, results):
    """{("aboveLine", t): L, ("belowLine", t): U} on the clipped output e_x in [0, 1]; None where
    nothing is guaranteed (L = 0 or U = 1). Uses the proven bounds."""
    out = {}
    for t, r in zip(thresholds_above, results[:len(thresholds_above)]):
        L = 1.0 if r is None else min(1.0, max(0.0, r.bound))
        out[("aboveLine", t)] = L if L > 0 else None
    for t, r in zip(thresholds_below, results[len(thresholds_above):]):
        U = 0.0 if r is None else min(1.0, max(0.0, r.bound))
        out[("belowLine", t)] = U if U < 1 else None
    return out


# ---- critical ystar by bisection ----------------------------------------------------------

def property_holds(net, prop, ystar, extra=(), time_limit=600):
    """(holds, proven bound) for one of Colin's properties at ystar, exactly."""
    if prop == "property1":
        r = output_extreme(net, "min", linear=above(1 + ystar) + list(extra), time_limit=time_limit)
        return (r is None or r.bound >= 0.5 - TOL), None if r is None else r.bound
    if prop == "property2":
        r = output_extreme(net, "max", linear=below(1 - ystar) + list(extra), time_limit=time_limit)
        return (r is None or r.bound <= 0.5 + TOL), None if r is None else r.bound
    lo, hi = p3_box()
    band = [(SUM_XY, 1 - ystar, 1 + ystar)] + list(extra)
    rlo = output_extreme(net, "min", lo, hi, band, time_limit)
    rhi = output_extreme(net, "max", lo, hi, band, time_limit)
    if rlo is None:
        return True, None
    return (rlo.bound >= -0.1 - TOL and rhi.bound <= 1.1 + TOL), (rlo.bound, rhi.bound)


def critical_ystar_search(args):
    """Critical ystar of one property on a grid, by bisection.

    Properties 1-2 hold on a smaller region as ystar grows, so once proved at some ystar
    they hold at every larger one (critical = smallest proved). Property 3's region grows
    with ystar (critical = largest proved). Either way the proved values form one block,
    so a bisection over the grid finds the boundary with ~log2(len(grid)) exact solves.
    Returns (critical ystar or "failed", {ystar: (holds, bound)} for the values solved).
    """
    net, prop, grid, extra = args
    net = net if isinstance(net, ReluNet) else ReluNet.from_onnx(net)
    grid = sorted(grid)
    solved = {}

    def ok(i):
        if grid[i] not in solved:
            solved[grid[i]] = property_holds(net, prop, grid[i], extra)
        return solved[grid[i]][0]

    if prop in ("property1", "property2"):          # find the first proved index
        lo, hi = -1, len(grid)                       # invariant: grid[lo] fails (or none), grid[hi] holds (or none)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        return (grid[hi] if hi < len(grid) else "failed"), solved
    lo, hi = -1, len(grid)                           # property 3: find the last proved index
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return (grid[lo] if lo >= 0 else "failed"), solved


def critical_ystars(paths, grid, extra=(), workers=None):
    """{model name: {prop: (critical, solved)}} for every model and property, in parallel."""
    jobs = [(name, prop) for name in paths for prop in ("property1", "property2", "property3")]
    workers = workers or max(1, mp.cpu_count() - 2)
    with ProcessPoolExecutor(min(workers, len(jobs)), mp_context=mp.get_context("spawn")) as pool:
        out = list(pool.map(critical_ystar_search, [(paths[n], p, grid, tuple(extra)) for n, p in jobs]))
    res = {}
    for (name, prop), r in zip(jobs, out):
        res.setdefault(name, {})[prop] = r
    return res
