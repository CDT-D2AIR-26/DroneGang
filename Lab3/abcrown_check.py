"""alpha-beta-CROWN as a third verifier for Lab 3: properties 1-3 and robustness.

alpha-beta-CROWN (github.com/Verified-Intelligence/alpha-beta-CROWN, winner of VNN-COMP
2021-2026) bounds the network's output over a box of inputs on the GPU, and splits the box
into smaller boxes until each one is proved or a counterexample is found. It lives in its
own environment (see SETUP.md); set ABCROWN_DIR if it is not in ~/tools/alpha-beta-CROWN.
Everything here reports "not installed" if it is missing.

Like most VNN-COMP tools it accepts only box inputs (each input between two numbers), and
properties 1-3 constrain x + y. So each network gets a second output that copies x + y
(`augment`; the controller's output is unchanged), and the x + y condition moves to the
outputs, where VNN-LIB allows it. Property 2's counterexample, for example, is an input in
[0, 1]^6 with e_x >= 0.5 and x + y <= 1 - ystar.

One query runs at a time and has the GPU to itself (a lock around every run): its batch of
sub-boxes then fills the GPU, instead of several queries competing for its memory. Every
counterexample is run through the original network before it counts, and one that does not
break the property there is reported as a false counterexample.

Command line (properties 1-3 for each model):
    python abcrown_check.py model.onnx [model.onnx ...]
"""
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

import exact_bounds

ABCROWN_DIR = Path(os.environ.get("ABCROWN_DIR", "~/tools/alpha-beta-CROWN")).expanduser()
PYTHON = ABCROWN_DIR / ".venv" / "bin" / "python"
TIMEOUT = 700            # seconds per query; one that runs out counts as "timeout", never as proved
# alpha-beta-CROWN's settings for ACAS Xu, the closest standard benchmark: few
# inputs, so it splits the input box; it tries an attack (PGD) before branch and bound.
CONFIG = """\
general:
  device: {device}
  complete_verifier: bab
  verify_onnxruntime_output: true
model:
  input_shape: [-1, 6]
solver:
  batch_size: 16384
  bound_prop_method: crown
bab:
  branching:
    method: naive
    input_split:
      enable: true
      reorder_bab: true
attack:
  pgd_order: before
  pgd_restarts: 10000
  pgd_restart_when_stuck: true
"""
_GPU = threading.Lock()   # one alpha-beta-CROWN process at a time
_device = None


def available():
    return PYTHON.exists() and (ABCROWN_DIR / "complete_verifier" / "abcrown.py").exists()


def _env():
    """The environment for alpha-beta-CROWN's processes. Lab 3 hides the GPU from TensorFlow
    with CUDA_VISIBLE_DEVICES=-1, which they would inherit, so that setting is dropped here;
    a choice of a particular GPU is kept."""
    env = dict(os.environ)
    if env.get("CUDA_VISIBLE_DEVICES", "").strip() in ("", "-1"):
        env.pop("CUDA_VISIBLE_DEVICES", None)
    return env


def device():
    """cuda if alpha-beta-CROWN's PyTorch sees a GPU, else cpu (checked once)."""
    global _device
    if _device is None:
        out = subprocess.run([str(PYTHON), "-c", "import torch; print(torch.cuda.is_available())"],
                             capture_output=True, text=True, env=_env())
        _device = "cuda" if out.stdout.strip() == "True" else "cpu"
    return _device


# ---- networks with x + y as a second output -------------------------------------------

def augment(src, dst):
    """Copy of the ONNX network with outputs [e_x, x + y]; checked against the original."""
    m = onnx.load(src)
    g = m.graph
    init = {t.name for t in g.initializer}
    x = next(i for i in g.input if i.name not in init)
    y = g.output[0]
    batch = y.type.tensor_type.shape.dim[0]
    g.initializer.append(numpy_helper.from_array(exact_bounds.SUM_XY.astype(np.float32).reshape(6, 1), "xy_coeffs"))
    g.node.append(helper.make_node("MatMul", [x.name, "xy_coeffs"], ["xy_sum"]))
    g.node.append(helper.make_node("Concat", [y.name, "xy_sum"], ["ex_and_xy"], axis=1))
    del g.output[:]
    g.output.append(helper.make_tensor_value_info(
        "ex_and_xy", TensorProto.FLOAT, [batch.dim_param or batch.dim_value or 1, 2]))
    onnx.checker.check_model(m)
    onnx.save(m, dst)
    import onnxruntime as ort
    X = np.random.default_rng(0).random((10_000, 6)).astype(np.float32)

    def outputs(path):
        s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        return s.run(None, {s.get_inputs()[0].name: X})[0]

    a, b = outputs(src), outputs(dst)
    assert np.abs(b[:, 0] - a[:, 0]).max() < 1e-6 and np.abs(b[:, 1] - X[:, 4] - X[:, 5]).max() < 1e-6, dst


# ---- queries (VNN-LIB 1.0, which alpha-beta-CROWN reads) -----------------------------------

def _num(v):
    return repr(round(float(v), 12))


def query(lo, hi, xy, ex):
    """VNN-LIB 1.0 for a counterexample: inputs in the box [lo, hi], conditions on x + y
    (output Y_1) as [(op, value)], and on e_x (Y_0) as alternatives [(op, value)], any one
    of which breaks the property. VNN-LIB 1.0 has no strict comparisons, so e_x > 0.5 is
    written e_x >= 0.5, as Vehicle does for Marabou; the replay uses the strict condition."""
    lines = [f"(declare-const X_{i} Real)" for i in range(6)] + ["(declare-const Y_0 Real)", "(declare-const Y_1 Real)"]
    lines += [f"(assert (>= X_{i} {_num(lo[i])}))\n(assert (<= X_{i} {_num(hi[i])}))" for i in range(6)]
    xy = [f"({op} Y_1 {_num(v)})" for op, v in xy]
    ex = [f"({'<=' if op in ('<', '<=') else '>='} Y_0 {_num(v)})" for op, v in ex]
    if len(ex) == 1:
        lines += [f"(assert {c})" for c in ex + xy]
    else:
        lines.append("(assert (or " + " ".join(f"(and {e} {' '.join(xy)})" for e in ex) + "))")
    return "\n".join(lines) + "\n"


def property_query(prop, ystar):
    """Colin's property 1, 2 or 3 at ystar, as a counterexample query on the augmented network."""
    lo, hi = np.zeros(6), np.ones(6)
    if prop == "property1":        # x + y >= 1 + ystar (so x, y >= ystar each) and e_x < 0.5
        lo[4] = lo[5] = ystar
        return query(lo, hi, [(">=", 1 + ystar)], [("<", 0.5)])
    if prop == "property2":        # x + y <= 1 - ystar (so x, y <= 1 - ystar each) and e_x > 0.5
        hi[4] = hi[5] = 1 - ystar
        return query(lo, hi, [("<=", 1 - ystar)], [(">", 0.5)])
    lo[3], hi[3] = exact_bounds.P3_THETA   # near the line, pitch in Colin's band, e_x outside [-0.1, 1.1]
    return query(lo, hi, [(">=", 1 - ystar), ("<=", 1 + ystar)], [("<", -0.1), (">", 1.1)])


def vehicle_to_vnnlib1(text):
    """Vehicle writes VNN-LIB 2.0 (model_X[i], model_Y[j], strict < >), which alpha-beta-CROWN
    does not read as Vehicle writes it. Converts the shape Vehicle uses for robustness queries:
    one box per input, comparisons of single variables with constants (written variable first,
    as alpha-beta-CROWN's reader requires)."""
    n_in = int(re.search(r"declare-input \w+ \w+ \[(\d+)\]", text).group(1))
    n_out = int(re.search(r"declare-output \w+ \w+ \[(\d+)\]", text).group(1))
    lines = [f"(declare-const X_{i} Real)" for i in range(n_in)] + [f"(declare-const Y_{j} Real)" for j in range(n_out)]
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("(assert "):
            continue
        body = line[len("(assert "):-1]
        both = re.fullmatch(r"\(and (\([^()]*\)) (\([^()]*\))\)", body)
        for c in (both.groups() if both else [body]):
            c = re.sub(r"\w+_X\[(\d+)\]", r"X_\1", c)
            c = re.sub(r"\w+_Y\[(\d+)\]", r"Y_\1", c)
            m = re.fullmatch(r"\((<=?|>=?) ([\w.+-]+) ([\w.+-]+)\)", c)
            if not m:
                raise ValueError(f"unsupported VNN-LIB assertion: {c}")
            op, a, b = m.group(1).rstrip("=") + "=", m.group(2), m.group(3)
            if not re.fullmatch(r"[XY]_\d+", a):          # constant first: swap the sides
                op, a, b = {"<=": ">=", ">=": "<="}[op], b, a
            if not re.fullmatch(r"[XY]_\d+", a) or re.fullmatch(r"[XY]_\d+", b):
                raise ValueError(f"unsupported VNN-LIB assertion: {c}")
            lines.append(f"(assert ({op} {a} {b}))")
    return "\n".join(lines) + "\n"


# ---- running it ------------------------------------------------------------------------

def _command(workdir, extra):
    cfg = Path(workdir) / "abcrown.yaml"
    if not cfg.exists():
        cfg.write_text(CONFIG.format(device=device()))
    return [str(PYTHON), "abcrown.py", "--config", str(cfg)] + extra


def _run(cmd, timeout):
    with _GPU:
        try:
            p = subprocess.run(cmd, cwd=ABCROWN_DIR / "complete_verifier", capture_output=True, text=True,
                               timeout=timeout, env=_env())
            return p.stdout + p.stderr
        except subprocess.TimeoutExpired:
            return "BACKSTOP TIMEOUT"


def run_query(onnx_path, vnnlib_text, workdir, timeout=TIMEOUT):
    """One query. Returns (verdict, counterexample input or None, seconds), where verdict is
    "proved" (no counterexample exists), "counterexample", "timeout" or "error"."""
    workdir = Path(workdir)
    q = Path(tempfile.mkstemp(suffix=".vnnlib", dir=workdir)[1])
    q.write_text(vnnlib_text)
    cex = q.with_suffix(".cex")
    t0 = time.time()
    log = _run(_command(workdir, ["--onnx_path", str(onnx_path), "--vnnlib_path", str(q), "--timeout", str(timeout),
                                  "--save_adv_example", "--cex_path", str(cex),
                                  "--results_file", str(q.with_suffix(".pkl"))]), timeout + 300)
    q.with_suffix(".log").write_text(log)
    m = re.search(r"^Result: (\w+)", log, re.M)        # sat / unsat / unknown / timeout
    verdict = "error" if not m else {"unsat": "proved", "sat": "counterexample"}.get(m.group(1), "timeout")
    x = None
    if verdict == "counterexample" and cex.exists():
        vals = dict(re.findall(r"\(X_(\d+)\s+([-+0-9.eE]+)\)", cex.read_text()))
        if len(vals) >= 6:
            x = np.array([float(vals[str(i)]) for i in range(6)])
    return verdict, x, time.time() - t0


def run_batch(onnx_path, vnnlib_texts, workdir, timeout=TIMEOUT):
    """Many queries on one network in a single alpha-beta-CROWN process (its CSV mode), which
    saves starting it for each one. Returns a verdict per query (no counterexample inputs)."""
    workdir = Path(tempfile.mkdtemp(dir=workdir))
    rows = []
    for i, text in enumerate(vnnlib_texts):
        (workdir / f"q{i}.vnnlib").write_text(text)
        rows.append(f"{Path(onnx_path).resolve()},q{i}.vnnlib,{timeout}")
    (workdir / "instances.csv").write_text("\n".join(rows) + "\n")
    log = _run(_command(workdir.parent, ["--root_path", str(workdir), "--csv_name", "instances.csv",
                                         "--results_file", str(workdir / "results.pkl")]),
               timeout * len(rows) + 300)
    (workdir / "run.log").write_text(log)
    verdicts = ["error"] * len(rows)
    for status, idx in re.findall(r"^(\S+) \(total \d+\), index: \[([\d, ]*)\]", log, re.M):
        v = "proved" if status.startswith("safe") else "counterexample" if status.startswith("unsafe") else "timeout"
        for i in map(int, filter(None, idx.replace(" ", "").split(","))):
            verdicts[i] = v
    return verdicts


# ---- Colin's properties ----------------------------------------------------------------

def _check(onnx_path, text, breaks, workdir, timeout):
    """Run a counterexample query on the augmented network; breaks(net, x) -> (real, e_x)
    checks a counterexample on the original network. Returns a dict: verdict ("proved",
    "counterexample", "false counterexample", "timeout" or "error"), seconds, and x / e_x
    for counterexamples."""
    workdir = Path(workdir)
    aug = workdir / (Path(onnx_path).stem + "_with_xy.onnx")
    if not aug.exists():
        augment(onnx_path, aug)
    verdict, x, secs = run_query(aug, text, workdir, timeout)
    out = {"verdict": verdict, "seconds": round(secs, 1)}
    if verdict == "counterexample":
        if x is None:
            out["verdict"] = "error"           # it said sat but gave no input to check
        else:
            real, e_x = breaks(exact_bounds.ReluNet.from_onnx(onnx_path), x)
            out.update(x=x.tolist(), e_x=e_x, verdict="counterexample" if real else "false counterexample")
    return out


def check_property(onnx_path, prop, ystar, workdir, timeout=TIMEOUT):
    """alpha-beta-CROWN's answer for one of Colin's properties at one ystar (see _check)."""
    return _check(onnx_path, property_query(prop, ystar),
                  lambda net, x: exact_bounds.breaks_property(net, prop, ystar, x), workdir, timeout)


def check_limit(onnx_path, side, t, limit, workdir, timeout=TIMEOUT):
    """Step 10's guarantees: e_x >= limit wherever x + y >= t (side "aboveLine"), or
    e_x <= limit wherever x + y <= t ("belowLine"). See _check for the result."""
    above = side == "aboveLine"
    tol, slack = exact_bounds.TOL, exact_bounds.COUNTEREXAMPLE_SLACK

    def breaks(net, x):   # with slack for counterexamples on the limit, as breaks_property
        e, s = float(net(x)[0]), x[4] + x[5]
        in_region = (x >= -tol).all() and (x <= 1 + tol).all() and (s >= t - tol if above else s <= t + tol)
        return bool(in_region and (e <= limit + slack if above else e >= limit - slack)), e

    text = query(np.zeros(6), np.ones(6), [(">=" if above else "<=", t)], [("<" if above else ">", limit)])
    return _check(onnx_path, text, breaks, workdir, timeout)


def critical_ystar(onnx_path, prop, grid, workdir, timeout=TIMEOUT):
    """Critical ystar of one property on the grid by bisection, as exact_bounds does it:
    smallest ystar proved for properties 1-2, largest for property 3 (a proof at one ystar
    holds at every larger one for 1-2, every smaller one for 3). Anything but "proved" counts
    as not proved. Returns (critical or "failed", {ystar: check_property result})."""
    grid = sorted(grid)
    solved = {}

    def ok(i):
        if grid[i] not in solved:
            solved[grid[i]] = check_property(onnx_path, prop, grid[i], workdir, timeout)
        return solved[grid[i]]["verdict"] == "proved"

    lo, hi = -1, len(grid)
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if prop in ("property1", "property2"):      # first proved index
            lo, hi = (lo, mid) if ok(mid) else (mid, hi)
        else:                                        # property 3: last proved index
            lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    if prop in ("property1", "property2"):
        return (grid[hi] if hi < len(grid) else "failed"), solved
    return (grid[lo] if lo >= 0 else "failed"), solved


def main():
    grid = [round(0.05 * i, 2) for i in range(1, 21)]
    for path in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as d:
            for prop in ("property1", "property2", "property3"):
                crit, solved = critical_ystar(path, prop, grid, d)
                detail = ", ".join(f"{y}: {r['verdict']}" + (f" (e_x {r['e_x']:.3f})" if "e_x" in r else "")
                                   for y, r in sorted(solved.items()))
                print(f"{path} {prop}: {crit}   ({detail})", flush=True)


if __name__ == "__main__":
    main()
