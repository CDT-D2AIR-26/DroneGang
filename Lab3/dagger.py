"""DAgger for the Lab 3 controller: teach the network the states it actually flies through.

A network trained only on the expert's flights drifts in closed loop: a small error takes
it to states the expert never visited, where it has no data, and errors grow. DAgger
(Ross et al., 2011) fixes this by flying the network, labelling every state it visits
with the command Colin's PID would give there (alsomitra_sim.py), adding those rows to
the training data, retraining, and repeating.

Usage (from Lab3/):
    python dagger.py --iterations 3 --out ../python_training/data/DAgger_Rows.csv
The output has the same 8 columns as Training_Data_680.csv (state, error, e_x) in physical
units, and drone_data.load_splits(dagger=True) adds it to the training set.
"""
import argparse
import multiprocessing as mp
import time

import numpy as np

import alsomitra_sim as sim
from drone_data import PID_TEST_FLIGHTS, PID_VAL_FLIGHTS, PID_FLIGHTS, load_splits

# Release heights: the training PID flights' heights only, so the 4 test and 2 validation
# heights stay unseen. Start pitches: Colin's (0) and Lab 5's (-0.45 rad). Flights from
# -0.15 and -0.3 rad were tried too: Colin's PID itself dives from there (it ends ~0.45 m
# below the line from -0.2 rad), and learning that behaviour broke property 2 (pitch up
# far below the line) for every ystar, even over realistic states only.
TRAIN_HEIGHTS = [0.10 + 0.0125 * k for k in range(PID_FLIGHTS) if k not in PID_TEST_FLIGHTS + PID_VAL_FLIGHTS]
TRAIN_PITCHES = [0.0, -0.45]
TEST_HEIGHTS = [0.10 + 0.0125 * k for k in PID_TEST_FLIGHTS]
TEST_PITCHES = [0.0, -0.2, -0.45]


class NumpyNet:
    """Forward pass of a Keras Dense-ReLU-Dense model, picklable for worker processes."""

    def __init__(self, weights):
        self.w = weights

    def __call__(self, x):
        h = np.maximum(x @ self.w[0] + self.w[1], 0)
        return (h @ self.w[2] + self.w[3]).ravel()


def _fly(args):
    weights, h0, theta0 = args
    controller = "pid" if weights is None else NumpyNet(weights)
    states, applied, pid_cmd, last = sim.fly(controller, h0, theta0)
    return h0, theta0, states, pid_cmd, sim.line_distance(states[20]), sim.line_distance(last)


def fly_all(weights, starts, pool):
    return pool.map(_fly, [(weights, h, th) for h, th in starts])


def rows_from(flights):
    """8-column rows (state, error, PID command) in physical units, like Training_Data_680.csv."""
    return np.vstack([np.column_stack([states[:, :7], pid_cmd]) for _, _, states, pid_cmd, _, _ in flights])


def report(name, flights):
    d10 = np.array([f[4] for f in flights]); d20 = np.array([f[5] for f in flights])
    by_pitch = {}
    for (h, th, *_), a, b in zip(flights, d10, d20):
        by_pitch.setdefault(th, []).append(b)
    print(f"{name:28s} |x+y| at 10 s: mean {np.abs(d10).mean():.3f} m, max {np.abs(d10).max():.3f};  "
          f"at 20 s: mean {np.abs(d20).mean():.3f} m, max {np.abs(d20).max():.3f}  "
          + "  ".join(f"[pitch {th}: " + " ".join(f"{v:+.2f}" for v in vs) + "]" for th, vs in by_pitch.items()), flush=True)
    return np.abs(d20).mean()


def train(X, y, epochs=300, seed=42):
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.keras.utils.set_random_seed(seed)
    init = tf.keras.initializers.GlorotUniform(seed=seed)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(6,)),
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer=init),
        tf.keras.layers.Dense(1, activation="linear", kernel_initializer=init)])
    model.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    ds = tf.data.Dataset.from_tensor_slices((X, y)).shuffle(8192, seed=seed).batch(256).prefetch(tf.data.AUTOTUNE)
    model.fit(ds, epochs=epochs, verbose=0)
    return model


def to_xy(rows):
    return sim.normalise_inputs(rows[:, :6]), sim.normalise_ex(rows[:, 7]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iterations", type=int, default=3)
    ap.add_argument("--repeats", type=int, default=3, help="copies of each DAgger row in the training set")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--pid-labels", choices=["as-recorded", "decision"], default="decision",
                    help="labels of Colin's PID flights: as recorded (each lags its state by one 0.5 s step) "
                         "or the PID's command at the row's own state")
    ap.add_argument("--pitches", type=float, nargs="+", default=TRAIN_PITCHES, help="start pitches of the DAgger flights (rad)")
    ap.add_argument("--out", default=None, help="save the DAgger rows (CSV, 8 columns) here")
    args = ap.parse_args()

    X_train, y_train, *_ = load_splits(pid_labels=args.pid_labels, dagger=False)
    train_starts = [(h, th) for h in TRAIN_HEIGHTS for th in args.pitches]
    test_starts = [(h, th) for h in TEST_HEIGHTS for th in TEST_PITCHES]
    with mp.get_context("spawn").Pool(max(1, mp.cpu_count() - 2)) as pool:
        report("Colin's PID (test starts)", fly_all(None, test_starts, pool))
        t = time.time()
        model = train(X_train, y_train, args.epochs)
        print(f"trained in {time.time() - t:.0f}s")
        weights = [w.astype(np.float64) for w in model.get_weights()]
        report("iteration 0 (no DAgger)", fly_all(weights, test_starts, pool))
        dagger_rows = np.empty((0, 8))
        for it in range(1, args.iterations + 1):
            dagger_rows = np.vstack([dagger_rows, rows_from(fly_all(weights, train_starts, pool))])
            Xd, yd = to_xy(dagger_rows)
            X = np.concatenate([X_train] + [Xd] * args.repeats); y = np.concatenate([y_train] + [yd] * args.repeats)
            order = np.random.default_rng(it).permutation(len(X))
            model = train(X[order], y[order], args.epochs)
            weights = [w.astype(np.float64) for w in model.get_weights()]
            report(f"iteration {it} ({len(dagger_rows)} rows)", fly_all(weights, test_starts, pool))
    if args.out:
        np.savetxt(args.out, dagger_rows, delimiter=",")
        print(f"saved {len(dagger_rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
