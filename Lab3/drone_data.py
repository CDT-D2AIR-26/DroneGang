"""Shared data loading for the Lab 3 scripts and notebook.

Loads Colin's 60k dataset (Training_Data_Normalised.csv) and his 17 PID
flights (Training_Data_680.csv), and splits them the same way everywhere, so
the scripts and the notebook train and test on the same rows.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Resolved from this file's location, so the scripts work from any directory.
REPO = Path(__file__).resolve().parent.parent
CSV_PATH = REPO / "python_training" / "data" / "Training_Data_Normalised.csv"
PID_CSV_PATH = REPO / "python_training" / "data" / "Training_Data_680.csv"
NORMALISATION_CSV = REPO / "matlab_simulation" / "data" / "Normalisation_Constants.csv"
# States the network itself flew through, labelled with Colin's PID (Lab3/dagger.py).
DAGGER_CSV_PATH = REPO / "python_training" / "data" / "DAgger_Rows.csv"
DAGGER_REPEATS = 3

# Colin's PID flights (see python_training/data/README_Training_Data_680.md):
# 17 flights x 40 control steps, released at 0.10-0.30 m in 12.5 mm steps.
# They are split by whole flight, so test flights are never seen in training.
# The 60k dataset has almost no steady glide on the target line, which is
# where a real flight spends most of its time; without these flights the
# networks score R2 below 0 on them and fly ~1 m above the line in closed loop.
PID_FLIGHTS, PID_STEPS = 17, 40
PID_TEST_FLIGHTS = (2, 6, 10, 14)      # release heights 0.125, 0.175, 0.225, 0.275 m
PID_VAL_FLIGHTS = (4, 12)              # release heights 0.15, 0.25 m
# 11 training flights are only 440 rows next to ~38k from the 60k dataset, so
# each is repeated to give the steady glide enough weight in the loss.
PID_TRAIN_REPEATS = 10

FEATURE_NAMES = ["vx", "vy", "omega", "theta", "x", "y"]
TARGET_NAME = "e_x"
STATE_COLS = ["vx", "vy", "omega", "theta"]


def state_groups(df, tol=1e-6):
    """One group id per flight state (vx, vy, omega, theta).

    Copies of the same state differ by floating-point noise (up to ~1e-9), so
    exact matching found 39,888 "states" where there are ~3,400, and put copies
    of one state in both train and test. Rounding has the same problem at the
    rounding boundaries, so each column is clustered instead: sorted values
    closer than tol count as equal (merging two real states that close only
    makes the split stricter).
    """
    ids = {}
    for col in STATE_COLS:
        values = df[col].values
        order = np.argsort(values, kind="stable")
        cluster = np.concatenate([[0], np.cumsum(np.diff(values[order]) > tol)])
        ids[col] = np.empty(len(values), dtype=np.int64)
        ids[col][order] = cluster
    return pd.DataFrame(ids).groupby(STATE_COLS, sort=False).ngroup().values


def verification_points(X, y, n=10, seed=42):
    """Pick n rows of (X, y) from n different flight states, for the IDX files.

    The split keeps all copies of a state together, so the first n test rows
    are mostly one state at different positions (7 of the first 10 were), and
    the robustness count measured that one state several times over.
    """
    groups = state_groups(pd.DataFrame(np.asarray(X, dtype="float64")[:, :4], columns=STATE_COLS))
    _, first_rows = np.unique(groups, return_index=True)
    rows = np.sort(np.random.default_rng(seed).choice(first_rows, n, replace=False))
    return X[rows], y[rows]


def load_dataframe():
    """Load the CSV. The file has a header row (vx, vy, omega, theta, x, y, e_x)."""
    return pd.read_csv(CSV_PATH)


def pid_decision_labels(raw):
    """The command Colin's PID gives at each row's own state, from the error column.

    His simulation (Alsomitra_Control_Simulation.m) stores the state AFTER each 0.5 s step
    with the command used DURING it, which the PID computed from the state before: each
    recorded label lags its state by one step (alsomitra_sim.py reproduces his rows this
    way). The PID is e_x = 0.19 + 0.05 e - 0.5 (e_previous - e), clipped to [0.181, 0.193],
    so its command at a row's own state follows from that row's error e and the one before.
    raw: (flights, steps, 8) in physical units; returns (flights, steps) labels.
    """
    err = raw[:, :, 6]
    previous = np.concatenate([np.zeros((len(raw), 1)), err[:, :-1]], axis=1)   # error 0 at release
    return np.clip(0.19 + 0.05 * err - 0.5 * (previous - err), 0.181, 0.193)


def load_pid_flights(labels="as-recorded"):
    """Colin's PID flights, normalised: float32 array of shape (17, 40, 7)
    with the 6 inputs and e_x (his error column is dropped).
    labels: "as-recorded" (each lags its state by one step, see pid_decision_labels)
    or "decision" (the PID's command at the row's own state)."""
    raw = np.loadtxt(PID_CSV_PATH, delimiter=",").reshape(PID_FLIGHTS, PID_STEPS, 8)
    if labels == "decision":
        raw[:, :, 7] = pid_decision_labels(raw)
    raw = raw[:, :, [0, 1, 2, 3, 4, 5, 7]]
    centre, scale = np.loadtxt(NORMALISATION_CSV, delimiter=",")
    return ((raw - centre) / scale).astype("float32")


def pid_split(name, labels="as-recorded"):
    """Normalised (X, y) of the PID flights in the 'train', 'val' or 'test' split."""
    flights = load_pid_flights(labels)
    held = set(PID_TEST_FLIGHTS) | set(PID_VAL_FLIGHTS)
    index = {"test": PID_TEST_FLIGHTS, "val": PID_VAL_FLIGHTS,
             "train": [i for i in range(PID_FLIGHTS) if i not in held]}[name]
    rows = flights[list(index)].reshape(-1, 7)
    return rows[:, :6], rows[:, 6]


def load_dagger_rows():
    """Normalised (X, y) of the DAgger rows (same 8 columns as Training_Data_680.csv)."""
    raw = np.loadtxt(DAGGER_CSV_PATH, delimiter=",")[:, [0, 1, 2, 3, 4, 5, 7]]
    centre, scale = np.loadtxt(NORMALISATION_CSV, delimiter=",")
    rows = ((raw - centre) / scale).astype("float32")
    return rows[:, :6], rows[:, 6]


def load_splits(test_size=0.2, val_size=0.2, random_state=42, pid=True, pid_labels="as-recorded", dagger=False):
    """Return float32 (X_train, y_train, X_val, y_val, X_test, y_test).

    The 60k dataset is split grouped by flight state (vx, vy, omega, theta):
    the same state appears in several flights launched from different starting
    positions, so a random row split leaks test states into training. Grouping
    keeps every copy of a state on one side of the split (see state_groups).

    With pid=True (the default), Colin's PID flights are added by whole flight:
    training flights (repeated PID_TRAIN_REPEATS times) to train, the others to
    validation and test. Use pid_split('test') to score the PID flights alone.
    pid_labels: see load_pid_flights. dagger=True also adds the DAgger rows to training
    (DAGGER_REPEATS copies); they come from flights released at the training flights' heights.
    """
    df = load_dataframe()
    X = df[FEATURE_NAMES].values.astype("float32")
    y = df[TARGET_NAME].values.astype("float32")
    groups = state_groups(df)

    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_full_idx, test_idx = next(outer.split(X, y, groups))
    inner = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(inner.split(X[train_full_idx], y[train_full_idx], groups[train_full_idx]))
    train_idx, val_idx = train_full_idx[train_idx], train_full_idx[val_idx]

    assert not np.isin(groups[test_idx], groups[train_idx]).any(), "test states leaked into training"
    splits = [X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]]
    if pid:
        Xp, yp = pid_split("train", pid_labels)
        splits[0] = np.concatenate([splits[0]] + [Xp] * PID_TRAIN_REPEATS)
        splits[1] = np.concatenate([splits[1]] + [yp] * PID_TRAIN_REPEATS)
        for i, name in ((2, "val"), (4, "test")):
            Xp, yp = pid_split(name, pid_labels)
            splits[i] = np.concatenate([splits[i], Xp])
            splits[i + 1] = np.concatenate([splits[i + 1], yp])
    if dagger:
        Xd, yd = load_dagger_rows()
        splits[0] = np.concatenate([splits[0]] + [Xd] * DAGGER_REPEATS)
        splits[1] = np.concatenate([splits[1]] + [yd] * DAGGER_REPEATS)
    if pid or dagger:
        # The extra rows were appended as one block. A small shuffle buffer (the
        # notebook uses 1024) then serves them together at the end of every epoch,
        # and the final weights over-fit them: the base model fell from R2 0.998
        # to 0.949 on the 60k test set. Shuffle the training rows once here.
        order = np.random.default_rng(random_state).permutation(len(splits[0]))
        splits[0], splits[1] = splits[0][order], splits[1][order]
    return tuple(splits)
