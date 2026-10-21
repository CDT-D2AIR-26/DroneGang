"""Shared data loading for the Lab 3 scripts.

Loads Training_Data_Normalised.csv and splits it exactly as the Lab 2 and
Lab 3 notebooks do, so the scripts and notebooks train and test on the same
rows.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

# Resolved from this file's location, so the scripts work from any directory.
CSV_PATH = Path(__file__).resolve().parent.parent / "python_training" / "data" / "Training_Data_Normalised.csv"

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


def load_splits(test_size=0.2, val_size=0.2, random_state=42):
    """Return float32 (X_train, y_train, X_val, y_val, X_test, y_test).

    The split is grouped by flight state (vx, vy, omega, theta): the same state
    appears in several flights launched from different starting positions, so
    a random row split leaks test states into training. Grouping keeps every
    copy of a state on one side of the split (see state_groups).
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
    return X[train_idx], y[train_idx], X[val_idx], y[val_idx], X[test_idx], y[test_idx]
