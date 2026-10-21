import idx2numpy

from drone_data import load_splits, verification_points

# Load data with the same grouped split as the notebooks, so the exported
# points are flight states the models never saw in training.
_, _, _, _, X_test, y_test = load_splits()

# Write 10 test examples, each from a different flight state (same choice as
# the notebook, see verification_points).
n = 10
features, labels = verification_points(X_test, y_test, n)
features = features.astype('float64')
labels = labels.astype('float64').reshape(-1, 1)

idx2numpy.convert_to_file("test-features.idx", features)
idx2numpy.convert_to_file("test-labels.idx", labels)
print(f"Created IDX files with {n} examples.")
