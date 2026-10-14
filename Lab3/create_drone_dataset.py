import idx2numpy

from drone_data import load_splits

# Load data with the same grouped split as the notebooks, so the exported
# points are flight states the models never saw in training.
_, _, _, _, X_test, y_test = load_splits()

# Write test set examples (say, 10 examples)
n = 10
features = X_test[:n].astype('float64')
labels = y_test[:n].astype('float64').reshape(-1, 1)

idx2numpy.convert_to_file("test-features.idx", features)
idx2numpy.convert_to_file("test-labels.idx", labels)
print(f"Created IDX files with {n} examples.")
