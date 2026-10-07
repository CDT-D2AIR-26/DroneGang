import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import idx2numpy

# Load data
df = pd.read_csv('../python_training/data/Training_Data_Normalised.csv', header=None)
X = df.iloc[:, :-1].values.astype('float64')
y = df.iloc[:, -1].values.astype('float64')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Write test set examples (say, 10 examples)
n = 10
images = X_test[:n]
labels = y_test[:n].reshape(-1, 1)

idx2numpy.convert_to_file("test-features.idx", images)
idx2numpy.convert_to_file("test-labels.idx", labels)
print(f"Created IDX files with {n} examples.")
