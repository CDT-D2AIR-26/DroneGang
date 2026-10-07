import pandas as pd
from sklearn.model_selection import train_test_split
import numpy as np
import tensorflow as tf
import tf2onnx
import os

# Load data
df = pd.read_csv('../python_training/data/Training_Data_Normalised.csv', header=None)
X = df.iloc[:, :-1].values.astype('float32')
y = df.iloc[:, -1].values.astype('float32')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

input_size = X.shape[1]
batch_size = 32
epochs = 100

train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=1024).batch(batch_size)
test_dataset = tf.data.Dataset.from_tensor_slices((X_test, y_test)).batch(batch_size)

initializer = tf.keras.initializers.GlorotUniform(seed=42)
model_base = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_size,), name='input_features'),
    tf.keras.layers.Dense(128, activation='relu', kernel_initializer=initializer, name='dense_1'),
    tf.keras.layers.Dense(1, activation='linear', kernel_initializer=initializer, name='output_layer')
])

optimizer = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.MeanSquaredError()
metric_fn = tf.keras.metrics.MeanAbsoluteError()

model_base.compile(optimizer=optimizer, loss=loss_fn, metrics=[metric_fn])
model_base.fit(train_dataset, epochs=epochs, validation_data=test_dataset, verbose=0)

# Save to ONNX
model_proto, _ = tf2onnx.convert.from_keras(model_base, output_path="drone_model.onnx")
print("Saved drone_model.onnx")

print("First example features:", X[0].tolist())
print("First example label:", y[0])
