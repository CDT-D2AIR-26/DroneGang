import numpy as np
import tensorflow as tf
import tf2onnx

from drone_data import load_splits

# Same seed, split and training settings as the notebooks, so this script
# produces the same base model.
tf.keras.utils.set_random_seed(42)

# Load data (grouped split; see drone_data.py)
X_train, y_train, X_val, y_val, X_test, y_test = load_splits()

input_size = X_train.shape[1]
batch_size = 256
epochs = 300

train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(buffer_size=1024).batch(batch_size).prefetch(tf.data.AUTOTUNE)
validation_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_size)

initializer = tf.keras.initializers.GlorotUniform(seed=42)
model_base = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(input_size,), name='input_features'),
    tf.keras.layers.Dense(128, activation='relu', kernel_initializer=initializer, name='dense_1'),
    tf.keras.layers.Dense(1, activation='linear', kernel_initializer=initializer, name='output_layer')
])

optimizer = tf.keras.optimizers.Adam()
loss_fn = tf.keras.losses.MeanSquaredError()
metric_fn = tf.keras.metrics.MeanAbsoluteError()

# Train all epochs and keep the weights from the final epoch, as the notebooks do.
model_base.compile(optimizer=optimizer, loss=loss_fn, metrics=[metric_fn])
model_base.fit(train_dataset, epochs=epochs, validation_data=validation_dataset, verbose=0)

# Clip to the actuator limits [0, 1] before scoring, as the notebooks do.
test_pred = np.clip(model_base.predict(X_test, verbose=0).flatten(), 0.0, 1.0)
print(f"Test MAE: {np.abs(test_pred - y_test).mean():.4f}")

# Save to ONNX. tf2onnx.convert.from_keras does not support Keras 3, so trace
# the model through a tf.function with a fixed input signature instead.
onnx_spec = (tf.TensorSpec((None, input_size), tf.float32, name="input"),)

@tf.function(input_signature=onnx_spec)
def base_forward(x):
    return model_base(x)

model_proto, _ = tf2onnx.convert.from_function(base_forward, input_signature=onnx_spec, opset=13, output_path="drone_model.onnx")
print("Saved drone_model.onnx")

print("First test example features:", X_test[0].tolist())
print("First test example label:", y_test[0])
