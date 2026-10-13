import os
import shutil
import subprocess
import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.model_selection import train_test_split
import vehicle_lang as vcl
import vehicle_lang.loss.tensorflow as loss_tf
import vehicle_lang.session as session

# Safe execute command patch for Vehicle
def _jupyter_safe_execute_command(args):
    vehicle_bin = shutil.which("vehicle") or os.path.expanduser("~/.local/bin/vehicle")
    proc = subprocess.run([vehicle_bin, *args], capture_output=True, text=True)
    if proc.returncode != 0:
        from vehicle_lang.error import VehicleInternalError
        raise VehicleInternalError(proc.stderr or "Vehicle command failed")
    return proc.stdout

session.execute_command = _jupyter_safe_execute_command

# Data prep
df = pd.read_csv('../python_training/data/Training_Data_Normalised.csv')
X = df.iloc[:, :-1].values.astype('float32')
y = df.iloc[:, -1].values.astype('float32')
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

batch_size = 32
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(1024).batch(batch_size)

# Setup model
model_pdt = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X.shape[1],), name='input_features'),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(1, activation='linear')
])

# Setup Vehicle specification
vcl_path = "robustness_pdt.vcl"
print(f"Loading specification from {vcl_path}...")
spec = loss_tf.load_specification(
    vcl_path,
    logic=vcl.CustomDifferentiableLogic("qllAdditive")
)
robust_loss_fn = spec["robust"]
prop1_loss_fn = spec["property1"]
prop2_loss_fn = spec["property2"]
prop3_loss_fn = spec["property3"]
print("Successfully loaded all 4 property loss functions!")

def model_wrapper(x):
    if len(x.shape) == 1:
        return tf.reshape(model_pdt(tf.reshape(x, (1, -1))), (1,))
    return model_pdt(x)

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
mse_loss_fn = tf.keras.losses.MeanSquaredError()

epochs = 2
alpha = 0.4  # Weight for MSE vs Constraint loss
epsilon = 0.05
delta = 0.1
ystar = 50.0

print(f"Starting training ({epochs} epochs)...")

for epoch in range(epochs):
    epoch_mse = 0.0
    epoch_robust = 0.0
    epoch_p1 = 0.0
    epoch_p2 = 0.0
    epoch_p3 = 0.0
    epoch_constraint = 0.0
    steps = 0

    for step, (x_batch, y_batch) in enumerate(train_dataset.take(5)):
        with tf.GradientTape() as tape:
            predictions = model_pdt(x_batch)
            mse_loss = mse_loss_fn(y_batch, predictions)

            y_batch_1d = tf.reshape(y_batch, (-1,))

            # Property 0: Robustness
            l_robust_vec = robust_loss_fn(
                n=x_batch.shape[0],
                model=model_wrapper,
                epsilon=tf.constant(epsilon, dtype=tf.float32),
                delta=tf.constant(delta, dtype=tf.float32),
                trainingStates=x_batch,
                trainingLabels=y_batch_1d
            )
            l_robust = tf.reduce_mean(tf.nn.relu(tf.stack(l_robust_vec)))

            # Property 1: Above line -> Pitch down
            l_p1_vec = prop1_loss_fn(
                n=x_batch.shape[0],
                model=model_wrapper,
                ystar=tf.constant(ystar, dtype=tf.float32),
                trainingStates=x_batch
            )
            l_p1 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p1_vec)))

            # Property 2: Below line -> Pitch up
            l_p2_vec = prop2_loss_fn(
                n=x_batch.shape[0],
                model=model_wrapper,
                ystar=tf.constant(ystar, dtype=tf.float32),
                trainingStates=x_batch
            )
            l_p2 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p2_vec)))

            # Property 3: Close to line -> Safe bounds
            l_p3_vec = prop3_loss_fn(
                n=x_batch.shape[0],
                model=model_wrapper,
                ystar=tf.constant(ystar, dtype=tf.float32),
                trainingStates=x_batch
            )
            l_p3 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p3_vec)))

            constraint_loss = l_robust + l_p1 + l_p2 + l_p3
            total_loss = alpha * mse_loss + (1 - alpha) * constraint_loss

        grads = tape.gradient(total_loss, model_pdt.trainable_weights)
        optimizer.apply_gradients(zip(grads, model_pdt.trainable_weights))

        epoch_mse += mse_loss.numpy()
        epoch_robust += l_robust.numpy()
        epoch_p1 += l_p1.numpy()
        epoch_p2 += l_p2.numpy()
        epoch_p3 += l_p3.numpy()
        epoch_constraint += constraint_loss.numpy()
        steps += 1

    print(f"Epoch {epoch+1}/{epochs}: MSE={epoch_mse/steps:.4f}, Robust={epoch_robust/steps:.4f}, P1={epoch_p1/steps:.4f}, P2={epoch_p2/steps:.4f}, P3={epoch_p3/steps:.4f}, Total C-Loss={epoch_constraint/steps:.4f}")

print("Training finished successfully!")
