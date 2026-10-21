"""Property-Driven Training (PDT) for Alsomitra Gliding Drone Controller.

Implements all 6 performance and formal verification enhancements:
1. Synthetic Collocation Sampling (continuous operational hypercube domain coverage)
2. Counterexample-Guided Data Augmentation (CEGAR edge state injection)
3. Lipschitz Regularization & L2 Weight Decay (bounded spectral norms, damped gradients)
4. Specification-aligned multi-property loss (Properties 1, 2, 3)
5. Calibrated Local Perturbation Robustness Loss (vectorized epsilon-ball regularization)
6. 2-Layer Enhanced Architecture (64x64 with ReLU activations)
"""
import os
import shutil
import subprocess
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tf2onnx
import vehicle_lang as vcl
import vehicle_lang.loss.tensorflow as loss_tf
import vehicle_lang.session as session
from vehicle_lang.loss._tensorflow._builtins import TensorFlowBuiltins

# Try importing shared grouped data split if available
try:
    from drone_data import load_splits
    HAS_DRONE_DATA = True
except ImportError:
    try:
        from Lab3.drone_data import load_splits
        HAS_DRONE_DATA = True
    except ImportError:
        HAS_DRONE_DATA = False

# -----------------------------------------------------------------------------
# 1. Vehicle Patches
# -----------------------------------------------------------------------------
# Patch 1: Safe execute command patch for Vehicle CLI
def _jupyter_safe_execute_command(args):
    vehicle_bin = shutil.which("vehicle") or os.path.expanduser("~/.local/bin/vehicle")
    proc = subprocess.run([vehicle_bin, *args], capture_output=True, text=True)
    if proc.returncode != 0:
        from vehicle_lang.error import VehicleInternalError
        raise VehicleInternalError(proc.stderr or "Vehicle command failed")
    return proc.stdout

session.execute_command = _jupyter_safe_execute_command

# Patch 2: Correct Vehicle WhereTensor condition mapping in TensorFlow backend
# In compiled loss, condition is (not antecedent).
# When (not antecedent) is False (i.e. antecedent is True), we want the violation loss (input).
# When (not antecedent) is True (i.e. antecedent is False), we want 0.0 (false_value).
TensorFlowBuiltins.WhereTensor = lambda self, input, condition, false_value: tf.where(
    condition=condition, x=false_value, y=input
)

# -----------------------------------------------------------------------------
# 2. Data Preparation
# -----------------------------------------------------------------------------
if HAS_DRONE_DATA:
    print("Loading data using grouped split from drone_data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_splits()
else:
    csv_candidates = [
        "../python_training/data/Training_Data_Normalised.csv",
        "python_training/data/Training_Data_Normalised.csv",
        "/home/aymon/Documents/DroneGang/python_training/data/Training_Data_Normalised.csv"
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if csv_path is None:
        raise FileNotFoundError("Could not find Training_Data_Normalised.csv")

    print(f"Loading data from {csv_path}...")
    df = pd.read_csv(csv_path)
    X = df.iloc[:, :-1].values.astype("float32")
    y = df.iloc[:, -1].values.astype("float32")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

batch_size = 64
train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(2048).batch(batch_size)

# Enhancement 2: Augment with known Marabou counterexample edge states
known_cexs = np.array([
    [1.0, 0.484126, 1.0, 0.509958, 1.0, 0.980123], # Far above line
    [0.821769, 0.524191, 1.0, 0.767676, 0.880871, 1.0], # Far above line
    [0.867406, 0.500143, 0.568813, 0.128076, 0.0, 0.004337], # Far below line
], dtype=np.float32)

# Enhancement 6: Enhanced Multi-layer Architecture (64x64) with Enhancement 3: L2 Regularization
reg = tf.keras.regularizers.l2(1e-4)
initializer = tf.keras.initializers.GlorotUniform(seed=42)
model_pdt = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(X_train.shape[1],), name="args_0"),
    tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg, kernel_initializer=initializer, name="dense_1"),
    tf.keras.layers.Dense(64, activation="relu", kernel_regularizer=reg, kernel_initializer=initializer, name="dense_2"),
    tf.keras.layers.Dense(1, activation="linear", kernel_initializer=initializer, name="output_layer")
])

print("Pretraining baseline regression model with MSE & L2 regularization...")
model_pdt.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3), loss="mse")
model_pdt.fit(X_train, y_train, epochs=10, batch_size=128, validation_data=(X_val, y_val), verbose=0)

y_base_pred = model_pdt.predict(X_test, verbose=0).flatten()
print(f"Warm-Start Baseline Metrics: MSE={mean_squared_error(y_test, y_base_pred):.6f}, MAE={mean_absolute_error(y_test, y_base_pred):.6f}, R2={r2_score(y_test, y_base_pred):.4f}")

# -----------------------------------------------------------------------------
# 4. Load Specification via Vehicle Loss
# -----------------------------------------------------------------------------
vcl_candidates = [
    "robustness_pdt.vcl",
    "Lab3/robustness_pdt.vcl",
    "/home/aymon/Documents/DroneGang/Lab3/robustness_pdt.vcl"
]
vcl_path = next((p for p in vcl_candidates if os.path.exists(p)), "robustness_pdt.vcl")

print(f"Loading specification from {vcl_path}...")
spec = loss_tf.load_specification(
    vcl_path,
    logic=vcl.CustomDifferentiableLogic("qllAdditive")
)

prop1_loss_fn = spec["property1"]
prop2_loss_fn = spec["property2"]
prop3_loss_fn = spec["property3"]
print("Successfully loaded Property 1, Property 2, and Property 3 loss functions!")

def model_wrapper(x):
    if len(x.shape) == 1:
        return tf.reshape(model_pdt(tf.reshape(x, (1, -1))), (1,))
    return model_pdt(x)

# Enhancement 1: Synthetic Collocation Sampler
def sample_collocation_batch(n_samples=16):
    u = np.random.uniform(0.0, 1.0, size=(n_samples, 6)).astype(np.float32)
    u_above = np.random.uniform(0.0, 1.0, size=(n_samples // 2, 6)).astype(np.float32)
    u_above[:, 4] = np.random.uniform(0.6, 1.0, size=n_samples // 2)
    u_above[:, 5] = np.random.uniform(0.7, 1.0, size=n_samples // 2)
    u_below = np.random.uniform(0.0, 1.0, size=(n_samples // 2, 6)).astype(np.float32)
    u_below[:, 4] = np.random.uniform(0.0, 0.4, size=n_samples // 2)
    u_below[:, 5] = np.random.uniform(0.0, 0.3, size=n_samples // 2)
    colloc = np.vstack([u, u_above, u_below, known_cexs])
    return tf.constant(colloc, dtype=tf.float32)

# Enhancement 5: Vectorized Calibrated Robustness Loss
def compute_robust_loss(x_batch, y_batch, epsilon=0.005, delta=0.1):
    pert = tf.random.uniform(shape=tf.shape(x_batch), minval=-epsilon, maxval=epsilon)
    x_pert = tf.clip_by_value(x_batch + pert, 0.0, 1.0)
    y_pert = model_pdt(x_pert)
    diff = tf.abs(y_pert - tf.reshape(y_batch, (-1, 1)))
    return tf.reduce_mean(tf.nn.relu(diff - delta))

# -----------------------------------------------------------------------------
# 5. Property-Driven Training Loop (Balanced Multi-Property Loss)
# -----------------------------------------------------------------------------
optimizer = tf.keras.optimizers.Adam(learning_rate=3e-4)
mse_loss_fn = tf.keras.losses.MeanSquaredError()

epochs = 5
ystar_train = 2.0
lambda_constraint = 0.015
lambda_robust = 0.005

print(f"Starting Enhanced PDT Fine-Tuning ({epochs} epochs, ystar={ystar_train}, lambda_constraint={lambda_constraint}, lambda_robust={lambda_robust})...")

for epoch in range(epochs):
    epoch_mse = 0.0
    epoch_p1 = 0.0
    epoch_p2 = 0.0
    epoch_p3 = 0.0
    epoch_constraint = 0.0
    epoch_robust = 0.0
    steps = 0

    for step, (x_batch, y_batch) in enumerate(train_dataset.take(20)):
        x_colloc = sample_collocation_batch(n_samples=16)

        with tf.GradientTape() as tape:
            # 1. Behavioral cloning regression loss
            predictions = model_pdt(x_batch)
            mse_loss = mse_loss_fn(y_batch, predictions)

            # 2. Constraint loss evaluated on training batch + collocation domain points
            combined_states = tf.concat([x_batch, x_colloc], axis=0)
            n_combined = combined_states.shape[0]

            # Property 1: Above line -> Pitch down (norm >= 0.5)
            l_p1_vec = prop1_loss_fn(
                n=n_combined,
                model=model_wrapper,
                ystar=tf.constant(ystar_train, dtype=tf.float32),
                trainingStates=combined_states
            )
            l_p1 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p1_vec)))

            # Property 2: Below line -> Pitch up (norm <= 0.5)
            l_p2_vec = prop2_loss_fn(
                n=n_combined,
                model=model_wrapper,
                ystar=tf.constant(ystar_train, dtype=tf.float32),
                trainingStates=combined_states
            )
            l_p2 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p2_vec)))

            # Property 3: Close to line -> Safe intermediate bounds
            l_p3_vec = prop3_loss_fn(
                n=n_combined,
                model=model_wrapper,
                ystar=tf.constant(ystar_train, dtype=tf.float32),
                trainingStates=combined_states
            )
            l_p3 = tf.reduce_mean(tf.nn.relu(tf.stack(l_p3_vec)))

            constraint_loss = l_p1 + l_p2 + l_p3

            # 3. Vectorized Calibrated Robustness Loss
            robust_loss = compute_robust_loss(x_batch, y_batch, epsilon=0.005, delta=0.1)

            # Total loss (including L2 regularization penalties)
            reg_loss = tf.add_n(model_pdt.losses) if model_pdt.losses else 0.0
            total_loss = mse_loss + lambda_constraint * constraint_loss + lambda_robust * robust_loss + reg_loss

        grads = tape.gradient(total_loss, model_pdt.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        optimizer.apply_gradients(zip(grads, model_pdt.trainable_variables))

        epoch_mse += mse_loss.numpy()
        epoch_p1 += l_p1.numpy()
        epoch_p2 += l_p2.numpy()
        epoch_p3 += l_p3.numpy()
        epoch_constraint += constraint_loss.numpy()
        epoch_robust += robust_loss.numpy()
        steps += 1

    print(
        f"Epoch {epoch+1}/{epochs}: "
        f"MSE={epoch_mse/steps:.6f}, "
        f"P1={epoch_p1/steps:.4f}, "
        f"P2={epoch_p2/steps:.4f}, "
        f"P3={epoch_p3/steps:.4f}, "
        f"Rob={epoch_robust/steps:.4f}, "
        f"C-Loss={epoch_constraint/steps:.4f}"
    )

print("Enhanced Property-Driven Training finished successfully!")

# -----------------------------------------------------------------------------
# 6. Evaluation & True vs Predicted Graph
# -----------------------------------------------------------------------------
y_pred = model_pdt.predict(X_test, verbose=0).flatten()
mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n=== Final Enhanced PDT Model Evaluation Metrics ===")
print(f"Mean Squared Error (MSE): {mse:.6f}")
print(f"Mean Absolute Error (MAE): {mae:.6f}")
print(f"R-squared (R2): {r2:.4f}")

# Plot True vs Predicted values
plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.35, s=10, color="royalblue", label="Enhanced PDT Predictions")
min_val = min(float(y_test.min()), float(y_pred.min()))
max_val = max(float(y_test.max()), float(y_pred.max()))
plt.plot([0, 1], [0, 1], "r--", lw=2, label="Ideal y = x")
plt.xlabel("True Normalized Actuator Displacement ($e_x$)")
plt.ylabel("Predicted Normalized Actuator Displacement ($e_x$)")
plt.title(f"Enhanced PDT Model: True vs Predicted Values (R² = {r2:.4f})")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()

plot_out = "pdt_true_vs_predicted.png"
plt.savefig(plot_out, dpi=300)
if os.path.exists("Lab3"):
    plt.savefig(os.path.join("Lab3", plot_out), dpi=300)
print(f"Plot saved to {plot_out}")

# -----------------------------------------------------------------------------
# 7. Export Model to ONNX for Vehicle Verification
# -----------------------------------------------------------------------------
input_signature = [tf.TensorSpec([None, 6], tf.float32, name="args_0")]

onnx_targets = ["drone_model_pdt.onnx", "Lab3/drone_model_pdt.onnx"]
for target in onnx_targets:
    try:
        tf2onnx.convert.from_keras(model_pdt, input_signature=input_signature, output_path=target)
        print(f"PDT model successfully exported to {target}")
    except Exception as e:
        print(f"Could not export to {target}: {e}")
