"""Property-driven training (PDT) for the Lab 3 drone controller.

Script version of Step 5 in DroneLab3.ipynb: trains the base model, then
fine-tunes a copy against robustness_pdt.vcl (robustness + properties 1-2),
plots true vs predicted e_x on the test set and exports drone_model_pdt.onnx.

Run from anywhere:  python Lab3/pdt_training.py  [--epochs 10 --alpha 0.8 ...]
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
import tf2onnx
import vehicle_lang as vcl
import vehicle_lang.loss.tensorflow as loss_tf
import vehicle_lang.session as session
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from vehicle_lang.error import VehicleInternalError
from vehicle_lang.loss._tensorflow._builtins import TensorFlowBuiltins
from vehicle_lang.loss._tensorflow.samplers import TensorFlowSampler

from drone_data import load_splits

HERE = Path(__file__).resolve().parent

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--epochs", type=int, default=30, help="PDT epochs (all training data each epoch)")
parser.add_argument("--alpha", type=float, default=0.8, help="weight on MSE; (1 - alpha) on the property losses")
parser.add_argument("--lr", type=float, default=3e-4, help="PDT learning rate")
parser.add_argument("--ystar", type=float, default=0.12, help="distance from the line x + y = 1 for properties 1-3")
parser.add_argument("--limit-above", type=float, default=0.5,
                    help="property 1 in training: far above the line -> e_x >= this (Colin's property: 0.5; "
                         "his envelope: 0.95)")
parser.add_argument("--limit-below", type=float, default=0.5,
                    help="property 2 in training: far below the line -> e_x <= this (Colin's property: 0.5; "
                         "his envelope: 0.05)")
parser.add_argument("--epsilon", type=float, default=0.01, help="robustness perturbation size")
parser.add_argument("--delta", type=float, default=0.1, help="allowed output change for robustness")
parser.add_argument("--search", choices=["local", "box", "mixed"], default="box",
                    help="where to look for states breaking properties 1-2: near real flight states, "
                         "anywhere in the valid input box (what Marabou checks), or half of each")
parser.add_argument("--out", default=str(HERE / "drone_model_pdt.onnx"), help="ONNX output path")
parser.add_argument("--plot", default=str(HERE / "pdt_true_vs_predicted.png"), help="true vs predicted plot path")
args = parser.parse_args()

tf.config.set_visible_devices([], "GPU")   # tiny model: CPU is faster than Metal dispatch
tf.keras.utils.set_random_seed(42)

# -----------------------------------------------------------------------------
# Vehicle patches (same as the notebook)
# -----------------------------------------------------------------------------
# 1. Run the vehicle CLI with subprocess (its PTY output breaks under Jupyter).
def _execute_command(cmd_args):
    folder = os.path.dirname(sys.executable)
    vehicle_bin = next((os.path.join(folder, n) for n in ("vehicle", "vehicle.exe")
                        if os.path.exists(os.path.join(folder, n))), "vehicle")
    proc = subprocess.run([vehicle_bin, *cmd_args], capture_output=True, text=True)
    if proc.returncode != 0:
        raise VehicleInternalError(proc.stderr or "Vehicle command failed")
    return proc.stdout

session.execute_command = _execute_command

# 2. Vehicle 0.28 compiles "A => B" with the two branches of WhereTensor swapped:
#    the loss of B is applied where A is FALSE. Unpatched, property 1 ("far above
#    the line -> e_x >= 0.5") pushes states BELOW the line up, and property 2
#    pushes states ABOVE the line down, i.e. training fights the data. Swap them
#    back so the loss applies only where the condition holds.
TensorFlowBuiltins.WhereTensor = lambda self, input, condition, false_value: tf.where(condition, false_value, input)

# 3. ConstTensor calls float() on its value, which fails inside tf.function.
if not hasattr(TensorFlowBuiltins, "_original_const_tensor"):
    TensorFlowBuiltins._original_const_tensor = TensorFlowBuiltins.ConstTensor

def _graph_safe_const_tensor(self, value, shape):
    try:
        return TensorFlowBuiltins._original_const_tensor(self, value, shape)
    except TypeError:
        return tf.broadcast_to(tf.cast(value, self.dtype_rat), shape)

TensorFlowBuiltins.ConstTensor = _graph_safe_const_tensor


# 4. Vehicle's default sampler (10 random starts, 5 signed gradient steps), with
#    all starts evaluated together instead of one by one.
class BatchedFGSMSampler(TensorFlowSampler):
    def __init__(self, num_samples=10, num_steps=5):
        self.num_samples = num_samples
        self.num_steps = num_steps

    def get_loss(self, dims, lower_bound, upper_bound, search_lambda):
        lb = tf.cast(lower_bound, tf.float32)
        ub = tf.cast(upper_bound, tf.float32)
        step = (ub - lb) / float(self.num_steps)
        points = lb + tf.random.uniform((self.num_samples, *dims)) * (ub - lb)
        loss_at = tf.autograph.experimental.do_not_convert(lambda p: tf.reshape(search_lambda(p), ()))
        for _ in range(self.num_steps):
            with tf.GradientTape() as tape:
                tape.watch(points)
                losses = tf.vectorized_map(loss_at, points)
            grad = tape.gradient(losses, points)
            grad = tf.zeros_like(points) if grad is None else tf.where(tf.math.is_nan(grad), tf.zeros_like(grad), grad)
            points = tf.stop_gradient(tf.clip_by_value(points + step * tf.sign(grad), lb, ub))
        return tf.vectorized_map(loss_at, points)


# -----------------------------------------------------------------------------
# Data and base model (same settings as train_and_save.py and the notebook)
# -----------------------------------------------------------------------------
X_train, y_train, X_val, y_val, X_test, y_test = load_splits()


def get_model(input_size):
    initializer = tf.keras.initializers.GlorotUniform(seed=42)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_size,), name="input_features"),
        tf.keras.layers.Dense(128, activation="relu", kernel_initializer=initializer, name="dense_1"),
        tf.keras.layers.Dense(1, activation="linear", kernel_initializer=initializer, name="output_layer"),
    ])


def metrics(model, x, y):
    # Clip to the actuator limits [0, 1], as the simulator does.
    pred = np.clip(model.predict(x, verbose=0).ravel(), 0.0, 1.0)
    return pred, dict(MSE=mean_squared_error(y, pred), MAE=mean_absolute_error(y, pred), R2=r2_score(y, pred))


print("Training the base model (300 epochs)...")
start = time.time()
train_dataset = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                 .shuffle(buffer_size=1024).batch(256).prefetch(tf.data.AUTOTUNE))
model_base = get_model(X_train.shape[1])
model_base.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
model_base.fit(train_dataset, epochs=300, verbose=0)
_, base_metrics = metrics(model_base, X_test, y_test)
print(f"Base model ({time.time() - start:.0f}s): " + ", ".join(f"{k}={v:.4f}" for k, v in base_metrics.items()))

# -----------------------------------------------------------------------------
# Property-driven training
# -----------------------------------------------------------------------------
spec = loss_tf.load_specification(str(HERE / "robustness_pdt.vcl"),
                                  logic=vcl.CustomDifferentiableLogic("qllAdditive"),
                                  samplers={"perturbation": BatchedFGSMSampler()})
# AutoGraph cannot convert Vehicle's generated loss functions (it prints a
# warning per function and runs them as they are), so skip the attempt.
robust_loss_fn, prop1_loss_fn, prop2_loss_fn, prop3_loss_fn = (
    tf.autograph.experimental.do_not_convert(spec[name]) for name in ("robust", "property1", "property2", "property3"))
# Extra parameters of each property's loss.
PROP_PARAMS = {"above": dict(limitAbove=args.limit_above), "below": dict(limitBelow=args.limit_below), "near": {}}
# Property 3's pitch band in normalised units (see robustness_pdt.vcl).
P3_THETA = (0.19154150355108912, 0.2503992623516354)

# Check the implication patch: with a model that always outputs 0, property 1
# must be broken above the line and hold below it. If a Vehicle update fixes
# the bug itself, this fails instead of silently swapping the branches back.
_zero = lambda x: tf.zeros((tf.shape(x)[0], 1)) if len(x.shape) == 2 else tf.zeros((1,))
_p1 = np.ravel(prop1_loss_fn(n=2, model=_zero, ystar=0.15, limitAbove=0.5,
                             trainingStates=tf.constant([[.5] * 4 + [.9, .9], [.5] * 4 + [.1, .1]])))
assert _p1[0] > 0 >= _p1[1], f"implication patch check failed: {_p1}"

model_pdt = tf.keras.models.clone_model(model_base)
model_pdt.set_weights(model_base.get_weights())


def model_wrapper(x):
    # Vehicle's sampler calls the model on single 1D states.
    if len(x.shape) == 1:
        return tf.reshape(model_pdt(tf.reshape(x, (1, -1))), (1,))
    return model_pdt(x)


optimizer_pdt = tf.keras.optimizers.Adam(learning_rate=args.lr)
mse_loss_fn = tf.keras.losses.MeanSquaredError()
pdt_batch_size = 64
train_dataset_pdt = (tf.data.Dataset.from_tensor_slices((X_train, y_train))
                     .shuffle(1024, seed=42).batch(pdt_batch_size, drop_remainder=True)
                     .prefetch(tf.data.AUTOTUNE))

# The additive QLL "and" is a soft maximum, (1/p) log(e^(p a) + e^(p b)), which
# adds up to (1/p) log 2 to the true maximum. So the robustness loss of a perfect
# prediction is (1/p) log 2 - delta = 0.2466, not 0. Report it above that floor.
ROBUST_FLOOR = np.log(2.0) / 2.0 - args.delta


def property_loss(loss_vec):
    # One loss per state; 0 or less means satisfied.
    return tf.reduce_mean(tf.nn.relu(tf.stack(loss_vec)))


# Marabou checks properties 1-3 for every valid state; Vehicle 0.28 cannot
# compile those global versions into a loss, so search for violating states
# ourselves. "local": motion (vx, vy, omega, theta) within search_radius of a
# real state, position anywhere in [0, 1]^2. "box": anywhere in [0, 1]^6, as
# Marabou checks. "mixed": the first half of each batch local, the rest box.
search_radius = 0.05
search_steps = 5


def into_region(states, region):
    """Move a state the shortest way into a property's region, inside [0, 1]^6:
    "above": x + y >= 1 + ystar (property 1); "below": x + y <= 1 - ystar
    (property 2); "near": |x + y - 1| <= ystar and pitch in property 3's band.

    Outside the region the property holds trivially, its loss is constant and
    has no gradient, so a search step that leaves the region gets stuck there.
    Without this, most search states ended outside it and training reported a
    near-zero property loss while a third of the region was still violated.
    """
    theta, x, y = states[:, 3:4], states[:, 4:5], states[:, 5:6]
    if region in ("above", "near"):          # raise x + y to at least 1 + ystar (above) / 1 - ystar (near)
        target = 1.0 + args.ystar if region == "above" else 1.0 - args.ystar
        x = tf.clip_by_value(x + tf.nn.relu(target - x - y) / 2, 0.0, 1.0)
        y = tf.clip_by_value(y + tf.nn.relu(target - x - y), 0.0, 1.0)
    if region in ("below", "near"):          # lower x + y to at most 1 - ystar (below) / 1 + ystar (near)
        target = 1.0 - args.ystar if region == "below" else 1.0 + args.ystar
        x = tf.clip_by_value(x - tf.nn.relu(x + y - target) / 2, 0.0, 1.0)
        y = tf.clip_by_value(y - tf.nn.relu(x + y - target), 0.0, 1.0)
    if region == "near":
        theta = tf.clip_by_value(theta, *P3_THETA)
    return tf.concat([states[:, :3], theta, x, y], axis=1)


def find_violating_states(prop_loss_fn, x_batch, region):
    lo = tf.concat([tf.clip_by_value(x_batch[:, :4] - search_radius, 0.0, 1.0), tf.zeros_like(x_batch[:, 4:])], axis=1)
    hi = tf.concat([tf.clip_by_value(x_batch[:, :4] + search_radius, 0.0, 1.0), tf.ones_like(x_batch[:, 4:])], axis=1)
    if args.search != "local":
        in_box = tf.ones((pdt_batch_size, 1), tf.bool)
        if args.search == "mixed":
            in_box = tf.range(pdt_batch_size)[:, None] >= pdt_batch_size // 2
        lo = tf.where(in_box, tf.zeros_like(lo), lo)
        hi = tf.where(in_box, tf.ones_like(hi), hi)
    states = into_region(lo + tf.random.uniform(tf.shape(x_batch)) * (hi - lo), region)
    for _ in range(search_steps):
        with tf.GradientTape() as tape:
            tape.watch(states)
            loss = tf.reduce_sum(tf.stack(prop_loss_fn(n=pdt_batch_size, model=model_wrapper, ystar=args.ystar,
                                                       trainingStates=states, **PROP_PARAMS[region])))
        grad = tape.gradient(loss, states)
        grad = tf.zeros_like(states) if grad is None else grad
        states = tf.clip_by_value(states + 0.25 * (hi - lo) * tf.sign(grad), lo, hi)
        states = tf.stop_gradient(into_region(states, region))
    return states


@tf.function
def pdt_train_step(x_batch, y_batch):
    p1_states = find_violating_states(prop1_loss_fn, x_batch, "above")   # far above -> pitch down
    p2_states = find_violating_states(prop2_loss_fn, x_batch, "below")   # far below -> pitch up
    p3_states = find_violating_states(prop3_loss_fn, x_batch, "near")    # near the line -> no extreme output
    with tf.GradientTape() as tape:
        mse_loss = mse_loss_fn(y_batch, model_pdt(x_batch, training=True))
        common = dict(n=pdt_batch_size, model=model_wrapper)
        l_robust = property_loss(robust_loss_fn(**common, epsilon=args.epsilon, delta=args.delta,
                                                trainingStates=x_batch, trainingLabels=tf.reshape(y_batch, (-1,))))
        l_p1 = property_loss(prop1_loss_fn(**common, ystar=args.ystar, trainingStates=p1_states, **PROP_PARAMS["above"]))
        l_p2 = property_loss(prop2_loss_fn(**common, ystar=args.ystar, trainingStates=p2_states, **PROP_PARAMS["below"]))
        l_p3 = property_loss(prop3_loss_fn(**common, ystar=args.ystar, trainingStates=p3_states))
        constraint_loss = l_robust + l_p1 + l_p2 + l_p3
        total_loss = args.alpha * mse_loss + (1 - args.alpha) * constraint_loss
    grads = tape.gradient(total_loss, model_pdt.trainable_weights)
    optimizer_pdt.apply_gradients(zip(grads, model_pdt.trainable_weights))
    return tf.stack([mse_loss, l_robust, l_p1, l_p2, l_p3])


# The property losses above only see the states the search found. As an
# independent check, count how often each property is broken on random states
# from its whole region (what Marabou checks), each epoch.
_check_states = np.random.default_rng(0).uniform(0, 1, (200_000, 6)).astype("float32")
_check_sum = _check_states[:, 4] + _check_states[:, 5]
_check_near = (np.abs(_check_sum - 1) <= args.ystar) & (_check_states[:, 3] >= P3_THETA[0]) & (_check_states[:, 3] <= P3_THETA[1])


def box_violations(model):
    out = model.predict(_check_states, verbose=0, batch_size=8192).ravel()
    above, below = _check_sum >= 1 + args.ystar, _check_sum <= 1 - args.ystar
    near = out[_check_near]
    return ((out[above] < args.limit_above).mean(), (out[below] > args.limit_below).mean(),
            ((near < -0.1) | (near > 1.1)).mean())


print(f"PDT: {args.epochs} epochs, alpha={args.alpha}, lr={args.lr}, ystar={args.ystar}, "
      f"limits {args.limit_above}/{args.limit_below}, epsilon={args.epsilon}, delta={args.delta}, search={args.search}")
for epoch in range(args.epochs):
    start = time.time()
    totals, steps = np.zeros(5), 0
    for x_batch, y_batch in train_dataset_pdt:
        totals += pdt_train_step(x_batch, y_batch).numpy()
        steps += 1
    mse, rob, p1, p2, p3 = totals / steps
    _, val = metrics(model_pdt, X_val, y_val)
    v1, v2, v3 = box_violations(model_pdt)
    print(f"Epoch {epoch + 1}/{args.epochs}: MSE={mse:.5f}, Robust={rob - ROBUST_FLOOR:.4f} (above floor), "
          f"P1={p1:.4f}, P2={p2:.4f}, P3={p3:.4f}, P1/P2/P3 violated on {v1:.1%}/{v2:.1%}/{v3:.1%} of random region states, "
          f"Val MAE={val['MAE']:.4f}, Val R2={val['R2']:.4f}, Time={time.time() - start:.1f}s")

# -----------------------------------------------------------------------------
# Evaluation, plot and export
# -----------------------------------------------------------------------------
y_pred, pdt_metrics = metrics(model_pdt, X_test, y_test)
print("PDT model (test): " + ", ".join(f"{k}={v:.4f}" for k, v in pdt_metrics.items()))

plt.figure(figsize=(7, 7))
plt.scatter(y_test, y_pred, alpha=0.35, s=10, color="royalblue", label="PDT predictions (clipped to [0, 1])")
plt.plot([0, 1], [0, 1], "r--", lw=2, label="Ideal y = x")
plt.xlabel("True normalised actuator displacement ($e_x$)")
plt.ylabel("Predicted normalised actuator displacement ($e_x$)")
plt.title(f"PDT model: true vs predicted (test set, R² = {pdt_metrics['R2']:.4f})")
plt.grid(True, linestyle="--", alpha=0.5)
plt.legend()
plt.tight_layout()
plt.savefig(args.plot, dpi=150)
print(f"Saved {args.plot}")

# tf2onnx.convert.from_keras does not support Keras 3, so trace the model
# through a tf.function with a fixed input signature instead.
onnx_spec = (tf.TensorSpec((None, 6), tf.float32, name="input"),)
forward = tf.function(lambda x: model_pdt(x), input_signature=onnx_spec)
tf2onnx.convert.from_function(forward, input_signature=onnx_spec, opset=13, output_path=args.out)
print(f"Saved {args.out}")
