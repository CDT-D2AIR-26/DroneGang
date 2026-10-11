import numpy as np
import tensorflow as tf
import vehicle_lang as vcl
import vehicle_lang.loss.tensorflow as loss_tf
from sklearn.model_selection import train_test_split
import pandas as pd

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
spec = loss_tf.load_specification(
    "robustness_pdt.vcl",
    logic=vcl.CustomDifferentiableLogic("qllAdditive")
)
constraint_loss_fn = spec["robust"]

def model_wrapper(x):
    if len(x.shape) == 1:
        return model_pdt(tf.expand_dims(x, 0))[0]
    return model_pdt(x)

optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
mse_loss_fn = tf.keras.losses.MeanSquaredError()

epochs = 2
alpha = 0.4 # Weight for MSE (task loss) vs Constraint loss
epsilon = 0.05
delta = 0.1

for epoch in range(epochs):
    epoch_mse = 0
    epoch_constraint = 0
    steps = 0
    for step, (x_batch, y_batch) in enumerate(train_dataset.take(5)):
        with tf.GradientTape() as tape:
            # 1. Base task loss
            predictions = model_pdt(x_batch)
            mse_loss = mse_loss_fn(y_batch, predictions)

            # 2. Vehicle Constraint Loss
            # trainingStates expects (batch_size, 6), trainingLabels expects (batch_size,)
            y_batch_1d = tf.reshape(y_batch, (-1,))

            c_loss = constraint_loss_fn(
                n=x_batch.shape[0],
                model=model_wrapper,
                epsilon=tf.constant(epsilon, dtype=tf.float32),
                delta=tf.constant(delta, dtype=tf.float32),
                trainingStates=x_batch,
                trainingLabels=y_batch_1d
            )
            
            # The constraint loss is a list of scalar tensors (one for each batch item).
            # We stack them and take the mean.
            constraint_loss_mean = tf.reduce_mean(tf.stack(c_loss))
            
            # Blended loss
            total_loss = alpha * mse_loss + (1 - alpha) * constraint_loss_mean
        
        grads = tape.gradient(total_loss, model_pdt.trainable_weights)
        optimizer.apply_gradients(zip(grads, model_pdt.trainable_weights))
        
        epoch_mse += mse_loss.numpy()
        epoch_constraint += constraint_loss_mean.numpy()
        steps += 1

    print(f"Epoch {epoch+1}: MSE Loss: {epoch_mse/steps:.4f}, Constraint Loss: {epoch_constraint/steps:.4f}")
