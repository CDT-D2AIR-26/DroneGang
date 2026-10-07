import tensorflow as tf
loss_fn = tf.keras.losses.MeanSquaredError()
y = tf.ones((32,))
p = tf.zeros((32, 1))
print("Loss object output:", loss_fn(y, p).shape)
try:
    print("Function output:", tf.keras.losses.mean_squared_error(y, p).shape)
except Exception as e:
    print("Function failed:", e)
