import os
import time

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import jax
import jax.numpy as jnp
import layers
import model
from sklearn.datasets import fetch_openml
import pandas as pd


def get_batches(data, targets, batch_size, key=None):
    x = jnp.asarray(data)
    y = jnp.asarray(targets)

    n = len(x)
    indices = jnp.arange(n)

    if key is not None:
        indices = jax.random.permutation(key, indices)

    for i in range(0, n, batch_size):
        idx = indices[i:i + batch_size]
        yield x[idx], y[idx]


def main():
    mnist = fetch_openml('mnist_784', version=1, as_frame=False, parser='liac-arff')
    train_data = jax.device_put(mnist["data"].astype(jnp.float32) / 255.0)
    train_target = jax.device_put(mnist["target"].astype(jnp.int32))

    batch_size = 64

    input_shape = (784,)
    mnist_model_layers = [
        {
            "name": "Dense",
            "layer_function": layers.dense,
            "settings": {
                "neuron_num": 128,
                "activation": layers.relu,
            }
        },
        {
            "name": "Dense",
            "layer_function": layers.dense,
            "settings": {
                "neuron_num": 10,
            }
        },
    ]

    optimizer_state = {"steps": 0}

    model_function, model_params = model.compile_model(input_shape, mnist_model_layers)

    step_function = model.make_step_function(
        model_function,
        model.cross_entropy_loss_softmax,
        model.sgd,
    )

    epoch_function = model.make_epoch_function(step_function)

    n = len(train_data)
    n_batches = n // batch_size
    n_samples = n_batches * batch_size

    key = jax.random.key(42)

    for i in range(100):
        t0 = time.perf_counter()
        key, subkey = jax.random.split(key)

        indices = jax.random.permutation(subkey, n)[:n_samples]

        train_batches = train_data[indices].reshape(n_batches, batch_size, 784)
        target_batches = train_target[indices].reshape(n_batches, batch_size)

        loss, model_params, optimizer_state = epoch_function(
            params=model_params,
            state=optimizer_state,
            data=train_batches,
            targets=target_batches,
        )

        loss.block_until_ready()

        print(f"Loss: {loss:.3f}, Time: {time.perf_counter() - t0}")


if __name__ == "__main__":
    main()
    # print(jax.devices())