import jax
import jax.numpy as jnp


def dense(
        input_shape=(),
        key=None,
        neuron_num=0,
        activation=None,
        params=None,
        dtype=jnp.float32,
        **kwargs,
):
    if params is None:
        inp_num = input_shape[-1]
        spread = jnp.sqrt(6 / inp_num)
        params = {
            "weights": jax.random.uniform(
                key,
                shape=(neuron_num, inp_num),
                dtype=dtype,
                minval=-spread,
                maxval=spread
            ),
            "biases": jnp.zeros(shape=(neuron_num,), dtype=dtype),
        }

    def dense_func(layer_input, p, **kw):
        return jnp.dot(jnp.astype(layer_input, dtype), p["weights"].T) + p["biases"]

    def dense_func_activation(layer_input, p, **kw):
        return activation(dense_func(layer_input, p, **kw))

    out_shape = input_shape[:-1] + (neuron_num,)

    if activation is None:
        return dense_func, params, out_shape
    else:
        return dense_func_activation, params, out_shape


def relu(x):
    return jnp.maximum(0, x)


def softmax(x):
    return jnp.exp(x) / jnp.sum(jnp.exp(x), axis=-1, keepdims=True)

