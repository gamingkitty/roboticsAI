import jax
import jax.numpy as jnp


def compile_model(
        input_shape,
        layers,
        seed=42,
):
    keys = jax.random.split(jax.random.key(seed), len(layers))
    model_params = {}
    layer_functions = []
    for i, layer in enumerate(layers):
        layer_creation_func = layer["layer_function"]
        layer_settings = layer["settings"]
        func, params, input_shape = layer_creation_func(input_shape=input_shape, key=keys[i], **layer_settings)

        layer_name = layer["name"]
        if layer_name is None:
            layer_name = layer_creation_func.__name__

        param_key = f"Layer {i + 1}: {layer_name}"
        model_params[param_key] = params
        layer_functions.append((func, param_key))

    def model_function(model_in, p, **kwargs):
        for layer_func, key in layer_functions:
            model_in = layer_func(model_in, p[key])
        return model_in

    return jax.jit(model_function), model_params


def normalize_gradient(gradient, clip):
    norm = jnp.sqrt(sum(jnp.sum(param ** 2) for param in jax.tree.leaves(gradient)))

    scale = clip / jnp.maximum(norm, clip)

    return jax.tree.map(lambda x: x * scale, gradient)


def cross_entropy_loss_softmax(output, target):
    return jnp.mean(jax.scipy.special.logsumexp(output, axis=-1) - output[jnp.arange(target.shape[0]), target])


def make_step_function(model_function, loss, optimizer_function, clip=1):
    def total_loss_function(model_in, target, params):
        return loss(model_function(model_in, params), target)

    grad_func = jax.value_and_grad(total_loss_function, argnums=2)

    def step(train, target, params, state):
        l, gradient = grad_func(train, target, params)
        normalized_grad = normalize_gradient(gradient, clip)
        new_params, new_state = optimizer_function(params, state, normalized_grad)
        return l, new_params, new_state

    return jax.jit(step)


def make_epoch_function(step_function):
    def epoch(params, state, data, targets):
        def body(carry, batch):
            p, s = carry
            x, y = batch

            loss, p, s = step_function(
                x, y, p, s
            )

            return (p, s), loss

        (params, state), losses = jax.lax.scan(body, (params, state), (data, targets))
        return jnp.mean(losses), params, state
    return jax.jit(epoch)


def sgd(params, state, gradient, learning_rate=0.01):
    new_state = {"steps": state["steps"] + 1}
    return jax.tree.map(lambda param, grad: param - learning_rate * grad, params, gradient), new_state

