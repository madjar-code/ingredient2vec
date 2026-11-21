from dataclasses import dataclass

import numpy as np

from ingredient2vec.cooccurrence import nonzero_pairs

@dataclass
class GloveParams:
    W: np.ndarray
    W_ctx: np.ndarray
    b: np.ndarray
    b_ctx: np.ndarray


def init_params(vocab_size: int, dim: int, rng: np.random.Generator) -> GloveParams:
    """Small random vectors in [-0.5 / dim, 0.5 / dim] and zero biases."""
    W = (rng.random((vocab_size, dim)) - 0.5) / dim
    W_ctx = (rng.random((vocab_size, dim)) - 0.5) / dim
    b = np.zeros(vocab_size)
    b_ctx = np.zeros(vocab_size)
    return GloveParams(W, W_ctx, b, b_ctx)


def weight(x: float, x_max: float, alpha: float) -> float:
    if x >= x_max:
        return 1.0
    return (x / x_max) ** alpha


def pair_error(params: GloveParams, i: int, j: int, x: float) -> float:
    """e_ij = w_i * w~_j + b_i + b~_j - log x"""
    prediction = np.dot(params.W[i], params.W_ctx[j]) + params.b[i] + params.b_ctx[j]
    return float (prediction - np.log(x))


@dataclass
class PairGradients:
    w: np.ndarray  # dJ_ij / dw_i, shape (D,)
    w_ctx: np.ndarray  # dJ_ij / dw~_j, shape (D,)
    b: float  # dJ_ij / db_i
    b_ctx: float  # dJ_ij / db~_j


def pair_loss_and_gradients(
    params: GloveParams,
    i: int,
    j: int,
    x: float,
    x_max: float,
    alpha: float,
) -> tuple[float, PairGradients]:
    error = pair_error(params, i, j, x)
    f = weight(x, x_max, alpha)

    loss = 0.5 * f * error**2
    weighted_error = error * f

    grads = PairGradients(
        w=weighted_error * params.W_ctx[j],
        w_ctx=weighted_error * params.W[i],
        b=weighted_error,
        b_ctx=weighted_error,
    )

    return loss, grads


def total_loss(
    params: GloveParams,
    pairs: list[tuple[int, int, float]],
    x_max: float,
    alpha: float,
) -> float:
    """Exact J: the sum of J_ij over all nonzero pairs with the current parameters."""
    total = 0.0
    for i, j, x in pairs:
        error = pair_error(params, i, j, x)
        total += 0.5 * weight(x, x_max, alpha) * error**2
    return total


@dataclass
class AdaGradState:
    """Accumulated squared gradients G: one numer per parameter."""

    W: np.ndarray
    W_ctx: np.ndarray
    b: np.ndarray
    b_ctx: np.ndarray


def init_adagrad(params: GloveParams) -> AdaGradState:
    """G starts at 1, so the first step is about learning_rate * g."""
    return AdaGradState(
        W=np.ones_like(params.W),
        W_ctx=np.ones_like(params.W_ctx),
        b=np.ones_like(params.b),
        b_ctx=np.ones_like(params.b_ctx),
    )


def adagrad_update(
    params: GloveParams,
    state: AdaGradState,
    i: int,
    j: int,
    grads: PairGradients,
    learning_rate: float,
) -> None:
    """Update the 4 parameters of pair (i, j): G += g ** 2, theta -= lr * g  / sqrt(G)."""
    state.W[i] += grads.w**2
    params.W[i] -= learning_rate * grads.w / np.sqrt(state.W[i])

    state.W_ctx[j] += grads.w_ctx**2
    params.W_ctx[j] -= learning_rate * grads.w_ctx / np.sqrt(state.W_ctx[j])

    state.b[i] += grads.b**2
    params.b[i] -= learning_rate * grads.b / np.sqrt(state.b[i])

    state.b_ctx[j] += grads.b_ctx**2
    params.b_ctx[j] -= learning_rate * grads.b_ctx / np.sqrt(state.b_ctx[j])


def train_epoch(
    params: GloveParams,
    state: AdaGradState,
    pairs: list[tuple[int, int, float]],
    x_max: float,
    alpha: float,
    learning_rate: float,
    rng: np.random.Generator,
) -> None:
    """One pass over all nonzero pairs in a fresh random order."""
    order = rng.permutation(len(pairs))
    for index in order:
        i, j, x = pairs[index]
        _, grads = pair_loss_and_gradients(params, i, j, x, x_max, alpha)
        adagrad_update(params, state, i, j, grads, learning_rate)


def train(
    X: np.ndarray,
    dim: int,
    epochs: int,
    x_max: float = 100.0,
    alpha: float = 0.75,
    learning_rate: float = 0.05,
    seed: int = 0,
    log_every: int = 0,
) -> tuple[GloveParams, list[float]]:
    """
    Train GloVe on the co-occurrence matrix X.

    Returns the parameters and the exact loss J after every epoch.
    log_every > 0 prints the loss every log_every epochs.
    """
    pairs = nonzero_pairs(X)
    rng = np.random.default_rng(seed)
    params = init_params(X.shape[0], dim, rng)
    state = init_adagrad(params)
    history = []
    for epoch in range(1, epochs + 1):
        train_epoch(params, state, pairs, x_max, alpha, learning_rate, rng)
        loss = total_loss(params, pairs, x_max, alpha)
        history.append(loss)
        if log_every > 0 and epoch % log_every == 0:
            print(f"epoch {epoch:4d}  J = {loss:.4f}")
    return params, history


def embeddings(params: GloveParams) -> np.ndarray:
    """Final ingedient vectors v_i = w_i + w~_i."""
    return params.W + params.W_ctx
