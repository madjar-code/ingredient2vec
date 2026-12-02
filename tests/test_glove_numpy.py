import numpy as np
import pytest

from ingredient2vec.cooccurrence import build_cooccurrence, nonzero_pairs
from ingredient2vec.glove_numpy import (
    GloveParams,
    init_params,
    pair_loss_and_gradients,
    train,
    weight,
)

# Toy setting from the theory document: counts are at most 2, so x_max = 3
X_MAX = 3.0
ALPHA = 0.75


def test_weight_function_matches_theory():
    assert weight(1.0, X_MAX, ALPHA) == pytest.approx(0.4387, abs=1e-4)
    assert weight(2.0, X_MAX, ALPHA) == pytest.approx(0.7378, abs=1e-4)
    assert weight(3.0, X_MAX, ALPHA) == 1.0
    assert weight(10.0, X_MAX, ALPHA) == 1.0


def test_pair_gradients_match_theory_example():
    # Theory, §6.2: pair soy_sauce-egg, X = 2, D = 2
    params = GloveParams(
        W=np.array([[0.2, -0.1]]),
        W_ctx=np.array([[0.3, 0.4]]),
        b=np.array([0.1]),
        b_ctx=np.array([0.0]),
    )
    loss, grads = pair_loss_and_gradients(params, 0, 0, 2.0, X_MAX, ALPHA)
    assert loss == pytest.approx(0.1212, abs=1e-4)
    assert grads.w == pytest.approx([-0.1269, -0.1691], abs=1e-4)
    assert grads.w_ctx == pytest.approx([-0.0846, 0.0423], abs=1e-4)
    assert grads.b == pytest.approx(-0.4229, abs=1e-4)
    assert grads.b_ctx == pytest.approx(-0.4229, abs=1e-4)


def numerical_derivative(
    params: GloveParams,
    pair: tuple[int, int, float],
    array: np.ndarray,
    index: tuple[int, ...],
    eps: float = 1e-6,
) -> float:
    """
    Central difference (J_ij(theta + eps) - J_ij(theta - eps)) / (2 * eps).

    array must be one of the arrays inside params; index points to one element of it.
    """
    i, j, x = pair
    original = array[index]

    array[index] = original + eps
    loss_plus, _ = pair_loss_and_gradients(params, i, j, x, X_MAX, ALPHA)
    array[index] = original - eps
    loss_minus, _ = pair_loss_and_gradients(params, i, j, x, X_MAX, ALPHA)
    array[index] = original  # restore the parameter

    return (loss_plus - loss_minus) / (2 * eps)


def test_gradients_match_numerical_derivatives(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_recipes)
    dim = 3
    rng = np.random.default_rng(0)
    params = init_params(len(toy_vocab), dim, rng)

    # Nonzero biases, so that their gradients are checked at a general point too
    params.b = rng.normal(size=len(toy_vocab))
    params.b_ctx = rng.normal(size=len(toy_vocab))

    for pair in nonzero_pairs(X):
        i, j, x = pair
        _, grads = pair_loss_and_gradients(params, i, j, x, X_MAX, ALPHA)
        for d in range(dim):
            expected_w = numerical_derivative(params, pair, params.W, (i, d))
            expected_w_ctx = numerical_derivative(params, pair, params.W_ctx, (j, d))
            assert grads.w[d] == pytest.approx(expected_w, abs=1e-7)
            assert grads.w_ctx[d] == pytest.approx(expected_w_ctx, abs=1e-7)

        expected_b = numerical_derivative(params, pair, params.b, (i,))
        expected_b_ctx = numerical_derivative(params, pair, params.b_ctx, (j,))
        assert grads.b == pytest.approx(expected_b, abs=1e-7)
        assert grads.b_ctx == pytest.approx(expected_b_ctx, abs=1e-7)


def test_zero_vectors_get_zero_gradients():
    params = GloveParams(
        W=np.zeros((2, 3)),
        W_ctx=np.zeros((2, 3)),
        b=np.zeros(2),
        b_ctx=np.zeros(2),
    )
    _, grads = pair_loss_and_gradients(params, 0, 1, 2.0, X_MAX, ALPHA)
    assert np.all(grads.w == 0)
    assert np.all(grads.w_ctx == 0)
    assert grads.b != 0


def test_training_decreases_loss(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    _, history = train(X, dim=2, epochs=50, x_max=X_MAX, seed=0)
    assert history[-1] < history[0]


def test_training_is_reproducible(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    params_a, _ = train(X, dim=2, epochs=20, x_max=X_MAX, seed=7)
    params_b, _ = train(X, dim=2, epochs=20, x_max=X_MAX, seed=7)
    assert np.array_equal(params_a.W, params_b.W)
    assert np.array_equal(params_a.b_ctx, params_b.b_ctx)
