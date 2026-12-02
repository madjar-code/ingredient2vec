import numpy as np
import pytest
import torch

from ingredient2vec import glove_numpy, glove_torch
from ingredient2vec.cooccurrence import build_cooccurrence, nonzero_pairs
from ingredient2vec.glove_numpy import init_params, pair_loss_and_gradients
from ingredient2vec.glove_torch import GloveModel, batch_loss, pairs_to_tensors, weight_tensor

X_MAX = 3.0
ALPHA = 0.75


def random_params(vocab_size: int, dim: int, seed: int = 0) -> glove_numpy.GloveParams:
    """Random vectors and random nonzero biases: a general point for gradient checks."""
    rng = np.random.default_rng(seed)
    params = init_params(vocab_size, dim, rng)
    params.b = rng.normal(size=vocab_size)
    params.b_ctx = rng.normal(size=vocab_size)
    return params


def test_to_params_returns_the_initial_parameters():
    params = random_params(vocab_size=4, dim=3)
    restored = GloveModel(params, dtype=torch.float64).to_params()
    assert np.array_equal(restored.W, params.W)
    assert np.array_equal(restored.W_ctx, params.W_ctx)
    assert np.array_equal(restored.b, params.b)
    assert np.array_equal(restored.b_ctx, params.b_ctx)


def test_weight_tensor_matches_numpy_weight():
    x = torch.tensor([0.5, 1.0, 2.0, 3.0, 10.0], dtype=torch.float64)
    f = weight_tensor(x, X_MAX, ALPHA)
    for k in range(len(x)):
        expected = glove_numpy.weight(float(x[k]), X_MAX, ALPHA)
        assert float(f[k]) == pytest.approx(expected, abs=1e-12)


def test_batch_gradients_are_sums_of_hand_derived_pair_gradients(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    pairs = nonzero_pairs(X)
    params = random_params(len(toy_vocab), dim=3)

    # Autograd: one batch with all 20 toy pairs
    model = GloveModel(params, dtype=torch.float64)
    rows, cols, values = pairs_to_tensors(pairs, torch.float64)
    loss = batch_loss(model, rows, cols, torch.log(values), weight_tensor(values, X_MAX, ALPHA))
    loss.backward()

    # Hand-derived gradients from glove_numpy, summed per parameter row
    expected_W = np.zeros_like(params.W)
    expected_W_ctx = np.zeros_like(params.W_ctx)
    expected_b = np.zeros_like(params.b)
    expected_b_ctx = np.zeros_like(params.b_ctx)
    for i, j, x in pairs:
        _, grads = pair_loss_and_gradients(params, i, j, x, X_MAX, ALPHA)
        expected_W[i] += grads.w
        expected_W_ctx[j] += grads.w_ctx
        expected_b[i] += grads.b
        expected_b_ctx[j] += grads.b_ctx

    assert model.W.weight.grad.numpy() == pytest.approx(expected_W, abs=1e-12)
    assert model.W_ctx.weight.grad.numpy() == pytest.approx(expected_W_ctx, abs=1e-12)
    assert model.b.weight.grad.numpy().reshape(-1) == pytest.approx(expected_b, abs=1e-12)
    assert model.b_ctx.weight.grad.numpy().reshape(-1) == pytest.approx(expected_b_ctx, abs=1e-12)


def test_training_matches_reference_with_batch_size_one(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    settings = {"dim": 2, "epochs": 5, "x_max": X_MAX, "learning_rate": 0.05, "seed": 0}
    reference, reference_history = glove_numpy.train(X, **settings)
    working, working_history = glove_torch.train(X, batch_size=1, dtype=torch.float64, **settings)
    # Differences come only from eps = 1e-10 in the Adagrad denominator
    assert working.W == pytest.approx(reference.W, abs=1e-9)
    assert working.W_ctx == pytest.approx(reference.W_ctx, abs=1e-9)
    assert working.b == pytest.approx(reference.b, abs=1e-9)
    assert working.b_ctx == pytest.approx(reference.b_ctx, abs=1e-9)
    assert working_history == pytest.approx(reference_history, rel=1e-9)


def test_mini_batch_training_decreases_loss(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    _, history = glove_torch.train(X, dim=2, epochs=50, batch_size=8, x_max=X_MAX, seed=0)
    assert history[-1] < history[0]
