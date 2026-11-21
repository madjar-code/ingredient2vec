import numpy as np
import pytest

from ingredient2vec.cooccurrence import build_cooccurrence, nonzero_pairs
from ingredient2vec.data import Recipe

# The matrix from the theory document (§3.1); rows and columns follow TOY_VOCAB
EXPECTED = np.array(
    [
        [0, 2, 2, 0, 2, 0],
        [2, 0, 2, 0, 1, 0],
        [2, 2, 0, 1, 1, 0],
        [0, 0, 1, 0, 2, 2],
        [2, 1, 1, 2, 0, 1],
        [0, 0, 0, 2, 1, 0],
    ],
    dtype=float,
)


def test_toy_matrix_matches_theory(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    assert np.array_equal(X, EXPECTED)


def test_matrix_is_symmetric_with_zero_diagonal(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    assert np.array_equal(X, X.T)
    assert np.all(np.diag(X) == 0)


def test_inverse_length_gives_each_ingredient_weight_one_per_recipe(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab, weighting="inverse_length")
    for i, name in enumerate(toy_vocab):
        recipes_with_name = 0
        for recipe in toy_recipes:
            if name in recipe.ingredients:
                recipes_with_name += 1
        assert X[i].sum() == pytest.approx(recipes_with_name)


def test_unknown_ingredients_are_ignored(toy_vocab):
    recipe = Recipe("toy", "toy", "toy", ("ginger", "soy_sauce", "unicorn_horn"))
    X = build_cooccurrence([recipe], toy_vocab)
    # Only the pair soy_sauce-ginger is counted, written into two cells
    assert X.sum() == 2


def test_nonzero_pairs_of_toy_matrix(toy_recipes, toy_vocab):
    X = build_cooccurrence(toy_recipes, toy_vocab)
    pairs = nonzero_pairs(X)
    assert len(pairs) == 20  # 10 distinct pairs, each written into two cells
    assert (0, 1, 2.0) in pairs  # soy_sauce-ginger met twice


def test_unknown_weighting_raises(toy_recipes, toy_vocab):
    with pytest.raises(ValueError):
        build_cooccurrence(toy_recipes, toy_vocab, weighting="magic")
