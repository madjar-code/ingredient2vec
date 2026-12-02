from functools import partial

import numpy as np
import pytest

from ingredient2vec.data import Recipe
from ingredient2vec.embeddings import IngredientEmbeddings
from ingredient2vec.evaluation import (
    bag_of_ingredients,
    cuisine_accuracy,
    evaluate,
    hidden_ingredient_ranks,
    hit_at_k,
    popularity_ranking,
    random_category_share,
    same_category_share,
)
from ingredient2vec.glove_numpy import GloveParams, init_params

CATEGORY_OF = {"a": "x", "b": "x", "c": "y", "d": "y"}


def test_same_category_share_on_hand_made_vectors():
    # a and b point one way, c and d another; the categories follow the directions
    W = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]])
    params = GloveParams(W=W, W_ctx=W.copy(), b=np.zeros(4), b_ctx=np.zeros(4))
    model = IngredientEmbeddings(params, ["a", "b", "c", "d"])
    # The nearest neighbour is always from the same category, the second one never
    assert same_category_share(model, CATEGORY_OF, k=1) == pytest.approx(1.0)
    assert same_category_share(model, CATEGORY_OF, k=2) == pytest.approx(0.5)


def test_random_category_share_counts_same_category_pairs():
    # Every ingredient has one ingredient of its category among the three others
    share = random_category_share(["a", "b", "c", "d"], CATEGORY_OF)
    assert share == pytest.approx(1 / 3)


def test_bag_of_ingredients_marks_the_recipe_ingredients(toy_recipes, toy_vocab):
    features = bag_of_ingredients(toy_recipes, toy_vocab)
    assert features.shape == (8, 6)
    for row, recipe in enumerate(toy_recipes):
        assert features[row].sum() == len(recipe.ingredients)
    # Recipe 1 is soy_sauce, ginger, garlic
    soy = toy_vocab.index("soy_sauce")
    egg = toy_vocab.index("egg")
    assert features[0, soy] == 1.0
    assert features[0, egg] == 0.0


def test_cuisine_accuracy_on_separable_features():
    train_recipes = []
    for region in ["a", "a", "b", "b"]:
        train_recipes.append(Recipe("toy", region, region, ("x", "y")))
    eval_recipes = [Recipe("toy", "a", "a", ("x", "y")), Recipe("toy", "b", "b", ("x", "y"))]
    train_features = np.array([[0.0], [0.1], [1.0], [1.1]])
    eval_features = np.array([[0.05], [1.05]])
    accuracy = cuisine_accuracy(train_features, train_recipes, eval_features, eval_recipes)
    assert accuracy == 1.0


def test_popularity_ranking_skips_known_and_keeps_vocab_order():
    ranking = popularity_ranking(["b"], vocab=["d", "a", "b", "c"])
    assert ranking == ["d", "a", "c"]


def test_hidden_ingredient_ranks_and_hit_at_k():
    ranking = partial(popularity_ranking, vocab=["d", "a", "b", "c"])  # d is the most popular
    recipes = [Recipe("toy", "toy", "toy", ("a", "c"))]
    ranks = hidden_ingredient_ranks(recipes, ranking)
    # Hide a: candidates d, a, b -> rank 2; hide c: candidates d, b, c -> rank 3
    assert ranks == [2, 3]
    assert hit_at_k(ranks, 1) == 0.0
    assert hit_at_k(ranks, 2) == 0.5
    assert hit_at_k(ranks, 3) == 1.0


def test_evaluate_reports_all_metrics(toy_regional_recipes, toy_vocab, toy_categories):
    rng = np.random.default_rng(0)
    params = init_params(len(toy_vocab), 3, rng)
    model = IngredientEmbeddings(params, toy_vocab)
    report = evaluate(model, toy_regional_recipes, toy_regional_recipes, toy_categories)
    assert set(report) == {"category_share", "cuisine_accuracy", "hit@1", "hit@5", "hit@10"}
    for value in report.values():
        assert 0.0 <= value <= 1.0
