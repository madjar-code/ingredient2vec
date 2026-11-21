from collections import Counter
from collections.abc import Callable
from functools import partial

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from ingredient2vec.data import Recipe
from ingredient2vec.embeddings import IngredientEmbeddings
from ingredient2vec.glove_numpy import GloveParams


def same_category_share(
    model: IngredientEmbeddings,
    category_of: dict[str, str],
    k: int = 10,
) -> float:
    """Average share of the k nearest neighbours that belong to the ingredient's own category."""
    total = 0.0
    for name in model.vocab:
        neighbours = model.substitutes(name, k=k)  # fewer than k only in a tiny vocabulary
        same = 0
        for neighbour, _ in neighbours:
            if category_of[neighbour] == category_of[name]:
                same += 1
        total += same / len(neighbours)
    return total / len(model.vocab)


def random_category_share(vocab: list[str], category_of: dict[str, str]) -> float:
    """Expected same-category share of random neighbours: sum of n_c (n_c - 1) / (V (V - 1))."""
    category_sizes = Counter(category_of[name] for name in vocab)
    same_category_pairs = 0
    for n_c in category_sizes.values():
        same_category_pairs += n_c * (n_c - 1)
    size = len(vocab)
    return same_category_pairs / (size * (size - 1))


def bag_of_ingredients(recipes: list[Recipe], vocab: list[str]) -> np.ndarray:
    """Matrix (recipes, V): 1 where the ingredient is in the recipe, 0 elsewhere."""
    index_of = {name: i for i, name in enumerate(vocab)}
    features = np.zeros((len(recipes), len(vocab)))
    for row, recipe in enumerate(recipes):
        for name in recipe.ingredients:
            column = index_of[name]
            features[row, column] = 1.0
    return features


def recipe_vectors(model: IngredientEmbeddings, recipes: list[Recipe]) -> np.ndarray:
    """Matrix (recipes, D): the recipe vector of every recipe."""
    rows = []
    for recipe in recipes:
        names = list(recipe.ingredients)
        vector = model.recipe_vector(names)
        rows.append(vector)
    return np.array(rows)


def cuisine_accuracy(
    train_features: np.ndarray,
    train_recipes: list[Recipe],
    eval_features: np.ndarray,
    eval_recipes: list[Recipe],
) -> float:
    """Fit logistic regression on train; balanced accuracy of the regions it predicts on eval."""
    train_regions = [recipe.region for recipe in train_recipes]
    eval_regions = [recipe.region for recipe in eval_recipes]
    classifier = LogisticRegression(class_weight="balanced", max_iter=1000)
    classifier.fit(train_features, train_regions)
    predicted = classifier.predict(eval_features)
    accuracy = balanced_accuracy_score(eval_regions, predicted)
    return float(accuracy)


# A ranking takes the known ingredients of a recipe and returns all other
# ingredients of the vocabulary, the most likely missing one first
Ranking = Callable[[list[str]], list[str]]


def popularity_ranking(known: list[str], vocab: list[str]) -> list[str]:
    """
    Baseline: every ingredient outside the recipe, the most frequent in the train first.

    The vocabulary is already sorted by frequency in train.
    """
    known_set = set(known)
    ranking = list()

    for name in vocab:
        if name not in known_set:
            ranking.append(name)
    return ranking


def glove_ranking(
    known: list[str], model: IngredientEmbeddings, with_popularity: bool
) -> list[str]:
    """Every ingredient outside the recipe, ordered by the completion score."""
    vocab_size = len(model.vocab)  # ask for every candidate, not only the top ten
    suggestions = model.complete(known, k=vocab_size, with_popularity=with_popularity)
    ranking = []
    for name, _ in suggestions:
        ranking.append(name)
    return ranking


def hidden_ingredient_ranks(recipes: list[Recipe], ranking: Ranking) -> list[int]:
    """Hide every ingredient of every recipe in turn; the rank of the hidden one (1 = first)."""
    ranks = []
    for recipe in recipes:
        for hidden in recipe.ingredients:
            known = []
            for name in recipe.ingredients:
                if name != hidden:
                    known.append(name)
            candidates = ranking(known)
            rank = candidates.index(hidden) + 1
            ranks.append(rank)
    return ranks


def hit_at_k(ranks: list[int], k: int) -> float:
    """Share of cases where the hidden ingredient is among the first k suggestions."""
    hits = 0
    for rank in ranks:
        if rank <= k:
            hits += 1
    return hits / len(ranks)


def evaluate(
    model: IngredientEmbeddings,
    train_recipes: list[Recipe],
    eval_recipes: list[Recipe],
    category_of: dict[str, str],
    with_popularity: bool = False,
) -> dict[str, float]:
    """
    All 3 checks of one model on eval_recipes: the report used to compare models.

    Logistic regression for the cuisine check is fitted on train_recipes. with_popularity
    selects the completion score: GloVe completes recipes better without it.
    """
    category_share = same_category_share(model, category_of, k=10)
    report = {"category_share": category_share}

    train_features = recipe_vectors(model, train_recipes)
    eval_features = recipe_vectors(model, eval_recipes)
    report["cuisine_accuracy"] = cuisine_accuracy(
        train_features, train_recipes, eval_features, eval_recipes
    )

    ranking = partial(glove_ranking, model=model, with_popularity=with_popularity)
    ranks = hidden_ingredient_ranks(eval_recipes, ranking)
    for k in (1, 5, 10):
        report[f"hit@{k}"] = hit_at_k(ranks, k)
    return report
