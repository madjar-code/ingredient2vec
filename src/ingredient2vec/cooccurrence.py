import numpy as np

from ingredient2vec.data import Recipe

WEIGHTINGS = ("count", "inverse_length")


def build_cooccurrence(
    recipes: list[Recipe],
    vocab: list[str],
    weighting: str = "count",
) -> np.ndarray:
    """
    X[i, j] = how many recipes contain both vocab[i] and vocab[j].

    weighting="count": every pair inside a recipe adds 1.
    weighting="inverse_length": every pair adds 1 / (n - 1), where n is the
    recipe length, so each ingredient gets a total weight of 1 per recipe.
    """

    if weighting not in WEIGHTINGS:
        raise ValueError(f"weighting must be one of {WEIGHTINGS}, got {weighting!r}")

    index_of = {name: i for i, name in enumerate(vocab)}
    size = len(vocab)
    X = np.zeros((size, size))

    for recipe in recipes:
        ids = list()

        for name in recipe.ingredients:
            if name in index_of:
                ids.append(index_of[name])

        n = len(ids)

        if n < 2:
            continue

        if weighting == "count":
            pair_weight = 1.0
        else:
            pair_weight = 1.0 / (n - 1)

        # Every unordered pair(a, b) with a < b, written into both cells
        for a in range(n):
            for b in range(a + 1, n):
                X[ids[a], ids[b]] += pair_weight
                X[ids[b], ids[a]] += pair_weight
    return X


def nonzero_pairs(X: np.ndarray) -> list[tuple[int, int, float]]:
    """All ordered pairs (i, j) with X[i, j] > 0: the training examples of GloVe."""
    pairs = list()
    size = X.shape[0]
    for i in range(size):
        for j in range(size):
            if X[i, j] > 0:
                pairs.append((i, j, X[i, j]))
    return pairs
