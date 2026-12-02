import difflib
import json
from pathlib import Path

import numpy as np

from ingredient2vec.glove_numpy import GloveParams


class UnknownIngredientError(ValueError):
    def __init__(self, name: str, suggestions: list[str]) -> None:
        self.name = name
        self.suggestions = suggestions

        message = f"unknown ingredient {name!r}"
        if suggestions:
            hint = ", ".join(suggestions)
            message += f"; did you mean: {hint}?"

        super().__init__(message)


class IngredientEmbeddings:
    """Ingredient vectors with 3 queries: substitutes, pairings and recipe completion."""

    def __init__(self, params: GloveParams, vocab: list[str]) -> None:
        if params.W.shape[0] != len(vocab):
            raise ValueError(f"{params.W.shape[0]} vectors for {len(vocab)} vocabulary entries")

        self.params = params
        self.vocab = list(vocab)
        self.index_of = {name: i for i, name in enumerate(vocab)}
        self.vectors = params.W + params.W_ctx
        lengths = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.unit_vectors = self.vectors / lengths

    def index(self, name: str) -> int:
        """Row number of an ingredient; unknown names raise UnknownIngredientError."""
        if name not in self.index_of:
            suggestions = difflib.get_close_matches(name, self.vocab, n=3)
            raise UnknownIngredientError(name, suggestions)
        return self.index_of[name]

    def top_k(
        self,
        scores: np.ndarray,
        exclude: set[int],
        k: int,
    ) -> list[tuple[str, float]]:
        """The k best-scoring ingredients, skipping the excluded rows."""
        order = np.argsort(-scores)
        result = list()
        for row in order:
            if int(row) in exclude:
                continue
            name = self.vocab[row]
            score = float(scores[row])
            result.append((name, score))
            if len(result) == k:
                break
        return result

    def substitutes(self, name: str, k: int = 10) -> list[tuple[str, float]]:
        """What can replace the ingredient: cosine between final vectors."""
        i = self.index(name)
        cosines = self.unit_vectors @ self.unit_vectors[i]
        return self.top_k(cosines, exclude={i}, k=k)

    def pairings(
        self,
        name: str,
        k: int = 10,
        with_popularity: bool = True,
    ) -> list[tuple[str, float]]:
        """
        What goes with the ingredient: w_x . w~_j + b~_j.

        with_popularity=False drops b~_j and favours pairs specific to this ingredient.
        """
        x = self.index(name)
        scores = self.params.W_ctx @ self.params.W[x]
        if with_popularity:
            scores += self.params.b_ctx
        return self.top_k(scores, exclude={x}, k=k)

    def complete(
        self,
        names: list[str],
        k: int = 10,
        with_popularity: bool = True,
    ) -> list[tuple[str, float]]:
        """
        Missing ingredients: score(j) = sum over i in S of (w_i . w~_j + b~_j).

        with_popularity=False drops the |S| * b~_j term, as in pairings.
        """
        rows = []
        for name in names:
            row = self.index(name)
            rows.append(row)
        w_sum = np.zeros(self.params.W.shape[1])
        for row in rows:
            w_sum += self.params.W[row]
        scores = self.params.W_ctx @ w_sum  # (sum of w_i) . w~_j for every j
        if with_popularity:
            scores = scores + len(rows) * self.params.b_ctx
        recipe_rows = set(rows)
        return self.top_k(scores, exclude=recipe_rows, k=k)

    def recipe_vector(self, names: list[str]) -> np.ndarray:
        """Mean of the final vectors of the recipe's ingredients."""
        total = np.zeros(self.vectors.shape[1])
        for name in names:
            row = self.index(name)
            total += self.vectors[row]
        return total / len(names)


def save_model(
    params: GloveParams,
    vocab: list[str],
    model_dir: Path,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        model_dir / "params.npz",
        W=params.W,
        W_ctx=params.W_ctx,
        b=params.b,
        b_ctx=params.b_ctx,
    )
    vocab_text = json.dumps(vocab, indent=2)
    vocab_path = model_dir / "vocab.json"
    vocab_path.write_text(vocab_text, encoding="utf-8")


def load_model(model_dir: Path) -> IngredientEmbeddings:
    with np.load(model_dir / "params.npz") as arrays:
        params = GloveParams(
            W=arrays["W"],
            W_ctx=arrays["W_ctx"],
            b=arrays["b"],
            b_ctx=arrays["b_ctx"],
        )
    vocab_path = model_dir / "vocab.json"
    vocab_text = vocab_path.read_text(encoding="utf-8")
    vocab = json.loads(vocab_text)
    return IngredientEmbeddings(params, vocab)
