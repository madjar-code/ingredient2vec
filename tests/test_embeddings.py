import numpy as np
import pytest

from ingredient2vec.embeddings import (
    IngredientEmbeddings,
    UnknownIngredientError,
    load_model,
    save_model,
)
from ingredient2vec.glove_numpy import GloveParams

VOCAB = ["a", "b", "c", "d"]


@pytest.fixture
def params() -> GloveParams:
    """Hand-made vectors: b points almost like a, c is orthogonal to a, d is opposite to a."""
    W = np.array([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [-1.0, 0.0]])
    return GloveParams(
        W=W,
        W_ctx=W.copy(),  # the final vectors are 2 * W, so cosines are those of W
        b=np.zeros(4),
        b_ctx=np.array([0.0, 0.0, 2.0, 0.0]),  # c is a very popular context
    )


def test_substitutes_are_ordered_by_cosine_and_skip_the_query(params):
    model = IngredientEmbeddings(params, VOCAB)
    result = model.substitutes("a", k=3)
    names = [name for name, _ in result]
    assert names == ["b", "c", "d"]
    assert result[1][1] == pytest.approx(0.0)  # a and c are orthogonal
    assert result[2][1] == pytest.approx(-1.0)  # a and d are opposite


def test_popularity_changes_the_pairings_order(params):
    model = IngredientEmbeddings(params, VOCAB)
    # Scores without popularity: b 0.9, c 0.0, d -1.0; with b~_c = 2 the score of c is 2.0
    classic = model.pairings("a", k=3, with_popularity=True)
    specific = model.pairings("a", k=3, with_popularity=False)
    classic_names = [name for name, _ in classic]
    specific_names = [name for name, _ in specific]
    assert classic_names == ["c", "b", "d"]
    assert specific_names == ["b", "c", "d"]
    assert classic[0][1] == pytest.approx(2.0)


def test_complete_sums_pair_scores_and_skips_the_recipe(params):
    model = IngredientEmbeddings(params, VOCAB)
    result = model.complete(["a", "b"], k=2)
    # w_a + w_b = (1.9, 0.1); c: 0.1 + 2 * 2.0 = 4.1; d: -1.9 + 2 * 0.0 = -1.9
    assert result[0][0] == "c"
    assert result[0][1] == pytest.approx(4.1)
    assert result[1][0] == "d"
    assert result[1][1] == pytest.approx(-1.9)

    # Without popularity only (w_a + w_b) . w~_j is left: c gets 0.1
    specific = model.complete(["a", "b"], k=2, with_popularity=False)
    assert specific[0][0] == "c"
    assert specific[0][1] == pytest.approx(0.1)


def test_recipe_vector_is_the_mean_of_final_vectors(params):
    model = IngredientEmbeddings(params, VOCAB)
    # Final vectors: v_a = (2, 0), v_c = (0, 2)
    vector = model.recipe_vector(["a", "c"])
    assert vector == pytest.approx([1.0, 1.0])


def test_unknown_ingredient_comes_with_suggestions():
    vocab = ["soy_sauce", "ginger", "garlic", "egg"]
    params = GloveParams(W=np.ones((4, 2)), W_ctx=np.ones((4, 2)), b=np.zeros(4), b_ctx=np.zeros(4))
    model = IngredientEmbeddings(params, vocab)
    with pytest.raises(UnknownIngredientError) as error:
        model.substitutes("soysauce")
    assert error.value.suggestions[0] == "soy_sauce"
    assert "did you mean" in str(error.value)


def test_save_and_load_keep_everything(params, tmp_path):
    save_model(params, VOCAB, tmp_path / "model")
    loaded = load_model(tmp_path / "model")
    assert loaded.vocab == VOCAB
    assert np.array_equal(loaded.params.W, params.W)
    assert np.array_equal(loaded.params.W_ctx, params.W_ctx)
    assert np.array_equal(loaded.params.b, params.b)
    assert np.array_equal(loaded.params.b_ctx, params.b_ctx)
