from ingredient2vec import glove_torch
from ingredient2vec.cooccurrence import build_cooccurrence
from ingredient2vec.data import Recipe
from ingredient2vec.embeddings import IngredientEmbeddings
from ingredient2vec.evaluation import evaluate


def train_model(
    train_recipes: list[Recipe],
    vocab: list[str],
    dim: int = 25,
    weighting: str = "count",
    x_max: float = 100.0,
    epochs: int = 200,
    seed: int = 0,
) -> tuple[IngredientEmbeddings, float]:
    """Build X from train, train GloVe on it; the model and the final loss J."""
    X = build_cooccurrence(train_recipes, vocab, weighting=weighting)
    params, history = glove_torch.train(X, dim=dim, epochs=epochs, x_max=x_max, seed=seed)
    model = IngredientEmbeddings(params, vocab)
    final_loss = history[-1]
    return model, final_loss


def run_experiment(
    train_recipes: list[Recipe],
    eval_recipes: list[Recipe],
    vocab: list[str],
    category_of: dict[str, str],
    dim: int = 25,
    weighting: str = "count",
    x_max: float = 100.0,
    epochs: int = 200,
    seed: int = 0,
) -> dict[str, float | int | str]:
    model, final_loss = train_model(
        train_recipes,
        vocab,
        dim,
        weighting,
        x_max,
        epochs,
        seed,
    )
    result = {
        "dim": dim,
        "weighting": weighting,
        "x_max": x_max,
        "seed": seed,
        "loss": final_loss,
    }
    metrics = evaluate(
        model,
        train_recipes,
        eval_recipes,
        category_of,
    )
    result.update(metrics)
    return result
