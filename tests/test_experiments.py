import numpy as np

from ingredient2vec.experiments import run_experiment, train_model

SETTINGS = {"dim": 2, "x_max": 3.0, "epochs": 20}


def test_train_model_returns_vectors_of_the_requested_size(toy_regional_recipes, toy_vocab):
    model, loss = train_model(toy_regional_recipes, toy_vocab, **SETTINGS)
    assert model.vocab == toy_vocab
    assert model.vectors.shape == (6, 2)
    assert np.isfinite(loss) and loss > 0


def test_run_experiment_records_settings_and_metrics(
    toy_regional_recipes,
    toy_vocab,
    toy_categories,
):
    result = run_experiment(
        toy_regional_recipes,
        toy_regional_recipes,
        toy_vocab,
        toy_categories,
        seed=3,
        **SETTINGS,
    )
    assert result["dim"] == 2
    assert result["weighting"] == "count"
    assert result["seed"] == 3
    for metric in ["loss", "category_share", "cuisine_accuracy", "hit@1", "hit@5", "hit@10"]:
        assert metric in result


def test_run_experiment_is_reproducible(toy_regional_recipes, toy_vocab, toy_categories):
    first = run_experiment(
        toy_regional_recipes,
        toy_regional_recipes,
        toy_vocab,
        toy_categories,
        **SETTINGS,
    )
    second = run_experiment(
        toy_regional_recipes,
        toy_regional_recipes,
        toy_vocab,
        toy_categories,
        **SETTINGS,
    )
    assert first == second
