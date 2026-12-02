from pathlib import Path

import pytest

from ingredient2vec.config import load_config
from ingredient2vec.data import read_ingredient_categories
from ingredient2vec.evaluation import evaluate
from ingredient2vec.experiments import train_model
from ingredient2vec.preprocess import load_recipes, load_vocab

ROOT = Path(__file__).parents[1]

THRESHOLDS = {"hit@10": 0.52, "cuisine_accuracy": 0.52, "category_share": 0.26}


@pytest.mark.slow
@pytest.mark.parametrize("metric", list(THRESHOLDS))
def test_default_model_passes_the_quality_gate(default_metrics, metric):
    value = default_metrics[metric]
    threshold = THRESHOLDS[metric]
    assert value >= threshold, f"{metric} = {value:.3f} is below the gate {threshold}"


@pytest.fixture(scope="module")
def default_metrics() -> dict[str, float]:
    """Train a model with configs/default.yaml once for the module and evaluate it on val."""
    config_path = ROOT / "configs" / "default.yaml"
    config = load_config(config_path)
    processed_dir = ROOT / config.data.processed_dir
    train_path = processed_dir / "train.jsonl"
    if not train_path.exists():
        pytest.skip("no prepared data: run `uv run ingredient2vec prepare` first")

    train_recipes = load_recipes(train_path)
    val_path = processed_dir / "val.jsonl"
    val_recipes = load_recipes(val_path)
    vocab_path = processed_dir / "vocab.json"
    vocab = load_vocab(vocab_path)
    raw_dir = ROOT / config.data.raw_dir
    category_of = read_ingredient_categories(raw_dir)

    model, _ = train_model(
        train_recipes,
        vocab,
        dim=config.train.dim,
        weighting=config.train.weighting,
        x_max=config.train.x_max,
        epochs=config.train.epochs,
        seed=config.train.seed,
    )
    return evaluate(model, train_recipes, val_recipes, category_of)
