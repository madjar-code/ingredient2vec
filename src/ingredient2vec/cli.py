import time
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from pydantic import ValidationError

from ingredient2vec.config import Config, load_config
from ingredient2vec.data import (
    download_dataset,
    read_ingredient_categories,
)
from ingredient2vec.embeddings import load_model, save_model
from ingredient2vec.evaluation import evaluate as evaluate_model
from ingredient2vec.preprocess import (
    load_recipes,
    load_vocab,
    prepare_data,
    save_json,
)
from ingredient2vec.runs import (
    create_run_dir,
    files_md5,
    git_commit,
    load_run_info,
    save_run_info,
)


class Split(str, Enum):
    val = "val"
    test = "test"


app = typer.Typer(
    help="Ingredient embeddings from recipes with GloVe.",
    add_completion=False,
    pretty_exceptions_show_locals=False,  # errors show the message, not every local variable
)

ConfigOption = Annotated[Path, typer.Option("--config", help="YAML file with the settings.")]
DEFAULT_CONFIG = Path("configs/default.yaml")


def read_config(path: Path) -> Config:
    try:
        return load_config(path)
    except ValidationError as error:
        message = str(error)
        raise typer.BadParameter(message, param_hint="settings") from None


@app.command()
def prepare(config_path: ConfigOption = DEFAULT_CONFIG) -> None:
    """Download the dataset, clean and split the recipes, build the vocabulary."""
    config = read_config(config_path)
    download_dataset(config.data.raw_dir)
    report = prepare_data(
        config.data.raw_dir,
        config.data.processed_dir,
        config.data.min_count,
        config.data.seed,
    )
    for key, value in report.items():
        typer.echo(f"{key:15} {value}")


@app.command()
def train(config_path: ConfigOption = DEFAULT_CONFIG) -> None:
    """Train GloVe on train.jsonl and save the model with its settings into a new run folder."""
    from ingredient2vec.experiments import train_model

    config = read_config(config_path)
    processed_dir = config.data.processed_dir
    train_path = processed_dir / "train.jsonl"
    vocab_path = processed_dir / "vocab.json"
    train_recipes = load_recipes(train_path)
    vocab = load_vocab(vocab_path)

    start = time.perf_counter()
    model, final_loss = train_model(
        train_recipes,
        vocab,
        dim=config.train.dim,
        weighting=config.train.weighting,
        x_max=config.train.x_max,
        epochs=config.train.epochs,
        seed=config.train.seed,
    )
    seconds = time.perf_counter() - start

    run_dir = create_run_dir(config.runs_dir)
    save_model(model.params, vocab, run_dir)
    now = datetime.now()
    commit = git_commit()
    data_md5 = files_md5([train_path, vocab_path])
    info = {
        "created": now.isoformat(timespec="seconds"),
        "git_commit": commit,
        "data_md5": data_md5,
        "final_loss": round(final_loss, 4),
        "train_seconds": round(seconds, 1),
    }
    save_run_info(run_dir, config, info)


@app.command()
def evaluate(
    run_dir: Annotated[Path, typer.Argument(help="Run folder written by the train command.")],
    split: Annotated[Split, typer.Option(help="Part of the data to measure on.")] = Split.val,
    config_path: ConfigOption = DEFAULT_CONFIG,
) -> None:
    """Measure a trained model on val or test and save metrics_<split>.json into its run folder."""
    config = read_config(config_path)
    processed_dir = config.data.processed_dir
    train_path = processed_dir / "train.jsonl"
    vocab_path = processed_dir / "vocab.json"

    # The model must be measured on the data it was trained with
    info = load_run_info(run_dir)
    current_md5 = files_md5([train_path, vocab_path])
    if current_md5 != info["data_md5"]:
        raise typer.BadParameter(
            f"data in {processed_dir} changed since the model was trained; "
            "run prepare with the settings of the run or train a new model",
        )

    model = load_model(run_dir)
    train_recipes = load_recipes(train_path)
    eval_path = processed_dir / f"{split.value}.jsonl"
    eval_recipes = load_recipes(eval_path)
    category_of = read_ingredient_categories(config.data.raw_dir)
    metrics = evaluate_model(model, train_recipes, eval_recipes, category_of)
    metrics_path = run_dir / f"metrics_{split.value}.json"
    save_json(metrics, metrics_path)
    for name, value in metrics.items():
        typer.echo(f"{name:17} {value:.3f}")
