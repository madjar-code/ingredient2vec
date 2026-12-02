import json
from itertools import combinations
from pathlib import Path

import yaml
from typer.testing import CliRunner

from ingredient2vec.cli import app
from ingredient2vec.config import load_config
from ingredient2vec.embeddings import load_model
from ingredient2vec.preprocess import prepare_data

METRICS = {"category_share", "cuisine_accuracy", "hit@1", "hit@5", "hit@10"}
RUN_FILES = {"params.npz", "vocab.json", "config.yaml", "run.json", "metrics_val.json"}

# Two tiny cuisines; every 3-ingredient combination of a cuisine is one recipe
CUISINES = {
    "chinese": ["soy_sauce", "ginger", "garlic", "scallion", "sesame_oil", "rice"],
    "american": ["wheat", "egg", "butter", "milk", "vanilla", "cane_molasses"],
}
REGIONS = {"chinese": "EastAsian", "american": "NorthAmerican"}
CATEGORIES = {
    "soy_sauce": "plant derivative",
    "ginger": "spice",
    "garlic": "vegetable",
    "scallion": "vegetable",
    "sesame_oil": "plant derivative",
    "rice": "cereal/crop",
    "wheat": "cereal/crop",
    "egg": "animal product",
    "butter": "dairy",
    "milk": "dairy",
    "vanilla": "spice",
    "cane_molasses": "plant derivative",
}


def test_pipeline_from_raw_files_to_metrics(tmp_path):
    config_path = write_tiny_project(tmp_path)
    prepare_tiny_data(config_path)
    run_dir = run_train(config_path)
    metrics = run_evaluate(config_path, run_dir)

    assert set(metrics) == METRICS
    file_names = {path.name for path in run_dir.iterdir()}
    assert file_names == RUN_FILES
    model = load_model(run_dir)
    assert len(model.vocab) == 12


def write_tiny_project(root: Path) -> Path:
    """Tiny raw data files and a config that points to them; returns the config path."""
    raw_dir = root / "raw"
    processed_dir = root / "processed"
    runs_dir = root / "runs"
    write_tiny_recipes(raw_dir)
    write_tiny_categories(raw_dir)

    values = {
        "data": {
            "raw_dir": raw_dir.as_posix(),
            "processed_dir": processed_dir.as_posix(),
            "min_count": 2,
            "seed": 0,
        },
        "train": {"dim": 2, "weighting": "count", "x_max": 3.0, "epochs": 5, "seed": 0},
        "runs_dir": runs_dir.as_posix(),
    }
    config_text = yaml.safe_dump(values)
    config_path = root / "config.yaml"
    config_path.write_text(config_text, encoding="utf-8")
    return config_path


def write_tiny_recipes(raw_dir: Path) -> None:
    """The three recipe files and map.txt, in the layout of the real archive."""
    recipes_dir = raw_dir / "scirep-cuisines-detail"
    recipes_dir.mkdir(parents=True)
    lines = []
    for cuisine, names in CUISINES.items():
        for recipe in combinations(names, 3):
            fields = [cuisine, *recipe]
            line = "\t".join(fields)
            lines.append(line)
    recipes_text = "\n".join(lines) + "\n"
    allr_path = recipes_dir / "allr_recipes.txt"
    allr_path.write_text(recipes_text, encoding="utf-8")
    for empty_name in ["epic_recipes.txt", "menu_recipes.txt"]:
        empty_path = recipes_dir / empty_name  # read_recipes expects all three files
        empty_path.write_text("", encoding="utf-8")

    map_lines = []
    for cuisine, region in REGIONS.items():
        map_lines.append(f"{cuisine}\t{region}")
    map_text = "\n".join(map_lines) + "\n"
    map_path = recipes_dir / "map.txt"
    map_path.write_text(map_text, encoding="utf-8")


def write_tiny_categories(raw_dir: Path) -> None:
    """ingr_comp/ingr_info.tsv: header, then id, name and category of every ingredient."""
    info_dir = raw_dir / "ingr_comp"
    info_dir.mkdir(parents=True)
    lines = ["# id\tingredient name\tcategory"]
    for ingredient_id, (name, category) in enumerate(CATEGORIES.items()):
        lines.append(f"{ingredient_id}\t{name}\t{category}")
    info_text = "\n".join(lines) + "\n"
    info_path = info_dir / "ingr_info.tsv"
    info_path.write_text(info_text, encoding="utf-8")


def prepare_tiny_data(config_path: Path) -> None:
    """The prepare step without the download: clean, split, build the vocabulary."""
    config = load_config(config_path)
    data = config.data
    prepare_data(data.raw_dir, data.processed_dir, data.min_count, data.seed)


def run_command(args: list[str]) -> str:
    """Run a CLI command in this process; fail the test with its output if it fails."""
    runner = CliRunner()
    result = runner.invoke(app, args)
    assert result.exit_code == 0, result.output
    return result.output


def run_train(config_path: Path) -> Path:
    """Run the train command; returns the new run folder."""
    run_command(["train", "--config", str(config_path)])
    config = load_config(config_path)
    run_dirs = list(config.runs_dir.iterdir())
    assert len(run_dirs) == 1  # one train command, one new run folder
    return run_dirs[0]


def run_evaluate(config_path: Path, run_dir: Path) -> dict[str, float]:
    """Run the evaluate command; returns the metrics it saved."""
    run_command(["evaluate", str(run_dir), "--config", str(config_path)])
    metrics_path = run_dir / "metrics_val.json"
    metrics_text = metrics_path.read_text(encoding="utf-8")
    return json.loads(metrics_text)
