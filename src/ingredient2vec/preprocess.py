import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from sklearn.model_selection import train_test_split

from ingredient2vec.data import Recipe, read_recipes


def clean_recipes(recipes: list[Recipe]) -> tuple[list[Recipe], dict[str, int]]:
    """
    Dop recipes without a region, with fewer that 2 ingredients, and exact duplicates.

    Returns the kept recipes and a report: how many recipes each rule removed.
    """
    report = {
        "input": len(recipes),
        "no_region": 0,
        "too_short": 0,
        "duplicate": 0,
    }
    seen = set()
    kept = []

    for recipe in recipes:
        if recipe.region == "":
            report["no_region"] += 1
            continue
        if len(recipe.ingredients) < 2:
            report["too_short"] += 1
            continue
        key = (recipe.region, recipe.ingredients)
        if key in seen:
            report["duplicate"] += 1
            continue
        seen.add(key)
        kept.append(recipe)
    report["kept"] = len(kept)
    return kept, report


def split_recipes(
    recipes: list[Recipe],
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 0,
) -> tuple[list[Recipe], list[Recipe], list[Recipe]]:
    """Split recipes into train/val/test, keeping region proportions in every part."""
    regions = [recipe.region for recipe in recipes]
    train_val, test = train_test_split(
        recipes,
        test_size=test_fraction,
        stratify=regions,
        random_state=seed,
    )
    # Share of val inside train+val: 0.1 / 0.9 gives 10% of the whole data
    val_share = val_fraction / (1 - test_fraction)
    train_val_regions = [recipe.region for recipe in train_val]
    train, val = train_test_split(
        train_val,
        test_size=val_share,
        stratify=train_val_regions,
        random_state=seed,
    )
    return train, val, test


def count_ingredients(recipes: list[Recipe]) -> Counter[str]:
    """In how many recipes each ingredient occurs."""
    counts = Counter()
    for recipe in recipes:
        for name in recipe.ingredients:
            counts[name] += 1
    return counts


def build_vocab(recipes: list[Recipe], min_count: int) -> list[str]:
    """Ingredients that occur in at least min_count recipes, most frequent first."""
    counts = count_ingredients(recipes)
    vocab = list()
    for name, count in counts.most_common():  # sorted from most to least frequent
        if count >= min_count:
            vocab.append(name)
    return vocab


def restrict_to_vocab(recipes: list[Recipe], vocab: list[str]) -> list[Recipe]:
    """Remove ingredients outside the vocab-ry; drop recipes left with fewer that 2."""
    known = set(vocab)
    result = list()
    for recipe in recipes:
        kept_names = []
        for name in recipe.ingredients:
            if name in known:
                kept_names.append(name)
        if len(kept_names) < 2:
            continue
        restricted = Recipe(recipe.source, recipe.cuisine, recipe.region, tuple(kept_names))
        result.append(restricted)
    return result


def save_recipes(recipes: list[Recipe], path: Path) -> None:
    """Write recipes as JSON Lines: one JSON object per line."""
    lines = list()
    for recipe in recipes:
        record = asdict(recipe)
        lines.append(json.dumps(record))
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")


def load_recipes(path: Path) -> list[Recipe]:
    """Read recipes written by save_recipes."""
    text = path.read_text(encoding="utf-8")
    recipes = list()
    for line in text.splitlines():
        record = json.loads(line)
        ingredients = tuple(record["ingredients"])
        recipe = Recipe(
            record["source"],
            record["cuisine"],
            record["region"],
            ingredients,
        )
        recipes.append(recipe)
    return recipes


def save_json(data: object, path: Path) -> None:
    """Write any JSON-serializable object as an indented, human-readable file."""
    text = json.dumps(data, indent=2)
    path.write_text(text, encoding="utf-8")


def load_vocab(path: Path) -> list[str]:
    """Read the vocabulary written by prepare_data."""
    text = path.read_text(encoding="utf-8")
    return json.loads(text)


def prepare_data(
    raw_dir: Path,
    out_dir: Path,
    min_count: int = 5,
    seed: int = 0,
) -> dict[str, int]:
    """The whole data step: read -> clean -> split -> vocabulary -> restrict -> save."""
    out_dir.mkdir(parents=True, exist_ok=True)
    recipes = read_recipes(raw_dir)
    cleaned, report = clean_recipes(recipes)
    train, val, test = split_recipes(cleaned, seed=seed)

    # The vocabulary is built on train only: val and test must stay unseen
    vocab = build_vocab(train, min_count)
    report["vocab_size"] = len(vocab)

    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        restricted = restrict_to_vocab(part, vocab)
        report[f"{name}_recipes"] = len(restricted)
        save_recipes(restricted, out_dir / f"{name}.jsonl")

    save_json(vocab, out_dir / "vocab.json")
    save_json(report, out_dir / "report.json")
    return report
