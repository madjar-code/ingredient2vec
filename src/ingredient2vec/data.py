import hashlib
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

DATA_URL = "https://zenodo.org/api/records/11449658/files/flavor_network_data.zip/content"
DATA_MD5 = "2cbca1517ebe2e3d52f73dfef5f22f3c"
ARCHIVE_NAME = "flavor_network_data.zip"
RECIPES_DIR = "scirep-cuisines-detail"
RECIPE_FILES = ("allr_recipes.txt", "epic_recipes.txt", "menu_recipes.txt")


@dataclass(frozen=True)
class Recipe:
    source: str  # site the recipe came from: "allr", "epic" or "menu"
    cuisine: str  # original cuisine label, e.g. "Vietnamese"
    region: str  # one of 11 regions, or "" when the label has no region
    ingredients: tuple[str, ...]  # unique ingredient names in alphabetical order


def file_md5(path: Path) -> str:
    """Return the MD5 checksum of a file as a hex string."""
    return hashlib.md5(path.read_bytes()).hexdigest()


def download_dataset(raw_dir: Path) -> None:
    """Download the archive into raw_dir (if needed), verify it and unpack it."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    archive = raw_dir / ARCHIVE_NAME
    if not archive.exists():
        print(f"Downloading {DATA_URL}")
        urllib.request.urlretrieve(DATA_URL, archive)

    checksum = file_md5(archive)
    if checksum != DATA_MD5:
        raise ValueError(
            f"Checksum mismatch for {archive}: expected {DATA_MD5}, got {checksum}. "
            "Delete the file and run the download again.",
        )

    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            # Skip macOS service files and directory entries
            if name.startswith("__MACOSX") or name.endswith("/"):
                continue
            zf.extract(name, raw_dir)


def read_region_map(raw_dir: Path) -> dict[str, str]:
    """Read map.txt: original cuisine label -> one of 11 regions ("" if none)."""
    path = raw_dir / RECIPES_DIR / "map.txt"
    region_of = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        cuisine = parts[0]
        region = parts[1] if len(parts) > 1 else ""
        region_of[cuisine] = region
    return region_of


def read_recipes(raw_dir: Path) -> list[Recipe]:
    """Read all three recipe files into a list of Recipe objects."""
    region_of = read_region_map(raw_dir)
    recipes = list()

    for file_name in RECIPE_FILES:
        source = file_name.split("_")[0]
        lines = (raw_dir / RECIPES_DIR / file_name).read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines, start=1):
            parts = line.split("\t")
            cuisine = parts[0]
            names = parts[1:]
            if cuisine not in region_of:
                raise ValueError(f"{file_name}:{line_number}: unknown cuisine {cuisine!r}")
            if "" in names:
                raise ValueError(f"{file_name}:{line_number}: empty ingredient name")

            ingredients = tuple(sorted(set(names)))
            recipes.append(Recipe(source, cuisine, region_of[cuisine], ingredients))
    return recipes


def read_ingredient_categories(raw_dir: Path) -> dict[str, str]:
    """Read ingr_info.tsv: ingredient name -> category (e.g. "spice")."""
    path = raw_dir / "ingr_comp" / "ingr_info.tsv"
    category_of = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):  # header line
            continue
        _, name, category = line.split("\t")
        category_of[name] = category
    return category_of


def find_unknown_ingredients(recipes: list[Recipe], category_of: dict[str, str]) -> set[str]:
    """Ingredient names used in recipes but missing from the category table."""
    unknown = set()
    for recipe in recipes:
        for name in recipe.ingredients:
            if name not in category_of:
                unknown.add(name)
    return unknown
