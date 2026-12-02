import pytest

from ingredient2vec.data import Recipe

# Order matters: row and column i of the toy matrix belong to TOY_VOCAB[i]
TOY_VOCAB = ["soy_sauce", "ginger", "garlic", "flour", "egg", "vanilla"]

TOY_RECIPE_INGREDIENTS = [
    ["soy_sauce", "ginger", "garlic"],
    ["soy_sauce", "garlic", "egg"],
    ["soy_sauce", "ginger", "egg"],
    ["ginger", "garlic"],
    ["flour", "egg", "vanilla"],
    ["flour", "egg"],
    ["flour", "vanilla"],
    ["flour", "garlic"],
]

# The two "cuisines" of the toy example: four Asian recipes, then four baking recipes
TOY_REGIONS = ["Asian", "Asian", "Asian", "Asian", "Baking", "Baking", "Baking", "Baking"]

# Categories as in ingr_info.tsv (flour is called wheat there)
TOY_CATEGORIES = {
    "soy_sauce": "plant derivative",
    "ginger": "spice",
    "garlic": "vegetable",
    "flour": "cereal/crop",
    "egg": "animal product",
    "vanilla": "spice",
}


@pytest.fixture
def toy_vocab() -> list[str]:
    return list(TOY_VOCAB)


@pytest.fixture
def toy_recipes() -> list[Recipe]:
    recipes = []
    for names in TOY_RECIPE_INGREDIENTS:
        ingredients = tuple(sorted(names))
        recipes.append(Recipe(source="toy", cuisine="toy", region="toy", ingredients=ingredients))
    return recipes


@pytest.fixture
def toy_regional_recipes() -> list[Recipe]:
    recipes = []
    for names, region in zip(TOY_RECIPE_INGREDIENTS, TOY_REGIONS, strict=True):
        ingredients = tuple(sorted(names))
        recipes.append(Recipe(source="toy", cuisine=region, region=region, ingredients=ingredients))
    return recipes


@pytest.fixture
def toy_categories() -> dict[str, str]:
    return dict(TOY_CATEGORIES)
