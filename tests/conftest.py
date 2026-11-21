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
