import json
import re
from pathlib import Path

from ingredient2vec.api.schemas import Suggestion, SuggestionsResponse
from ingredient2vec.embeddings import IngredientEmbeddings, load_model

SEPARATORS = re.compile(r"[\s\-]+")


def normalize_name(text: str) -> str:
    """User input -> the naming convention of the dataset: "Soy Sauce" -> "soy_sauce"."""
    stripped = text.strip()
    lowered = stripped.lower()
    return SEPARATORS.sub("_", lowered)


def check_vocabulary(vocab: list[str]) -> None:
    """Every vocabulary name must already be in normalized form, or some could never be found."""
    broken = list()
    for name in vocab:
        normalized = normalize_name(name)
        if normalized != name:
            broken.append(normalized)
    if broken:
        raise ValueError(
            f"vocabulary names do not follow the naming convention: {broken[:5]}",
        )


def to_response(
    version: str,
    query: list[str],
    pairs: list[tuple[str, float]],
) -> SuggestionsResponse:
    """Wrap (name, score) pairs from IngredientEmbeddings into the response body."""
    results = list()
    for name, score in pairs:
        rounded = round(score, 4)
        suggestion = Suggestion(name=name, score=rounded)
        results.append(suggestion)
    return SuggestionsResponse(
        model_version=version,
        query=query,
        results=results,
    )


class IngredientService:
    """The loaded model and its version."""

    def __init__(self, model: IngredientEmbeddings, version: str, git_commit: str) -> None:
        check_vocabulary(model.vocab)
        self.model = model
        self.version = version
        self.git_commit = git_commit

    @classmethod
    def from_run_dir(cls, run_dir: Path) -> "IngredientService":
        """Load the model of a run folder; its name is the model version."""
        model = load_model(run_dir)

        info_path = run_dir / "run.json"
        info_text = info_path.read_text(encoding="utf-8")
        info = json.loads(info_text)
        return cls(model, version=run_dir.name, git_commit=info["git_commit"])

    def complete(self, names: list[str], k: int, with_popularity: bool) -> SuggestionsResponse:
        query = list()
        for name in names:
            normalized = normalize_name(name)
            if normalized not in query:
                query.append(normalized)

        pairs = self.model.complete(query, k, with_popularity)
        return to_response(self.version, query, pairs)

    def substitutes(self, name: str, k: int) -> SuggestionsResponse:
        normalized = normalize_name(name)
        pairs = self.model.substitutes(normalized, k=k)
        return to_response(self.version, [normalized], pairs)

    def pairings(self, name: str, k: int, with_popularity: bool) -> SuggestionsResponse:
        normalized = normalize_name(name)
        pairs = self.model.pairings(normalized, k=k, with_popularity=with_popularity)
        return to_response(self.version, [normalized], pairs)
