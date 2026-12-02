from pydantic import BaseModel, Field


class Suggestion(BaseModel):
    name: str
    score: float


class SuggestionsResponse(BaseModel):
    model_version: str  # which model gave the answer: the name of its run folder
    query: list[str]  # the ingredients of the request after normalization
    results: list[Suggestion]


class CompleteRequest(BaseModel):
    ingredients: list[str] = Field(min_length=1, max_length=40)
    k: int = Field(default=10, ge=1, le=50)
    with_popularity: bool = False


class HealthResponse(BaseModel):
    status: str
    model_version: str
    git_commit: str
    vocab_size: int


class UnknownIngredientResponse(BaseModel):
    detail: str
    unknown: str
    suggestions: list[str]
