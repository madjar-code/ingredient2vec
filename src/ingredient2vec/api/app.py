from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, Query, Request
from fastapi.responses import JSONResponse

from ingredient2vec.api.schemas import (
    CompleteRequest,
    HealthResponse,
    SuggestionsResponse,
    UnknownIngredientResponse,
)
from ingredient2vec.api.service import IngredientService
from ingredient2vec.api.settings import ServiceSettings
from ingredient2vec.embeddings import UnknownIngredientError

router = APIRouter()

TopK = Annotated[int, Query(ge=1, le=50, description="How many suggestions to return")]
UNKNOWN = {404: {"model": UnknownIngredientResponse, "description": "Unknown ingredient"}}


def get_service(request: Request) -> IngredientService:
    """The service loaded at startup; handlers receive it as a dependency."""
    return request.app.state.service


Service = Annotated[IngredientService, Depends(get_service)]


@router.get("/substitutes/{name}", responses=UNKNOWN)
def substitutes(name: str, service: Service, k: TopK = 10) -> SuggestionsResponse:
    """What can replace the ingredient: the closest vectors by cosine."""
    return service.substitutes(name, k)


@router.get("/pairings/{name}", responses=UNKNOWN)
def pairings(
    name: str,
    service: Service,
    k: TopK = 10,
    with_popularity: bool = True,
) -> SuggestionsResponse:
    """What goes with the ingredient; with_popularity=false gives the less obvious pairs."""
    return service.pairings(name, k, with_popularity)


@router.get("/health")
def health(service: Service) -> HealthResponse:
    """The server is up and the model is loaded: which model, from which commit."""
    vocab_size = len(service.model.vocab)
    return HealthResponse(
        status="ok",
        model_version=service.version,
        git_commit=service.git_commit,
        vocab_size=vocab_size,
    )


@router.post("/complete", responses=UNKNOWN)
def complete(body: CompleteRequest, service: Service) -> SuggestionsResponse:
    """What is missing in a recipe: candidates that go well with all its ingredients."""
    return service.complete(body.ingredients, body.k, body.with_popularity)


def unknown_ingredient_handler(
    request: Request,
    error: UnknownIngredientError,
) -> JSONResponse:
    """UnknownIngredientError -> 404 with the closest known names."""
    body = UnknownIngredientResponse(
        detail=str(error),
        unknown=error.name,
        suggestions=error.suggestions,
    )
    content = body.model_dump()
    return JSONResponse(status_code=404, content=content)


def create_app() -> FastAPI:
    """Build the application; the model is loaded once, when the server starts."""
    settings = ServiceSettings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator:
        app.state.service = IngredientService.from_run_dir(settings.model_dir)
        yield

    app = FastAPI(title="ingredient2vec", lifespan=lifespan)
    app.add_exception_handler(UnknownIngredientError, unknown_ingredient_handler)
    app.include_router(router)
    return app
