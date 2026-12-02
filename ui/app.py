import os
from collections.abc import Callable

import httpx2
import streamlit as st

from client import ApiClient, UnknownIngredient

API_URL = os.environ.get("I2V_API_URL", "http://127.0.0.1:8000")


@st.cache_resource
def get_client(base_url: str) -> ApiClient:
    """One client for all reruns of the script: the HTTP connection is reused."""
    return ApiClient.from_url(base_url)


def ask(call: Callable[..., dict], *args: object) -> dict | None:
    """Call the API; show a short message instead of a traceback when it fails."""
    try:
        return call(*args)
    except UnknownIngredient as error:
        hint = ", ".join(error.suggestions)
        st.warning(f"Unknown ingredient {error.name!r}. Did you mean: {hint}?")
    except httpx2.HTTPError as error:
        st.error(f"The API returned an error: {error}")
    return None


def show_results(answer: dict | None) -> None:
    """The suggestions as a table, one row per ingredient."""
    if answer is None:
        return
    st.dataframe(answer["results"], hide_index=True)


def split_names(text: str) -> list[str]:
    """Ingredients typed one per line or separated by commas."""
    unified = text.replace("\n", ",")
    names = []
    for part in unified.split(","):
        name = part.strip()
        if name:
            names.append(name)
    return names


st.set_page_config(page_title="ingredient2vec")
st.title("ingredient2vec")
st.write("Ingredient vectors trained with GloVe on 40 thousand recipes.")

api = get_client(API_URL)
try:
    health = api.health()
except httpx2.HTTPError:
    st.error(f"The API is not available at {API_URL}. Start it first.")
    st.stop()
st.caption(f"model {health['model_version']}, {health['vocab_size']} ingredients")

substitutes_tab, pairings_tab, complete_tab = st.tabs(
    ["What can replace it", "What goes with it", "What is missing"],
)

with substitutes_tab:
    name = st.text_input("Ingredient", value="basil", key="substitutes_name")
    k = st.slider("Suggestions", min_value=1, max_value=20, value=5, key="substitutes_k")
    if name.strip():
        answer = ask(api.substitutes, name, k)
        show_results(answer)
    else:
        st.info("Type an ingredient.")

with pairings_tab:
    name = st.text_input("Ingredient", value="tomato", key="pairings_name")
    k = st.slider("Suggestions", min_value=1, max_value=20, value=5, key="pairings_k")
    with_popularity = st.toggle("Prefer popular ingredients", value=True)
    if name.strip():
        answer = ask(api.pairings, name, k, with_popularity)
        show_results(answer)
    else:
        st.info("Type an ingredient.")

with complete_tab:
    text = st.text_area("Recipe: one ingredient per line", value="soy_sauce\nginger\nrice")
    k = st.slider("Suggestions", min_value=1, max_value=20, value=5, key="complete_k")
    names = split_names(text)
    if names:
        answer = ask(api.complete, names, k)
        show_results(answer)
    else:
        st.info("Type at least one ingredient.")
