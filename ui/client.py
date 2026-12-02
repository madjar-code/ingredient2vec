import httpx2


class UnknownIngredient(Exception):
    """The API does not know an ingredient; carries the names it suggests instead."""

    def __init__(self, name: str, suggestions: list[str]) -> None:
        self.name = name
        self.suggestions = suggestions
        super().__init__(f"unknown ingredient {name!r}")


class ApiClient:
    def __init__(self, http: httpx2.Client) -> None:
        self.http = http

    @classmethod
    def from_url(cls, base_url: str) -> "ApiClient":
        http = httpx2.Client(base_url=base_url, timeout=0.5)
        return cls(http)

    def substitutes(self, name: str, k: int) -> dict:
        response = self.http.get(f"/substitutes/{name}", params={"k": k})
        return self.answer(response)

    def pairings(self, name: str, k: int, with_popularity: bool) -> dict:
        params = {"k": k, "with_popularity": with_popularity}
        response = self.http.get(f"/pairings/{name}", params=params)
        return self.answer(response)

    def complete(self, names: list[str], k: int) -> dict:
        body = {"ingredients": names, "k": k}
        response = self.http.post("/complete", json=body)
        return self.answer(response)

    def health(self) -> dict:
        response = self.http.get("/health")
        response.raise_for_status()
        return response.json()

    def answer(self, response: httpx2.Response) -> dict:
        """The body of a successful answer; 404 becomes UnknownIngredient, other errors raise."""
        if response.status_code == 404:
            body = response.json()
            # Only the 404 of an unknown ingredient has "unknown"; a path without a route does not
            if "unknown" in body:
                raise UnknownIngredient(body["unknown"], body["suggestions"])
        response.raise_for_status()
        return response.json()
