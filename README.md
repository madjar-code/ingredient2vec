# ingredient2vec

Ingredient embeddings learned from 50 thousand recipes with GloVe, served
through a FastAPI service and a Streamlit demo.

The model answers three questions a cook actually asks:

- **What can replace it?** `lemon_juice` → lemon, lemon peel, white wine, parsley
- **What goes with it?** `vanilla` → egg, wheat, milk, cocoa, cinnamon
- **What is missing?** `soy_sauce, ginger, rice` → garlic, sesame oil, scallion

The whole path is covered: a reproducible data pipeline, a GloVe
implementation in numpy and PyTorch, evaluation against baselines, a
command-line pipeline with versioned runs, tests with a quality gate in CI,
an HTTP API, a demo page and Docker images.

## How it works

**Data.** Each recipe is a set of ingredients with a cuisine region (11
regions, from North American to East Asian). After cleaning, 50,097
recipes remain:

| step | recipes |
|---|---|
| source dataset | 57,691 |
| dropped: no region | 1,193 |
| dropped: fewer than 2 ingredients | 354 |
| dropped: duplicates | 6,047 |
| **kept** | **50,097** |
| train / validation / test | 40,077 / 5,010 / 5,010 |

The vocabulary keeps the 343 ingredients that occur at least 5 times in the
training part.

**Co-occurrence matrix.** A recipe is a bag of ingredients with no order,
so the context of an ingredient is the whole recipe: `X[i, j]` is the number
of training recipes that contain both `i` and `j`.

**GloVe.** Every ingredient gets a vector `w_i`, a context vector `w̃_i` and
two biases. Training fits `w_i · w̃_j + b_i + b̃_j ≈ log X[i, j]` by weighted
least squares, where the weight `f(X) = min(1, (X / x_max)^0.75)` keeps rare
pairs from dominating. The working version is written in PyTorch (mini-batches,
AdaGrad, 25 dimensions, 200 epochs, about 20 seconds on a CPU). A plain numpy
version with hand-derived gradients is the reference: tests check that the
PyTorch gradients match it and that both give the same parameters with a
batch size of one. Serving needs only numpy.

**Three queries.**

| question | score | meaning |
|---|---|---|
| what can replace `x` | cosine between `w_x + w̃_x` and `w_j + w̃_j` | similar company: ingredients that appear with the same neighbours |
| what goes with `x` | `w_x · w̃_j + b̃_j` | the model's estimate of how often `j` appears with `x` (`log X` up to a constant) |
| what is missing in a recipe `S` | sum of the pairing scores over `S` | candidates that go well with all ingredients at once |

The bias `b̃_j` measures how popular `j` is. With it, onion and garlic top
almost every list; without it (`with_popularity=false`), the pairs specific
to the ingredient come up.

## Results

Validation part, 5,010 recipes. Each metric is compared with a simple
baseline and with vectors built without training (PPMI matrix reduced by
SVD).

| check | baseline | PPMI + SVD | GloVe |
|---|---|---|---|
| hit@10 of recipe completion | 0.386 (most popular first) | 0.431 | **0.530** |
| nearest neighbours of the same category, k = 10 | 0.099 (random) | 0.313 | 0.295 |
| cuisine from the recipe vector, balanced accuracy | 0.091 (most frequent), 0.561 (bag of ingredients) | 0.521 | 0.544 |

- **hit@10:** every ingredient of every recipe is hidden in turn, and the
  model ranks all ingredients outside the rest of the recipe; the metric is
  the share of cases where the hidden one is in the top 10.
- **Same category:** the share of the 10 nearest neighbours that belong to
  the same food category (herb, dairy, meat, ...) as the query ingredient.
- **Cuisine:** a logistic regression predicts the region of a recipe from
  the mean of its ingredient vectors.

GloVe beats the popularity baseline in completion by 14 points and guesses
the cuisine six times better than the majority class. A logistic regression
on the raw 343-dimensional bag of ingredients is still slightly better at
cuisine: 25 dimensions lose a little information.

The vector size was chosen by experiment with a rule fixed in advance. Over
three seeds, 50 dimensions gave only +0.005 hit@10 over 25, less than the
seed-to-seed spread of the larger model (0.013), and lowered the
same-category share by 0.017. The smaller model stayed: half the
parameters for the same quality.

**Known limitations.**

- The cosine does not separate "can replace" from "is always next to": real
  substitutes (beef → pork, butter → lard) share the list with constant
  companions (beef → onion, garlic). True substitutes rarely appear in the
  same recipe, companions often do; the model does not use that difference
  yet.
- Recipe completion leans towards popular ingredients: frequent ones are
  recovered most of the time, rare ones almost never.

## Quick start

Requirements: Python 3.12 and [uv](https://docs.astral.sh/uv/). Docker is
optional.

```bash
uv sync                                  # all dependency groups; PyTorch comes as a CPU build
uv run ingredient2vec prepare            # download the dataset (< 1 MB), clean, split, build the vocabulary
uv run ingredient2vec train              # train and save the model into a new runs/<timestamp>/ folder
uv run ingredient2vec evaluate runs/<timestamp>                # metrics on validation
uv run ingredient2vec evaluate runs/<timestamp> --split test   # the final check on test
```

`prepare` checks the MD5 of the downloaded archive, so everyone trains on the
same data. Data, models and runs are not committed: they are produced by
these commands.

### Runs

Every `train` writes a new folder, and nothing overwrites an old one:

```
runs/2026-11-23_14-58-36/
├── params.npz          # W, W̃, b, b̃
├── vocab.json          # row number -> ingredient
├── config.yaml         # the exact settings of this run
├── run.json            # time, git commit, MD5 of the training data, final loss, training time
└── metrics_val.json    # written by evaluate
```

The folder name is the model version: the API returns it in every answer.

### Configuration

Settings live in `configs/default.yaml`:

```yaml
data:
  raw_dir: data/raw
  processed_dir: data/processed
  min_count: 5
  seed: 0
train:
  dim: 25
  weighting: count        # or inverse_length: each recipe adds the same total weight
  x_max: 100.0
  epochs: 200
  seed: 0
runs_dir: runs
```

Use another file with `--config path/to/file.yaml`, or override a single
value with an environment variable: `I2V_TRAIN__DIM=50 uv run ingredient2vec
train`. Unknown keys and invalid values are rejected before any work starts.

## API

```bash
I2V_MODEL_DIR=runs/<timestamp> uv run uvicorn ingredient2vec.api.app:create_app --factory
```

In PowerShell: `$env:I2V_MODEL_DIR = "runs/<timestamp>"`, then the same
`uv run` command. There is no default model on purpose: the model to serve is
always chosen explicitly. Interactive documentation is at
http://127.0.0.1:8000/docs.

| method | path | parameters |
|---|---|---|
| GET | `/substitutes/{name}` | `k` (1–50, default 10) |
| GET | `/pairings/{name}` | `k`, `with_popularity` (default `true`) |
| POST | `/complete` | JSON body: `ingredients` (1–40 names), `k`, `with_popularity` (default `false`) |
| GET | `/health` | model version, git commit, vocabulary size |

Names are normalized the way the dataset spells them, so `Soy Sauce` finds
`soy_sauce`:

```bash
curl "http://127.0.0.1:8000/substitutes/Soy%20Sauce?k=3"
```

```json
{
  "model_version": "2026-11-23_14-58-36",
  "query": ["soy_sauce"],
  "results": [
    {"name": "sesame_oil", "score": 0.8599},
    {"name": "scallion", "score": 0.8089},
    {"name": "peanut_oil", "score": 0.792}
  ]
}
```

An unknown ingredient gives a 404 with the closest known names:

```json
{
  "detail": "unknown ingredient 'soysauce'; did you mean: soy_sauce?",
  "unknown": "soysauce",
  "suggestions": ["soy_sauce"]
}
```

The model is loaded once at startup, before the server accepts requests.

## Demo

With the API running:

```bash
uv run streamlit run ui/app.py
```

The page opens at http://localhost:8501 with one tab per question. It talks
to the model only through the API (`I2V_API_URL`, default
`http://127.0.0.1:8000`) and shows the version of the model that answers.

## Docker

Both images are built from one `Dockerfile`; the trained model is baked into
the API image:

```bash
MODEL_RUN=<timestamp> docker compose up --build
```

In PowerShell: `$env:MODEL_RUN = "<timestamp>"`, then `docker compose up
--build`. The API is at http://localhost:8000 and the demo at
http://localhost:8501.

- Multi-stage builds with uv from the lock file; the final images contain
  only the virtual environment and the code, not uv or the build cache.
- PyTorch is not in the API image: answers are computed with numpy.
- Containers run as a non-root user.
- The API image has a health check, and the demo starts only after the API
  reports healthy.

## Development

```bash
uv run pytest                 # fast tests
uv run pytest -m slow         # quality gate: trains on the full data, needs `prepare` first
uv run ruff check
uv run ruff format
```

The quality gate retrains the model with the default settings and fails if
a metric drops below its threshold: hit@10 ≥ 0.52, cuisine balanced accuracy
≥ 0.52, same-category share ≥ 0.26. CI on GitHub Actions runs ruff and the
fast tests on every push, then the quality gate on the real data.

Dependencies are split by role, so each environment installs only what it
needs:

| group | packages | used by |
|---|---|---|
| (main) | numpy, fastapi, uvicorn, pydantic-settings | the API |
| `train` | torch, scikit-learn, pyyaml, typer | training, evaluation, the CLI |
| `ui` | streamlit, httpx2 | the demo |
| `dev` | pytest, ruff, matplotlib, ipykernel, httpx2 | tests, notebooks |

`uv sync` installs everything; `uv sync --no-default-groups` installs only
what the API needs.

## Project layout

```
ingredient2vec/
├── configs/default.yaml        settings of data preparation and training
├── src/ingredient2vec/
│   ├── data.py                 download and read the dataset
│   ├── preprocess.py           cleaning, split, vocabulary
│   ├── cooccurrence.py         co-occurrence matrix
│   ├── glove_numpy.py          GloVe in numpy: the reference
│   ├── glove_torch.py          GloVe in PyTorch: the working version
│   ├── embeddings.py           the three queries over trained vectors
│   ├── evaluation.py           metrics and baselines
│   ├── experiments.py          training several settings and seeds
│   ├── config.py, runs.py      settings and run folders
│   ├── cli.py                  prepare | train | evaluate
│   └── api/                    FastAPI service
├── ui/                         Streamlit demo and its API client
├── tests/
├── notebooks/                  research drafts: data, GloVe, queries, evaluation, experiments
├── Dockerfile, compose.yaml
└── pyproject.toml, uv.lock
```

## Data

Ahn Y.-Y., Ahnert S. E., Bagrow J. P., Barabási A.-L. Flavor network and the
principles of food pairing. Scientific Reports 1, 196 (2011).
Dataset: Zenodo, record 11449658, license CC BY 4.0.
