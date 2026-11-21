import numpy as np
import torch
from torch import nn

from ingredient2vec.cooccurrence import nonzero_pairs
from ingredient2vec.glove_numpy import GloveParams, init_params


def embedding_from_array(array: np.ndarray, dtype: torch.dtype) -> nn.Embedding:
    """A trainable lookup table whose rows start as a copy of the array's rows."""
    weights = torch.tensor(array, dtype=dtype)
    return nn.Embedding.from_pretrained(weights, freeze=False)


def tensor_to_array(tensor: torch.Tensor) -> np.ndarray:
    """Copy a parameter tensor as a float64 numpy array, detached from autograd."""
    values = tensor.detach().numpy()
    return values.astype(np.float64)


class GloveModel(nn.Module):
    """s_ij = w_i . w~_j + b_i + b~_j for a batch of pairs."""

    def __init__(self, params: GloveParams, dtype: torch.dtype = torch.float32) -> None:
        super().__init__()
        self.W = embedding_from_array(params.W, dtype)
        self.W_ctx = embedding_from_array(params.W_ctx, dtype)
    
        # A bias is an embedding of size 1: one trainable number per ingredient
        self.b = embedding_from_array(params.b.reshape(-1, 1), dtype)
        self.b_ctx = embedding_from_array(params.b_ctx.reshape(-1, 1), dtype)

    def forward(self, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
        w_i = self.W(i)  # (batch, D)
        w_ctx_j = self.W_ctx(j)  # (batch, D)
        dot = (w_i * w_ctx_j).sum(dim=1)  # (batch,): w_i . w~_j for every pair
        b_i = self.b(i).squeeze(1)  # (batch, 1) -> (batch,)
        b_ctx_j = self.b_ctx(j).squeeze(1)
        return dot + b_i + b_ctx_j

    def to_params(self) -> GloveParams:
        """Current parameters as numpy arrays, in the same format as glove_numpy."""
        return GloveParams(
            W=tensor_to_array(self.W.weight),
            W_ctx=tensor_to_array(self.W_ctx.weight),
            b=tensor_to_array(self.b.weight).reshape(-1),
            b_ctx=tensor_to_array(self.b_ctx.weight).reshape(-1),
        )


def pairs_to_tensors(
    pairs: list[tuple[int, int, float]],
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split the list of (i, j, x) triples into 3 tensors of equal length."""
    rows = list()
    cols = list()
    values = list()
    for i, j, x in pairs:
        rows.append(i)
        cols.append(j)
        values.append(x)

    return (
        torch.tensor(rows),
        torch.tensor(cols),
        torch.tensor(values, dtype=dtype),
    )


def weight_tensor(x: torch.Tensor, x_max: float, alpha: float) -> torch.Tensor:
    """f(x) = (x / x_max) ** alpha capped at 1, for every element at once."""
    raw = (x / x_max) ** alpha
    return torch.clamp(raw, max=1.0)


def batch_loss(
    model: GloveModel,
    i: torch.Tensor,
    j: torch.Tensor,
    log_x: torch.Tensor,
    f: torch.Tensor,
) -> torch.Tensor:
    """Sum of J_ij = 0.5 * f_ij * (s_ij - log x_ij) ** 2 over the batch."""
    prediction = model(i, j)
    error = prediction - log_x
    return 0.5 * (f * error**2).sum()


def train(
    X: np.ndarray,
    dim: int,
    epochs: int,
    learning_rate: float = 0.2,
    alpha: float = 0.75,
    seed: int = 0,
    dtype: torch.dtype = torch.float,
    x_max: float = 100.0,
    log_every: int = 0,
    batch_size: int = 1024,
) -> tuple[GloveParams, list[float]]:
    pairs = nonzero_pairs(X)
    rows, cols, values = pairs_to_tensors(pairs, dtype)

    log_x = torch.log(values)
    f = weight_tensor(values, x_max, alpha)

    rng = np.random.default_rng(seed)
    params = init_params(X.shape[0], dim, rng)
    model = GloveModel(params, dtype)

    optimizer = torch.optim.Adagrad(
        model.parameters(),
        lr=learning_rate,
        initial_accumulator_value=1.0,
        eps=1e-10,
    )

    history = list()

    for epoch in range(1, epochs + 1):
        order = torch.from_numpy(rng.permutation(len(pairs)))
        for start in range(0, len(pairs), batch_size):
            batch = order[start : start + batch_size]
            loss = batch_loss(
                model,
                rows[batch],
                cols[batch],
                log_x[batch],
                f[batch]
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            epoch_loss = batch_loss(model, rows, cols, log_x, f).item()
        history.append(epoch_loss)
        if log_every > 0 and epoch % log_every == 0:
            print(f"epoch {epoch:4d}  J = {epoch_loss:.4f}")
    return model.to_params(), history
