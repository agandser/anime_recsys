"""Mult-VAE (Liang et al., "Variational Autoencoders for Collaborative Filtering", WWW 2018).

The profile is a bag of items. The encoder compresses it into a Gaussian latent taste
vector, the decoder turns that vector into a multinomial distribution over the whole
catalog. Why it complements EASE / ALS:

* nonlinear (tanh MLP) where EASE is linear item-item and ALS is a dot product;
* multinomial likelihood puts probability mass competition between items directly into
  the loss, which matches top-K ranking better than per-item regression;
* fold-in is a single forward pass, so it works for anonymous profiles out of the box.

Training: input dropout 0.5, KL weight annealed linearly to `beta_max` (0.2 in the paper),
best epoch picked by a validation callback.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.sparse import csr_matrix
from torch import nn


def _to_dense(batch: csr_matrix, device: str) -> torch.Tensor:
    coo = batch.tocoo()
    idx = torch.from_numpy(np.vstack([coo.row, coo.col]).astype(np.int64))
    val = torch.from_numpy(coo.data.astype(np.float32))
    return torch.sparse_coo_tensor(idx, val, batch.shape).to(device).to_dense()


class _VAE(nn.Module):
    def __init__(self, n_items: int, hidden: int, latent: int, dropout: float) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.enc = nn.Linear(n_items, hidden)
        self.enc_out = nn.Linear(hidden, 2 * latent)
        self.dec = nn.Linear(latent, hidden)
        self.dec_out = nn.Linear(hidden, n_items)
        self.latent = latent

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = F.normalize(x, dim=1)
        h = self.drop(h)
        h = torch.tanh(self.enc(h))
        stats = self.enc_out(h)
        mu, logvar = stats[:, : self.latent], stats[:, self.latent :]
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        logits = self.dec_out(torch.tanh(self.dec(z)))
        return logits, mu, logvar


class MultiVAE:
    name = "multivae"

    def __init__(
        self,
        hidden: int = 600,
        latent: int = 200,
        dropout: float = 0.5,
        beta_max: float = 0.2,
        anneal_steps: int = 20000,
        epochs: int = 30,
        batch_size: int = 1024,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.hidden = hidden
        self.latent = latent
        self.dropout = dropout
        self.beta_max = beta_max
        self.anneal_steps = anneal_steps
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _VAE | None = None
        self.history: list[dict] = []

    def fit(
        self,
        train: csr_matrix,
        val_callback: Callable[[MultiVAE], float] | None = None,
    ) -> MultiVAE:
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_users, n_items = train.shape
        self.net = _VAE(n_items, self.hidden, self.latent, self.dropout).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        step, best, best_state = 0, -np.inf, None
        for epoch in range(1, self.epochs + 1):
            self.net.train()
            order = rng.permutation(n_users)
            total = 0.0
            for start in range(0, n_users, self.batch_size):
                x = _to_dense(train[order[start : start + self.batch_size]], self.device)
                logits, mu, logvar = self.net(x)
                nll = -(F.log_softmax(logits, dim=1) * x).sum(dim=1).mean()
                kl = -0.5 * torch.mean(torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1))
                beta = min(self.beta_max, self.beta_max * step / max(self.anneal_steps, 1))
                loss = nll + beta * kl
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                total += float(loss) * x.shape[0]
                step += 1
            record = {"epoch": epoch, "loss": total / n_users, "beta": beta}
            if val_callback is not None:
                record["val"] = val_callback(self)
                if record["val"] > best:
                    best = record["val"]
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            self.history.append(record)
            logger.info(f"MultiVAE epoch {epoch}: " + ", ".join(
                f"{k}={v:.4f}" for k, v in record.items() if k != "epoch"))
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def score(self, profiles: csr_matrix, batch_size: int = 4096) -> np.ndarray:
        assert self.net is not None, "fit first"
        self.net.eval()
        out = []
        for start in range(0, profiles.shape[0], batch_size):
            x = _to_dense(profiles[start : start + batch_size], self.device)
            logits, _, _ = self.net(x)
            out.append(logits.float().cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, profiles.shape[1]), np.float32)

    # pickling: keep weights on CPU so artifacts load without a GPU
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        if self.net is not None:
            state["net"] = {k: v.cpu() for k, v in self.net.state_dict().items()}
        return state

    def __setstate__(self, state: dict) -> None:
        weights = state.pop("net")
        self.__dict__.update(state)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = None
        if weights is not None:
            n_items = weights["enc.weight"].shape[1]
            self.net = _VAE(n_items, self.hidden, self.latent, self.dropout).to(self.device)
            self.net.load_state_dict(weights)
