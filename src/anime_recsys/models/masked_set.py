"""Masked set transformer: BERT-style "what is missing from this profile?" model.

Same training objective as BERT4Rec (Sun et al., 2019) — hide some items, predict them
from the rest with bidirectional self-attention — but adapted to a dataset that has no
timestamps:

* no positional embeddings: the input is a *set*, the model is permutation-invariant,
  so it cannot learn artefacts of an arbitrary ordering (the v1 model did);
* every token = item embedding + rating embedding, so disliked titles (rating 1..6)
  are signal too, not dropped;
* masked tokens get the [MASK] item and the "unknown" rating — otherwise the rating
  itself would leak that the hidden item is a positive;
* each epoch sees a fresh random subset of every user's history (up to `max_len`),
  so long histories are used fully over training instead of being cut at 50 items;
* only positives are masked/predicted, loss weighted by graded relevance.

Why it is not redundant with Mult-VAE: the VAE encodes the profile as one bag through
an MLP, attention lets items condition on each other ("Monster + Death Note" vs
"Monster + Mushishi" point to different neighbours). The leave-one-source-out ablation
measures whether that matters on this data.

Inference: profile tokens + one [MASK] token -> logits over the whole catalog.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from loguru import logger
from scipy.sparse import csr_matrix
from torch import nn

N_RATING_TOKENS = 11  # 0 = unknown / masked, 1..10 = explicit score


class _SetEncoder(nn.Module):
    def __init__(self, n_items: int, d: int, heads: int, layers: int, ff: int,
                 dropout: float) -> None:
        super().__init__()
        self.n_items = n_items
        self.pad_id = n_items
        self.mask_id = n_items + 1
        self.item_emb = nn.Embedding(n_items + 2, d, padding_idx=self.pad_id)
        self.rating_emb = nn.Embedding(N_RATING_TOKENS, d)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=ff, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.out_bias = nn.Parameter(torch.zeros(n_items))
        nn.init.normal_(self.item_emb.weight, std=0.02)
        nn.init.normal_(self.rating_emb.weight, std=0.02)

    def forward(self, items: torch.Tensor, ratings: torch.Tensor) -> torch.Tensor:
        x = self.item_emb(items) + self.rating_emb(ratings)
        h = self.encoder(x, src_key_padding_mask=items.eq(self.pad_id))
        return self.norm(h)

    def logits(self, hidden: torch.Tensor) -> torch.Tensor:
        # output layer tied to the input item embeddings (as in BERT4Rec)
        return hidden @ self.item_emb.weight[: self.n_items].T + self.out_bias


class MaskedSetTransformer:
    name = "bert"

    def __init__(
        self,
        d: int = 256,
        heads: int = 4,
        layers: int = 2,
        ff: int = 1024,
        dropout: float = 0.1,
        max_len: int = 128,
        mask_prob: float = 0.2,
        positive_threshold: int = 7,
        epochs: int = 20,
        batch_size: int = 512,
        lr: float = 1e-3,
        weight_decay: float = 0.01,
        schedule: str = "onecycle",
        warmup_steps: int = 2000,
        lr_patience: int = 1,
        lr_factor: float = 0.5,
        patience: int = 4,
        min_delta: float = 1e-3,
        init_from: str | None = None,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        self.d, self.heads, self.layers, self.ff = d, heads, layers, ff
        self.dropout = dropout
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.positive_threshold = positive_threshold
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        if schedule not in ("onecycle", "plateau"):
            raise ValueError(f"unknown schedule: {schedule}")
        self.schedule = schedule
        self.warmup_steps = warmup_steps
        self.lr_patience = lr_patience
        self.lr_factor = lr_factor
        self.patience = patience
        self.min_delta = min_delta
        self.init_from = init_from
        self.seed = seed
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: _SetEncoder | None = None
        self.n_items: int | None = None
        self.history: list[dict] = []

    # ------------------------------------------------------------------ batching

    def _sample_rows(self, ratings: csr_matrix, rows: np.ndarray, rng: np.random.Generator,
                     train: bool) -> tuple[np.ndarray, np.ndarray]:
        """Pick up to max_len (or max_len - 1 at inference) items per row."""
        assert self.n_items is not None
        cap = self.max_len if train else self.max_len - 1
        items = np.full((len(rows), self.max_len), self.n_items, dtype=np.int64)
        rates = np.zeros((len(rows), self.max_len), dtype=np.int64)
        for b, r in enumerate(rows):
            s, e = ratings.indptr[r], ratings.indptr[r + 1]
            idx, val = ratings.indices[s:e], ratings.data[s:e]
            if len(idx) > cap:
                if train:
                    pick = rng.choice(len(idx), size=cap, replace=False)
                else:  # deterministic: strongest opinions first (highest, then lowest scores)
                    pick = np.argsort(-np.abs(val - 5.5), kind="stable")[:cap]
                idx, val = idx[pick], val[pick]
            items[b, : len(idx)] = idx
            rates[b, : len(idx)] = val.astype(np.int64)
        return items, rates

    def _mask(self, items: np.ndarray, rates: np.ndarray, grades: csr_matrix,
              rows: np.ndarray, rng: np.random.Generator):
        assert self.n_items is not None
        positive = rates >= self.positive_threshold
        chosen = positive & (rng.random(items.shape) < self.mask_prob)
        # guarantee at least one target per row that has positives
        no_target = ~chosen.any(axis=1) & positive.any(axis=1)
        for b in np.flatnonzero(no_target):
            chosen[b, rng.choice(np.flatnonzero(positive[b]))] = True
        target_items = items[chosen]
        row_of_target = np.repeat(np.arange(len(rows)), chosen.sum(axis=1))
        weights = np.asarray(
            grades[rows[row_of_target], target_items], dtype=np.float32
        ).ravel()
        weights = np.maximum(weights, 1.0)
        items = items.copy()
        rates = rates.copy()
        items[chosen] = self.n_items + 1
        rates[chosen] = 0
        return items, rates, chosen, target_items, weights

    # ------------------------------------------------------------------ training

    def fit(
        self,
        ratings: csr_matrix,
        grades: csr_matrix,
        val_callback: Callable[[MaskedSetTransformer], float] | None = None,
        checkpoint: str | Path | None = None,
    ) -> MaskedSetTransformer:
        """`ratings`: visible raw scores 1..10 (incl. disliked), `grades`: 0..3 relevance.

        Schedules
          onecycle  fixed budget of `epochs`, LR annealed to ~0 at the end
          plateau   linear warmup, then constant LR; LR x `lr_factor` after
                    `lr_patience` epochs without val gain, stop after `patience`
                    epochs without gain (`epochs` is then only an upper bound).
                    Needs `val_callback`. Answers "is the model trained out?"
                    instead of "what is best within N epochs?".
        The best-on-val state is kept (and written to `checkpoint` if given).

        `init_from` warm-starts from a checkpoint written by an earlier run: weights are
        loaded, the optimizer starts fresh (with warmup), the epoch counter continues,
        and the loaded state is the baseline the run must beat — so a resumed run can
        never end worse than where it started.
        """
        if self.schedule == "plateau" and val_callback is None:
            raise ValueError("plateau schedule needs a val_callback")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        n_users, self.n_items = ratings.shape
        grades = grades.tocsr()
        self.net = _SetEncoder(self.n_items, self.d, self.heads, self.layers, self.ff,
                               self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        has_pos = np.asarray((ratings >= self.positive_threshold).sum(axis=1)).ravel() > 0
        users = np.flatnonzero(has_pos)
        steps_per_epoch = int(np.ceil(len(users) / self.batch_size))
        if self.schedule == "onecycle":
            sched = torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=self.lr, total_steps=self.epochs * steps_per_epoch, pct_start=0.05
            )
        else:
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda step: min(1.0, (step + 1) / max(self.warmup_steps, 1))
            )
        stale_lr = 0
        amp = torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                             enabled=self.device.startswith("cuda"))

        best, best_state, best_epoch, first_epoch = -np.inf, None, 0, 1
        if self.init_from:
            ckpt = torch.load(self.init_from, map_location=self.device)
            self.net.load_state_dict(ckpt["state"])
            best_epoch = int(ckpt.get("epoch", 0))
            first_epoch = best_epoch + 1
            if val_callback is not None:
                best = val_callback(self)
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                self.history.append({"epoch": best_epoch, "val": best, "init_from": self.init_from})
            logger.info(f"MaskedSet warm start from {self.init_from} (epoch {best_epoch}, "
                        f"val={best:.4f})")
        for epoch in range(first_epoch, self.epochs + 1):
            self.net.train()
            order = rng.permutation(users)
            total, n_targets = 0.0, 0
            for start in range(0, len(order), self.batch_size):
                rows = order[start : start + self.batch_size]
                items, rates = self._sample_rows(ratings, rows, rng, train=True)
                items, rates, chosen, targets, w = self._mask(items, rates, grades, rows, rng)
                it = torch.from_numpy(items).to(self.device)
                rt = torch.from_numpy(rates).to(self.device)
                ch = torch.from_numpy(chosen).to(self.device)
                tg = torch.from_numpy(targets).to(self.device)
                wt = torch.from_numpy(w).to(self.device)
                with amp:
                    h = self.net(it, rt)[ch]
                    logits = self.net.logits(h).float()
                loss = (F.cross_entropy(logits, tg, reduction="none") * wt).sum() / wt.sum()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                total += float(loss) * len(tg)
                n_targets += len(tg)
            record = {"epoch": epoch, "loss": total / max(n_targets, 1),
                      "lr": opt.param_groups[0]["lr"]}
            if val_callback is not None:
                record["val"] = val_callback(self)
                if record["val"] > best + self.min_delta:
                    best, best_epoch, stale_lr = record["val"], epoch, 0
                    best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                    if checkpoint is not None:
                        torch.save({"epoch": epoch, "val": best, "state": best_state}, checkpoint)
                else:
                    stale_lr += 1
            self.history.append(record)
            logger.info(f"MaskedSet epoch {epoch}: " + ", ".join(
                f"{k}={v:.4g}" if k == "lr" else f"{k}={v:.4f}"
                for k, v in record.items() if k != "epoch"))
            if self.schedule == "plateau":
                if epoch - best_epoch >= self.patience:
                    logger.info(f"MaskedSet plateau: no val gain for {self.patience} epochs, "
                                f"best {best:.4f} at epoch {best_epoch}")
                    break
                if stale_lr >= self.lr_patience:
                    for g in opt.param_groups:
                        g["lr"] *= self.lr_factor
                    sched.base_lrs = [b * self.lr_factor for b in sched.base_lrs]
                    stale_lr = 0
        if best_state is not None:
            self.net.load_state_dict(best_state)
        return self

    # ------------------------------------------------------------------ inference

    @torch.no_grad()
    def score(self, profiles: csr_matrix, batch_size: int = 1024) -> np.ndarray:
        """`profiles` must hold raw ratings 1..10 (use SplitData.rating)."""
        assert self.net is not None and self.n_items is not None, "fit first"
        self.net.eval()
        rng = np.random.default_rng(0)
        out = []
        for start in range(0, profiles.shape[0], batch_size):
            rows = np.arange(start, min(start + batch_size, profiles.shape[0]))
            items, rates = self._sample_rows(profiles, rows, rng, train=False)
            lengths = (items != self.n_items).sum(axis=1)
            items[np.arange(len(rows)), lengths] = self.n_items + 1   # append [MASK]
            rates[np.arange(len(rows)), lengths] = 0
            it = torch.from_numpy(items).to(self.device)
            rt = torch.from_numpy(rates).to(self.device)
            h = self.net(it, rt)
            h_mask = h[torch.arange(len(rows), device=self.device),
                       torch.from_numpy(lengths).to(self.device)]
            out.append(self.net.logits(h_mask).float().cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, profiles.shape[1]), np.float32)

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
        if weights is not None and self.n_items is not None:
            self.net = _SetEncoder(self.n_items, self.d, self.heads, self.layers, self.ff,
                                   self.dropout).to(self.device)
            self.net.load_state_dict(weights)
