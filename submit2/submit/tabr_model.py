"""A deployment-friendly adaptation of the official TabR model.

The E -> R -> P architecture and retrieval equations follow
Yandex Research's official TabR implementation:
https://github.com/yandex-research/tabular-dl-tabr

The input layer is algebraically equivalent to applying one-hot encoding to
categorical features and then a linear layer, but it is implemented with
embedding lookups to avoid materializing a large dense one-hot matrix.
"""

from __future__ import annotations

import math
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class OneHotLinear(nn.Module):
    """Linear([numeric, one_hot(categorical)]) without dense one-hot tensors."""

    def __init__(
        self, n_num_features: int, cat_cardinalities: Iterable[int], d_out: int
    ) -> None:
        super().__init__()
        self.n_num_features = n_num_features
        self.cat_cardinalities = list(cat_cardinalities)
        self.num_weight = nn.Parameter(torch.empty(d_out, n_num_features))
        self.cat_weights = nn.ParameterList(
            [nn.Parameter(torch.empty(cardinality, d_out)) for cardinality in self.cat_cardinalities]
        )
        self.bias = nn.Parameter(torch.empty(d_out))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        d_in = self.n_num_features + sum(self.cat_cardinalities)
        bound = 1.0 / math.sqrt(max(d_in, 1))
        nn.init.uniform_(self.num_weight, -bound, bound)
        for weight in self.cat_weights:
            nn.init.uniform_(weight, -bound, bound)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_num: Tensor, x_cat: Tensor) -> Tensor:
        x = F.linear(x_num, self.num_weight, self.bias)
        for column, weight in enumerate(self.cat_weights):
            x = x + F.embedding(x_cat[:, column], weight)
        return x


class TabRModel(nn.Module):
    """Binary-classification TabR using the official key-only L2 retrieval."""

    def __init__(
        self,
        *,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_main: int = 96,
        d_multiplier: float = 2.0,
        encoder_n_blocks: int = 0,
        predictor_n_blocks: int = 1,
        context_dropout: float = 0.1,
        dropout0: float = 0.25,
        dropout1: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_main = d_main
        self.input = OneHotLinear(n_num_features, cat_cardinalities, d_main)
        d_block = int(d_main * d_multiplier)

        def make_block(prenorm: bool) -> nn.Sequential:
            return nn.Sequential(
                *([nn.LayerNorm(d_main)] if prenorm else []),
                nn.Linear(d_main, d_block),
                nn.ReLU(),
                nn.Dropout(dropout0),
                nn.Linear(d_block, d_main),
                nn.Dropout(dropout1),
            )

        self.encoder_blocks = nn.ModuleList(
            [make_block(i > 0) for i in range(encoder_n_blocks)]
        )
        self.key = nn.Linear(d_main, d_main)
        self.label_encoder = nn.Embedding(2, d_main)
        self.T = nn.Sequential(
            nn.Linear(d_main, d_block),
            nn.ReLU(),
            nn.Dropout(dropout0),
            nn.Linear(d_block, d_main, bias=False),
        )
        self.context_dropout = nn.Dropout(context_dropout)
        self.predictor_blocks = nn.ModuleList(
            [make_block(True) for _ in range(predictor_n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(d_main), nn.ReLU(), nn.Linear(d_main, 1)
        )
        nn.init.uniform_(self.label_encoder.weight, -1.0, 1.0)

    def encode(self, x_num: Tensor, x_cat: Tensor) -> tuple[Tensor, Tensor]:
        x = self.input(x_num, x_cat)
        for block in self.encoder_blocks:
            x = x + block(x)
        return x, self.key(x)

    @staticmethod
    def _similarities(query_k: Tensor, context_k: Tensor) -> Tensor:
        return (
            -query_k.square().sum(-1, keepdim=True)
            + 2.0
            * (query_k[:, None, :] * context_k).sum(-1)
            - context_k.square().sum(-1)
        )

    def predict_from_context(
        self,
        x: Tensor,
        query_k: Tensor,
        context_k: Tensor,
        context_y: Tensor,
    ) -> Tensor:
        similarities = self._similarities(query_k, context_k)
        probs = self.context_dropout(F.softmax(similarities.float(), dim=-1)).to(x.dtype)
        context_y_emb = self.label_encoder(context_y.long())
        values = context_y_emb + self.T(query_k[:, None] - context_k)
        x = x + (probs[..., None] * values).sum(1)
        for block in self.predictor_blocks:
            x = x + block(x)
        return self.head(x).squeeze(-1)

    def forward_train(
        self,
        query_num: Tensor,
        query_cat: Tensor,
        query_idx: Tensor,
        candidate_num: Tensor,
        candidate_cat: Tensor,
        candidate_y: Tensor,
        candidate_idx: Tensor,
        context_size: int,
    ) -> Tensor:
        x, query_k = self.encode(query_num, query_cat)
        _, candidate_k = self.encode(candidate_num, candidate_cat)

        # Retrieval itself is discrete. Gradients flow through the selected keys
        # and the TabR value module, exactly as in the official implementation.
        with torch.no_grad():
            similarities = (
                -query_k.float().square().sum(-1, keepdim=True)
                + 2.0 * query_k.float() @ candidate_k.float().T
                - candidate_k.float().square().sum(-1)[None]
            )
            similarities.masked_fill_(
                query_idx[:, None] == candidate_idx[None], -torch.inf
            )
            context_idx = similarities.topk(context_size, dim=1).indices

        selected_k = candidate_k[context_idx]
        selected_y = candidate_y[context_idx]
        return self.predict_from_context(x, query_k, selected_k, selected_y)

