"""Fusion modules: adaptive (attention + gates) fusion and the two baselines.

Every fusion module takes a list of M source tensors ``xs[m]`` of shape
(B, d_m) and an optional (B, M) bool presence mask, and returns a
``FusionOutput`` whose ``fused`` tensor has shape (B, out_dim). They all share
the same first step (equation 1 of fusion/README.md), so they differ only in
how they combine the projected sources.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor, nn

from .functional import attention_pool, full_mask, masked_softmax


class FusionOutput(NamedTuple):
    fused: Tensor  # (B, d): z, read by the task head
    weights: Tensor | None  # (B, M): source weights alpha; None for concatenation
    gates: Tensor | None  # (B, M, d): feature gates g; None when not used (rows of missing sources are unused)


class ModalityProjector(nn.Module):
    """Equation (1): h_m = r_m * LayerNorm_m(W_m x_m + b_m), stacked to (B, M, d)."""

    def __init__(self, in_dims: Sequence[int], dim: int):
        super().__init__()
        self.in_dims = tuple(int(d) for d in in_dims)
        if not self.in_dims:
            raise ValueError("need at least one source")
        self.linears = nn.ModuleList(nn.Linear(d_in, dim) for d_in in self.in_dims)
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in self.in_dims)

    def forward(self, xs: Sequence[Tensor], mask: Tensor) -> Tensor:
        h = []
        for m, (x, linear, norm) in enumerate(zip(xs, self.linears, self.norms)):
            present = mask[:, m : m + 1]  # (B, 1)
            # Zero a missing source's raw input first, so that it may hold any
            # value (even NaN) without reaching the output or the gradients.
            x = torch.where(present, x, 0.0)
            h.append(torch.where(present, norm(linear(x)), 0.0))
        return torch.stack(h, dim=1)


class _Fusion(nn.Module):
    """Input checks and the shared projection step."""

    def __init__(self, in_dims: Sequence[int], dim: int):
        super().__init__()
        self.project = ModalityProjector(in_dims, dim)
        self.n_sources = len(self.project.in_dims)
        self.out_dim = dim

    def _project(self, xs: Sequence[Tensor], mask: Tensor | None) -> tuple[Tensor, Tensor]:
        if len(xs) != self.n_sources:
            raise ValueError(f"expected {self.n_sources} sources, got {len(xs)}")
        batch = xs[0].shape[0]
        for m, (x, d) in enumerate(zip(xs, self.project.in_dims)):
            if tuple(x.shape) != (batch, d):
                raise ValueError(f"source {m}: expected shape ({batch}, {d}), got {tuple(x.shape)}")
        mask = full_mask(mask, batch, self.n_sources, xs[0].device)
        return self.project(xs, mask), mask


class AdaptiveFusion(_Fusion):
    """Attention over sources and gates over features, equations (1) to (6).

    use_attention=False: alpha is the mean over present sources.
    use_gate=False: every gate is 1.
    """

    def __init__(
        self,
        in_dims: Sequence[int],
        dim: int,
        attn_dim: int | None = None,
        tau: float = 1.0,
        use_attention: bool = True,
        use_gate: bool = True,
    ):
        super().__init__(in_dims, dim)
        if tau <= 0:
            raise ValueError(f"temperature tau must be positive, got {tau}")
        self.tau = float(tau)
        self.use_attention = use_attention
        self.use_gate = use_gate
        if use_attention:
            attn_dim = attn_dim or dim
            self.score_hidden = nn.Linear(dim, attn_dim)  # W_a, b_a
            self.score_out = nn.Linear(attn_dim, 1, bias=False)  # q
        if use_gate:
            self.gate = nn.Linear(self.n_sources * dim, self.n_sources * dim)  # W_g, b_g

    def forward(self, xs: Sequence[Tensor], mask: Tensor | None = None) -> FusionOutput:
        h, mask = self._project(xs, mask)  # (B, M, d)            eq. 1
        batch, n_sources, dim = h.shape
        if self.use_attention:
            scores = self.score_out(torch.tanh(self.score_hidden(h))).squeeze(-1)  # (B, M)   eq. 2
        else:
            scores = h.new_zeros(batch, n_sources)  # equal scores give the mean
        weights = masked_softmax(scores, mask, self.tau)  # (B, M)   eq. 3
        if self.use_gate:
            gates = torch.sigmoid(self.gate(h.reshape(batch, n_sources * dim)))  # eq. 4
            gates = gates.reshape(batch, n_sources, dim)
            values = gates * h  # (B, M, d)   eq. 5
        else:
            gates, values = None, h
        return FusionOutput(attention_pool(weights, values), weights, gates)  # (B, d)   eq. 6


class WeightedSumFusion(_Fusion):
    """Baseline, equation (7): one learned weight per source, the same for every sample."""

    def __init__(self, in_dims: Sequence[int], dim: int):
        super().__init__(in_dims, dim)
        self.logits = nn.Parameter(torch.zeros(self.n_sources))  # w; zeros = start from the mean

    def forward(self, xs: Sequence[Tensor], mask: Tensor | None = None) -> FusionOutput:
        h, mask = self._project(xs, mask)
        weights = masked_softmax(self.logits.expand(h.shape[0], -1), mask)
        return FusionOutput(attention_pool(weights, h), weights, None)


class ConcatFusion(_Fusion):
    """Baseline, equation (8): z = W_c [h_1; ...; h_M] + b_c (missing sources are zeros)."""

    def __init__(self, in_dims: Sequence[int], dim: int):
        super().__init__(in_dims, dim)
        self.mix = nn.Linear(self.n_sources * dim, dim)  # W_c, b_c

    def forward(self, xs: Sequence[Tensor], mask: Tensor | None = None) -> FusionOutput:
        h, _ = self._project(xs, mask)
        return FusionOutput(self.mix(h.flatten(1)), None, None)


FUSION_KINDS = ("adaptive", "attention", "gate", "mean", "weighted_sum", "concat")


def build_fusion(kind: str, in_dims: Sequence[int], dim: int, **kwargs) -> _Fusion:
    """Build a fusion module by name: the full model, its ablations, or a baseline."""
    if kind == "adaptive":
        return AdaptiveFusion(in_dims, dim, **kwargs)
    if kind == "attention":
        return AdaptiveFusion(in_dims, dim, use_gate=False, **kwargs)
    if kind == "gate":
        return AdaptiveFusion(in_dims, dim, use_attention=False, **kwargs)
    if kind == "mean":
        return AdaptiveFusion(in_dims, dim, use_attention=False, use_gate=False, **kwargs)
    if kind == "weighted_sum":
        return WeightedSumFusion(in_dims, dim, **kwargs)
    if kind == "concat":
        return ConcatFusion(in_dims, dim, **kwargs)
    raise ValueError(f"unknown fusion {kind!r}; choose one of {FUSION_KINDS}")


class FusionClassifier(nn.Module):
    """A fusion module followed by a classification head: logits = head(z).

    hidden=None gives a linear head, which compares fusion rules most directly
    (README section 3); an int gives one hidden GELU layer of that width.
    """

    def __init__(self, fusion: _Fusion, n_classes: int, hidden: int | None = None):
        super().__init__()
        self.fusion = fusion
        d = fusion.out_dim
        if hidden is None:
            self.head = nn.Linear(d, n_classes)
        else:
            self.head = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, n_classes))

    def forward(self, xs: Sequence[Tensor], mask: Tensor | None = None) -> tuple[Tensor, FusionOutput]:
        out = self.fusion(xs, mask)
        return self.head(out.fused), out
