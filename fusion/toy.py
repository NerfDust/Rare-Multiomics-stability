"""A synthetic task where the reliability of each source varies from sample to sample.

Every sample belongs to one of C classes, and every class has a centre in a
shared latent space. Each source sees the centre through its own fixed random
linear map, plus noise. In a fraction of the samples, one source chosen at
random is corrupted: its signal is replaced by noise of the same overall scale.

This is the kind of task on which README section 3 predicts attention to help:
a rule that spots the corrupted source of each sample can ignore it, while a
rule that weights every source the same way for every sample (mean, weighted
sum, concatenation with a linear head) has to keep averaging it in.

The default has two sources, like RNA and protein. With three or more, two
clean sources usually outvote the corrupted one even under plain averaging:
after layer normalisation a pure-noise source is a random direction that barely
overlaps the class directions. In quick trials all fusion rules then scored
about the same.
"""

from collections.abc import Sequence
from typing import NamedTuple

import torch
from torch import Tensor


class ToyData(NamedTuple):
    xs: list[Tensor]  # M tensors (n, d_m)
    y: Tensor  # (n,) class labels
    corrupted: Tensor  # (n, M) bool, True where that source was corrupted; for analysis only

    def subset(self, idx: Tensor) -> "ToyData":
        return ToyData([x[idx] for x in self.xs], self.y[idx], self.corrupted[idx])


def make_corrupted_views(
    n: int,
    in_dims: Sequence[int] = (20, 15),
    n_classes: int = 10,
    latent_dim: int = 8,
    noise: float = 1.0,
    p_corrupt: float = 0.6,
    seed: int = 0,
) -> ToyData:
    """Draw n samples. Split one call into train / validation / test, so that
    every split shares the same class centres and source maps."""
    g = torch.Generator().manual_seed(seed)
    centres = torch.randn(n_classes, latent_dim, generator=g)
    maps = [torch.randn(latent_dim, d, generator=g) / latent_dim**0.5 for d in in_dims]
    y = torch.randint(n_classes, (n,), generator=g)
    xs = [centres[y] @ A + noise * torch.randn(n, d, generator=g) for A, d in zip(maps, in_dims)]

    corrupted = torch.zeros(n, len(in_dims), dtype=torch.bool)
    hit = torch.rand(n, generator=g) < p_corrupt
    which = torch.randint(len(in_dims), (n,), generator=g)
    corrupted[hit, which[hit]] = True
    for m, d in enumerate(in_dims):
        rows = corrupted[:, m]
        scale = xs[m][~rows].std()  # same overall scale as the clean rows
        xs[m][rows] = scale * torch.randn(int(rows.sum()), d, generator=g)
    return ToyData(xs, y, corrupted)
