"""The fusion equations as plain tensor functions, with no parameters.

Equation numbers refer to fusion/README.md. Keeping these apart from the
nn.Modules lets the tests check each equation on small hand-picked inputs.
"""

import torch
from torch import Tensor


def full_mask(mask: Tensor | None, batch: int, n_sources: int, device: torch.device) -> Tensor:
    """Return a checked (B, M) presence mask; all True when ``mask`` is None.

    Raises if the mask has the wrong dtype or shape, or if a sample has no
    source at all (its attention weights would be 0 / 0).
    """
    if mask is None:
        return torch.ones(batch, n_sources, dtype=torch.bool, device=device)
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be a bool tensor, got {mask.dtype}")
    if tuple(mask.shape) != (batch, n_sources):
        raise ValueError(f"mask must have shape ({batch}, {n_sources}), got {tuple(mask.shape)}")
    if not bool(mask.any(dim=1).all()):
        raise ValueError("every sample needs at least one present source; a mask row is all False")
    return mask


def masked_softmax(scores: Tensor, mask: Tensor | None = None, tau: float = 1.0) -> Tensor:
    """Equation (3): alpha_m = r_m exp(s_m / tau) / sum_k r_k exp(s_k / tau).

    scores: (B, M). mask: (B, M) bool, True where the source is present.
    Returns (B, M): every row is non-negative, sums to 1, and is exactly 0
    where the mask is False. Missing sources also get exactly zero gradient.
    """
    if tau <= 0:
        raise ValueError(f"temperature tau must be positive, got {tau}")
    logits = scores / tau
    if mask is not None:
        logits = logits.masked_fill(~mask, float("-inf"))
    # torch.softmax subtracts the row maximum first, so large scores do not overflow.
    return torch.softmax(logits, dim=-1)


def attention_pool(weights: Tensor, values: Tensor) -> Tensor:
    """Equation (6): z = sum_m alpha_m v_m.

    weights: (B, M). values: (B, M, d). Returns (B, d).
    """
    if weights.dim() != 2 or values.dim() != 3 or weights.shape != values.shape[:2]:
        raise ValueError(
            f"expected weights (B, M) and values (B, M, d), got {tuple(weights.shape)} and {tuple(values.shape)}"
        )
    return torch.einsum("bm,bmd->bd", weights, values)
