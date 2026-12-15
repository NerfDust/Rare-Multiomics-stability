"""Checks of fusion/: run with  python -m pytest -q fusion

Every equation in fusion/README.md is checked against something independent
of the code under test: a hand-worked example, a slow per-sample reference
written with numpy and loops, finite differences, or the gradient formula (9).
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fusion import (  # noqa: E402
    AdaptiveFusion,
    ConcatFusion,
    WeightedSumFusion,
    attention_pool,
    build_fusion,
    masked_softmax,
)
from fusion.demo import summarise, train_toy_model  # noqa: E402

IN_DIMS = (7, 4, 9)
DIM = 6
BATCH = 5
MODULES = {
    "adaptive": lambda: AdaptiveFusion(IN_DIMS, DIM, attn_dim=5, tau=0.7),
    "weighted_sum": lambda: WeightedSumFusion(IN_DIMS, DIM),
    "concat": lambda: ConcatFusion(IN_DIMS, DIM),
}
# Some samples miss a source; every sample keeps at least one.
MASK = torch.tensor(
    [[True, True, True], [True, False, True], [False, True, True], [True, False, False], [True, True, True]]
)


def make_inputs(dtype=torch.float64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(BATCH, d, generator=g, dtype=dtype) for d in IN_DIMS]


def make_module(name, seed=0):
    torch.manual_seed(seed)
    module = MODULES[name]().double()
    # Move every parameter away from its initial value (LayerNorm starts at
    # gamma=1, beta=0, the weighted sum at w=0), so no term can hide behind a
    # special value.
    with torch.no_grad():
        for p in module.parameters():
            p.add_(0.3 * torch.randn_like(p))
    return module


# ----- equation (3): masked softmax -----------------------------------------------
def test_masked_softmax_hand_example():
    scores = torch.tensor([[0.0, math.log(2), math.log(3)]], dtype=torch.float64)
    expected = torch.tensor([[1 / 6, 2 / 6, 3 / 6]], dtype=torch.float64)
    torch.testing.assert_close(masked_softmax(scores), expected)
    # tau = 2 on doubled scores gives the same weights
    torch.testing.assert_close(masked_softmax(2 * scores, tau=2.0), expected)
    # the missing middle source drops out, the rest renormalise: 1:3
    mask = torch.tensor([[True, False, True]])
    torch.testing.assert_close(masked_softmax(scores, mask), torch.tensor([[0.25, 0.0, 0.75]], dtype=torch.float64))


def test_masked_softmax_temperature_limits():
    scores = torch.tensor([[0.3, -1.2, 2.0, 0.9]], dtype=torch.float64)
    torch.testing.assert_close(masked_softmax(scores, tau=1e8), torch.full((1, 4), 0.25, dtype=torch.float64))
    torch.testing.assert_close(masked_softmax(scores, tau=1e-3), torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64))
    with pytest.raises(ValueError):
        masked_softmax(scores, tau=0.0)


def test_masked_softmax_does_not_overflow():
    scores = torch.tensor([[1000.0, 999.0]])
    weights = masked_softmax(scores)
    assert torch.isfinite(weights).all()
    torch.testing.assert_close(weights[0, 0] / weights[0, 1], torch.tensor(math.e))


# ----- equation (6): weighted pooling ----------------------------------------------
def test_attention_pool_hand_example():
    weights = torch.tensor([[0.25, 0.75]])
    values = torch.tensor([[[1.0, 0.0], [0.0, 4.0]]])
    torch.testing.assert_close(attention_pool(weights, values), torch.tensor([[0.25, 3.0]]))


def test_attention_pool_ignores_source_order():
    g = torch.Generator().manual_seed(1)
    weights = torch.softmax(torch.randn(BATCH, 4, generator=g), dim=1)
    values = torch.randn(BATCH, 4, DIM, generator=g)
    perm = torch.tensor([2, 0, 3, 1])
    torch.testing.assert_close(attention_pool(weights[:, perm], values[:, perm]), attention_pool(weights, values))


# ----- equation (9): gradient of the output with respect to the scores -------------
def test_score_gradient_matches_formula():
    """dL/ds_k = (alpha_k / tau) (v_k - z) . dL/dz, and exactly 0 for missing sources."""
    g = torch.Generator().manual_seed(2)
    tau = 0.7
    scores = torch.randn(BATCH, 3, generator=g, dtype=torch.float64, requires_grad=True)
    values = torch.randn(BATCH, 3, DIM, generator=g, dtype=torch.float64)
    upstream = torch.randn(BATCH, DIM, generator=g, dtype=torch.float64)  # stands in for dL/dz

    weights = masked_softmax(scores, MASK, tau)
    z = attention_pool(weights, values)
    (z * upstream).sum().backward()

    w, zd = weights.detach(), z.detach()
    formula = w / tau * torch.einsum("bmd,bd->bm", values - zd[:, None, :], upstream)
    torch.testing.assert_close(scores.grad, formula)
    assert (scores.grad[~MASK] == 0).all()


# ----- shapes and basic properties of the modules ------------------------------------
@pytest.mark.parametrize("name", MODULES)
def test_output_shapes(name):
    out = make_module(name)(make_inputs(), MASK)
    assert out.fused.shape == (BATCH, DIM)
    if name == "concat":
        assert out.weights is None
    else:
        assert out.weights.shape == (BATCH, len(IN_DIMS))
    if name == "adaptive":
        assert out.gates.shape == (BATCH, len(IN_DIMS), DIM)
    else:
        assert out.gates is None


@pytest.mark.parametrize("name", ["adaptive", "weighted_sum"])
def test_weights_are_convex_and_gates_open_between_0_and_1(name):
    out = make_module(name)(make_inputs(), MASK)
    assert (out.weights >= 0).all()
    torch.testing.assert_close(out.weights.sum(dim=1), torch.ones(BATCH, dtype=torch.float64))
    assert (out.weights[~MASK] == 0).all()
    if out.gates is not None:
        assert ((out.gates > 0) & (out.gates < 1)).all()


def test_wrong_inputs_are_rejected():
    module = make_module("adaptive")
    xs = make_inputs()
    with pytest.raises(ValueError, match="expected 3 sources"):
        module(xs[:2])
    with pytest.raises(ValueError, match="source 1"):
        module([xs[0], xs[1][:, :3], xs[2]])
    with pytest.raises(ValueError, match="at least one present source"):
        module(xs, torch.tensor([[False, False, False]] + [[True] * 3] * (BATCH - 1)))
    with pytest.raises(TypeError):
        module(xs, MASK.int())


# ----- equations (1)-(6) against a slow reference -------------------------------------
def reference_adaptive_fusion(module, xs, mask):
    """Equations (1)-(6), one sample and one source at a time, in numpy."""
    P = lambda t: t.detach().numpy()  # noqa: E731
    d, tau = module.out_dim, module.tau
    fused, alphas = [], []
    for i in range(xs[0].shape[0]):
        h = []
        for m, x in enumerate(xs):  # eq. 1
            if not mask[i, m]:
                h.append(np.zeros(d))
                continue
            lin, norm = module.project.linears[m], module.project.norms[m]
            u = P(lin.weight) @ P(x[i]) + P(lin.bias)
            u = (u - u.mean()) / np.sqrt(u.var() + norm.eps) * P(norm.weight) + P(norm.bias)
            h.append(u)
        W_a, b_a, q = P(module.score_hidden.weight), P(module.score_hidden.bias), P(module.score_out.weight)[0]
        s = [q @ np.tanh(W_a @ h_m + b_a) for h_m in h]  # eq. 2
        e = [math.exp(s[m] / tau) if mask[i, m] else 0.0 for m in range(len(xs))]
        alpha = [e_m / sum(e) for e_m in e]  # eq. 3
        c = np.concatenate(h)
        g = 1 / (1 + np.exp(-(P(module.gate.weight) @ c + P(module.gate.bias))))  # eq. 4
        v = [g[m * d : (m + 1) * d] * h[m] for m in range(len(xs))]  # eq. 5
        fused.append(sum(alpha[m] * v[m] for m in range(len(xs))))  # eq. 6
        alphas.append(alpha)
    return np.stack(fused), np.array(alphas)


@pytest.mark.parametrize("mask", [None, MASK], ids=["all_present", "some_missing"])
def test_adaptive_fusion_matches_per_sample_reference(mask):
    module = make_module("adaptive")
    xs = make_inputs()
    out = module(xs, mask)
    ref_z, ref_alpha = reference_adaptive_fusion(module, xs, mask if mask is not None else torch.ones_like(MASK))
    np.testing.assert_allclose(out.fused.detach().numpy(), ref_z, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(out.weights.detach().numpy(), ref_alpha, rtol=1e-10, atol=1e-12)


# ----- gradients against finite differences -----------------------------------------
@pytest.mark.parametrize("name", MODULES)
def test_gradients_match_finite_differences(name):
    module = make_module(name)
    xs = [x.requires_grad_() for x in make_inputs()]
    assert torch.autograd.gradcheck(lambda *xs: module(list(xs), MASK).fused, tuple(xs))

    names = [n for n, _ in module.named_parameters()]
    params = tuple(p.detach().clone().requires_grad_() for _, p in module.named_parameters())
    xs = [x.detach() for x in xs]

    def fused_given_params(*ps):
        return torch.func.functional_call(module, dict(zip(names, ps)), (xs, MASK)).fused

    assert torch.autograd.gradcheck(fused_given_params, params)


# ----- missing sources -------------------------------------------------------------------
@pytest.mark.parametrize("name", MODULES)
def test_missing_source_has_no_effect(name):
    """The value stored for a missing source (even NaN) changes neither the
    output nor any gradient, and gets exactly zero gradient itself."""
    module = make_module(name)
    xs = make_inputs()
    garbage = [x.clone() for x in xs]
    for m, x in enumerate(garbage):
        x[~MASK[:, m]] = float("nan")
    xs = [x.requires_grad_() for x in xs]
    garbage = [x.requires_grad_() for x in garbage]

    torch.testing.assert_close(module(garbage, MASK).fused, module(xs, MASK).fused)

    module(garbage, MASK).fused.sum().backward()
    for m, x in enumerate(garbage):
        assert torch.isfinite(x.grad).all()
        assert (x.grad[~MASK[:, m]] == 0).all()
    for p in module.parameters():
        assert torch.isfinite(p.grad).all()


# ----- special cases named in the README -----------------------------------------------
def test_without_attention_or_gates_the_output_is_the_mean_of_present_sources():
    torch.manual_seed(0)
    module = build_fusion("mean", IN_DIMS, DIM).double()
    xs = make_inputs()
    h = module.project(xs, MASK)
    expected = h.sum(dim=1) / MASK.sum(dim=1, keepdim=True)
    torch.testing.assert_close(module(xs, MASK).fused, expected)


def test_weighted_sum_is_a_special_case_of_concatenation():
    """README section 3: W_c = [alpha_1 I, ..., alpha_M I], b_c = 0 reproduces the weighted sum."""
    wsum = make_module("weighted_sum")
    concat = ConcatFusion(IN_DIMS, DIM).double()
    concat.project.load_state_dict(wsum.project.state_dict())
    alpha = torch.softmax(wsum.logits.detach(), dim=0)
    with torch.no_grad():
        concat.mix.weight.copy_(torch.cat([a * torch.eye(DIM, dtype=torch.float64) for a in alpha], dim=1))
        concat.mix.bias.zero_()
    xs = make_inputs()
    torch.testing.assert_close(concat(xs).fused, wsum(xs).fused)


def test_parameter_counts_match_the_readme_table():
    """README section 6."""
    M, d, d_a = len(IN_DIMS), DIM, 5
    projections = sum((d_m + 1) * d for d_m in IN_DIMS) + 2 * M * d
    attention = d_a * (d + 2)
    gates = (M * d) ** 2 + M * d

    def count(module):
        return sum(p.numel() for p in module.parameters())

    assert count(AdaptiveFusion(IN_DIMS, DIM, attn_dim=d_a)) == projections + attention + gates
    assert count(AdaptiveFusion(IN_DIMS, DIM, attn_dim=d_a, use_gate=False)) == projections + attention
    assert count(WeightedSumFusion(IN_DIMS, DIM)) == projections + M
    assert count(ConcatFusion(IN_DIMS, DIM)) == projections + M * d * d + d


def test_build_fusion_switches():
    for kind, attention, gate in [("adaptive", True, True), ("attention", True, False), ("gate", False, True), ("mean", False, False)]:
        module = build_fusion(kind, IN_DIMS, DIM)
        assert (module.use_attention, module.use_gate) == (attention, gate)
    with pytest.raises(ValueError, match="unknown fusion"):
        build_fusion("sum", IN_DIMS, DIM)


# ----- it learns ---------------------------------------------------------------------
def test_attention_learns_to_ignore_the_corrupted_source():
    """On the toy task (two sources), a trained model fits the data and puts
    clearly less than half the weight on the corrupted source of each sample.

    Over seeds 0-9 the weight ranged 0.21-0.30 and accuracy 0.82-0.88, so the
    thresholds leave a margin rather than depending on one lucky seed.
    """
    model, train, val = train_toy_model("adaptive", seed=0)
    before = summarise(train_toy_model("adaptive", steps=0, seed=0)[0], val)
    after = summarise(model, val)
    assert after["loss"] < 0.5 * before["loss"]
    assert after["accuracy"] > 0.7  # chance is 0.1
    assert after["weight_on_corrupted"] < 0.35  # 0.5 if the weights ignored corruption
