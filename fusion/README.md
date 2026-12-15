# Adaptive feature fusion with attention and gating

Coursework module: how several learned feature representations of the same
sample can be combined by trainable attention and gating, compared with plain
concatenation and a learned weighted sum.

```
fusion/
  README.md       this file: the formulation, tensor shapes, gradients
  functional.py   equations (3) and (6) as plain tensor functions
  modules.py      AdaptiveFusion, WeightedSumFusion, ConcatFusion, FusionClassifier
  toy.py          synthetic task where each sample has one unreliable source
  demo.py         python -m fusion.demo: train once, print accuracy and attention
  tests/          python -m pytest -q fusion
```

## 1. Setting

Each sample $i$ has $M$ feature sources (modalities, views, or the outputs of
$M$ encoders). Source $m$ gives a vector $x_m \in \mathbb{R}^{d_m}$; the sizes
$d_m$ may differ. In CITE-seq data, $M = 2$: RNA and surface protein.

A source can be missing for some samples. The presence mask
$r \in \{0, 1\}^M$ marks which sources are present, with at least one present
per sample.

A fusion operator $F$ turns the $M$ vectors into one vector $z \in \mathbb{R}^d$,
which a task head reads, e.g. a classifier $\hat{y} = \operatorname{softmax}(W_o z + b_o)$:

```math
z = F(x_1, \dots, x_M;\ r).
```

All fusion operators below share step 1 and the head, and differ only in how
they combine the projected sources. The comparison is therefore between fusion
rules, not between encoders.

## 2. The adaptive fusion operator

### Step 1: project every source into one shared space

```math
h_m = r_m \cdot \operatorname{LN}_m\!\left(W_m x_m + b_m\right) \in \mathbb{R}^d, \qquad W_m \in \mathbb{R}^{d \times d_m} \tag{1}
```

with layer normalisation
$\operatorname{LN}(u) = \gamma \odot \frac{u - \mu(u)}{\sqrt{\sigma^2(u) + \epsilon}} + \beta$,
where $\mu(u)$ and $\sigma^2(u)$ are the mean and (biased) variance of the $d$ entries of $u$.

Why: attention compares and averages vectors, so they must live in the same
space and be on a comparable scale. Without the normalisation, the source with
the largest norm dominates any sum whatever its weight. A missing source is set
to $h_m = 0$ (its raw input is zeroed first, so it may hold any value, NaN included).

### Step 2: score every source, per sample (attention)

A small scoring network, shared by all sources, rates each projected source
(additive attention):

```math
s_m = q^\top \tanh\!\left(W_a h_m + b_a\right), \qquad W_a \in \mathbb{R}^{d_a \times d},\ q \in \mathbb{R}^{d_a} \tag{2}
```

The scores become weights by a masked softmax with temperature $\tau > 0$:

```math
\alpha_m = \frac{r_m \exp(s_m / \tau)}{\sum_{k=1}^{M} r_k \exp(s_k / \tau)} \tag{3}
```

So $\alpha_m \ge 0$, $\sum_m \alpha_m = 1$ (a convex combination), and
$\alpha_m = 0$ exactly when source $m$ is missing. $\tau \to \infty$ gives
uniform weights; $\tau \to 0$ puts all the weight on the top-scoring source.
The weights depend on the input, so each sample can trust a different source.

The scorer looks at one source at a time. It can therefore learn to recognise
a source that looks unreliable on its own (noisy, low quality), but not one
that looks plausible and contradicts the others. That would need scores that
also see the other sources, e.g. $s_m = q^\top \tanh(W_a h_m + U_a \bar{h} + b_a)$
with $\bar{h}$ the mean of the present sources. The gates below do see all sources.

### Step 3: gate every feature (gating)

The gates look at all sources at once, through their concatenation
$c = [h_1; \dots; h_M] \in \mathbb{R}^{Md}$:

```math
[g_1; \dots; g_M] = \sigma\!\left(W_g c + b_g\right), \qquad W_g \in \mathbb{R}^{Md \times Md},\ g_m \in (0, 1)^d \tag{4}
```

```math
v_m = g_m \odot h_m \tag{5}
```

Attention and gates do different jobs. The $\alpha_m$ are one number per
source and *compete*: raising one lowers the others. The gates are one number
per feature, do not compete, and can close a feature in every source at once.
Attention answers "which source do I trust for this sample", and the gates
answer "which features of each source are useful, given what the other sources
say".

### Step 4: combine

```math
z = \sum_{m=1}^{M} \alpha_m v_m = \sum_{m=1}^{M} \alpha_m \left(g_m \odot h_m\right) \tag{6}
```

Two switches give the ablations: without attention, $\alpha_m = r_m / \sum_k r_k$
(the mean over present sources); without gates, $g_m = \mathbf{1}$. With both
off, $z$ is the plain mean of the projected sources.

## 3. Baselines

**Weighted sum.** One learned logit $w_m$ per source, the same for every sample:

```math
z = \sum_m \alpha_m h_m, \qquad \alpha_m = \frac{r_m \exp(w_m)}{\sum_k r_k \exp(w_k)} \tag{7}
```

This is equation (3) with input-independent scores $s_m = w_m$ and no gates.

**Concatenation.**

```math
z = W_c [h_1; \dots; h_M] + b_c, \qquad W_c \in \mathbb{R}^{d \times Md} \tag{8}
```

**How much each can express.** The weighted sum is a special case of
concatenation: take $W_c = [\alpha_1 I, \dots, \alpha_M I]$ and $b_c = 0$
(checked numerically in the tests). Concatenation in turn is linear in the
sources: source $m$ always passes through the same matrix, whatever the sample.
Equation (6) is not linear in the sources, because $\alpha_m$ and $g_m$ depend
on them. So with a linear head, concatenation cannot express "trust RNA for
this cell and protein for that one", and attention can. With a deep enough
nonlinear head, concatenation can in principle learn the same thing, so any
advantage of attention there is in data efficiency and robustness, not in
capacity.

This gives the hypothesis for the evaluation: attention and gating should help
most when the reliability of a source *varies from sample to sample*, and
should not beat concatenation when every source is equally reliable everywhere.
`toy.py` builds the first kind of task.

## 4. Tensor shapes and forward pass

Batch size $B$, $M$ sources, shared width $d$, scorer width $d_a$.

| Symbol | Code | Shape |
|---|---|---|
| $x_m$ | `xs[m]` | `(B, d_m)` |
| $r$ | `mask` (bool, `True` = present) | `(B, M)` |
| $h$ (eq. 1) | `h = project(xs, mask)` | `(B, M, d)` |
| $W_a h_m + b_a$ | `score_hidden(h)` | `(B, M, d_a)` |
| $s$ (eq. 2) | `scores` | `(B, M)` |
| $\alpha$ (eq. 3) | `weights = masked_softmax(scores, mask, tau)` | `(B, M)` |
| $c$ | `h.reshape(B, M * d)` | `(B, M·d)` |
| $g$ (eq. 4) | `gates` | `(B, M, d)` |
| $v$ (eq. 5) | `gates * h` | `(B, M, d)` |
| $z$ (eq. 6) | `attention_pool(weights, v)` = `einsum("bm,bmd->bd")` | `(B, d)` |

The shared layers act on the last axis, so the scorer is applied to all $B \cdot M$
source vectors in one call: `nn.Linear` maps `(B, M, d)` to `(B, M, d_a)`.

## 5. Gradients

The softmax Jacobian is $\partial \alpha_m / \partial s_k = \frac{1}{\tau}\alpha_m(\delta_{mk} - \alpha_k)$. Hence

```math
\frac{\partial z}{\partial s_k} = \sum_m v_m \frac{\partial \alpha_m}{\partial s_k} = \frac{\alpha_k}{\tau}\left(v_k - z\right), \qquad
\frac{\partial L}{\partial s_k} = \frac{\alpha_k}{\tau}\left(v_k - z\right)^\top \frac{\partial L}{\partial z} \tag{9}
```

(also checked numerically in the tests). What this says:

1. A source's score rises if moving $z$ towards that source's $v_k$ lowers the loss.
2. If all sources agree ($v_k = z$ for all $k$), the attention gets no gradient.
   Attention learns only from disagreement between sources.
3. The attention can stop learning: as one $\alpha_k \to 1$, $z \to v_k$ and every
   score gradient goes to 0. Small $\tau$ makes the weights sharper but makes this
   happen sooner.
4. A missing source has $\alpha_k = 0$, so its score and its input get exactly zero gradient.

For the gates, $\partial z / \partial g_m = \alpha_m h_m$ (elementwise) and
$\sigma' = g(1 - g)$, so a gate stuck near 0 or 1 also stops learning.

## 6. Size and cost

| Part | Parameters | Cost per sample |
|---|---|---|
| projections (eq. 1) | $\sum_m (d_m + 1)d + 2Md$ | $O(d \sum_m d_m)$ |
| attention (eq. 2) | $d_a(d + 2)$ | $O(M d\, d_a)$ |
| gates (eq. 4) | $(Md)^2 + Md$ | $O(M^2 d^2)$ |
| weighted sum (eq. 7) | $M$ | $O(Md)$ |
| concatenation (eq. 8) | $Md^2 + d$ | $O(M d^2)$ |

The gates are the costly part for many sources. A cheaper variant gates each
source from itself only, $g_m = \sigma(W_g^{(m)} h_m + b_g^{(m)})$, with
$O(M d^2)$ cost, but then cannot use the other sources as context.

## Running

```bash
pip install torch pytest
python -m pytest -q fusion     # numerical checks of every equation above
python -m fusion.demo          # train on the toy task, print accuracy and attention weights
```
