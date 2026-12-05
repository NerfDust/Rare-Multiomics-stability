# The thesis figures: what each one shows, and what it would take to support the hypothesis

> **Read this first: these figures do not prove the hypothesis, and no figure from this run can.**
> They come from the smoke test: **simulated** CITE-seq data (8,000 made-up cells, 4 made-up donors),
> with neural networks trained for a fraction of their normal time (totalVI 40 epochs instead of
> about 400, scMODAL 150 steps instead of 10,000). Their job is to show the code works and to give a
> worked example of how to read each figure. A method that is barely trained is unstable for that reason
> alone, so the totalVI and scMODAL numbers below say nothing about the real methods.
>
> Evidence for or against the hypothesis can only come from the real run (`config_hao.yaml` in
> `colab_pipeline.ipynb`). Even then, a thesis "supports" or "fails to support" a hypothesis; it doesn't
> "prove" it. That wording matters to examiners.

## The hypothesis being tested

> Seed-to-seed variation in how well a cell type is preserved is small on average, but concentrated in
> rare cell types (under 1% of cells), where it approaches the variation between datasets.

That breaks into three checkable claims:

- **C1. Rare types vary more between seeds than abundant types**, within the same method.
- **C2. For rare types, the seed accounts for a large share of the run-to-run variation**, comparable to
  the dataset (donor) share.
- **C3. Rarity itself causes it**: making an abundant type rare on purpose makes it less stable.

A secondary question is whether methods differ in how stable they are (WNN vs totalVI vs scMODAL).

## Words used below

- **Score**: how well a cell type is kept together in one run. The headline score is *size-matched
  neighbour purity*: for 20 cells of the type, the share of each cell's 20 nearest neighbours that are
  the same type. 1 = perfectly separated, lower = mixed with other types.
- **Seed SD**: how much the score changes when only the random seed changes (same cells, same method).
  This is the method's own randomness.
- **Dataset SD**: how much it changes between donors, beyond what seeds alone explain.
- **Rare**: under 1% of cells. In the smoke test, 5 of 15 analysed types are rare.
- **Controls**: *PCA concat* has no randomness, so its seed SD must be exactly 0. *Noise control* adds
  random noise on purpose, so its seed SD must be clearly above 0. If either fails, the pipeline is
  broken. **In this run both pass**, after a bug the check caught was fixed.

---

## Figure 1: Seed SD against cell type size

![Figure 1](fig1_seed_sd_vs_abundance.png)

**What it shows.** One panel per method. Each dot is one cell type: how many cells it has per dataset
(x, log scale) against its seed SD (y). Filled dots are rare types and hollow dots are abundant ones.
The dashed line is the rarity cut-off.

**How to read it.** If C1 holds, the filled dots on the left sit higher than the hollow dots on the right,
and the cloud slopes down from left to right.

**What the smoke test shows.**
- **totalVI** slopes down as C1 predicts: median seed SD 0.093 for rare types vs 0.030 for abundant ones
  (Spearman rho = -0.55, p = 0.034; Mann-Whitney p = 0.008).
- **scMODAL** shows no slope (rare 0.051 vs abundant 0.061, p = 0.86). Its spread is high everywhere,
  which is what you'd expect from 150 training steps.
- **WNN** is almost flat at zero (rare 0.002 vs abundant 0.001, p = 0.85).

So in simulated data, C1 holds for one method out of three. That is a mixed picture, not support.

**In the thesis.** This is the main figure for C1. Report it for every method, and check that the
pattern also holds in Figure S3 (arcsine scale) and Figure S2 (the other scores). A pattern that holds
on only one scale or one score could be an artefact.

---

## Figure 2: Seed variance vs dataset variance

![Figure 2](fig2_variance_split.png)

**What it shows.** For each method, two stacked bars: rare types (R, solid) and abundant types
(A, hatched). The coloured part is the seed variance and the grey part on top is the dataset (donor)
variance. Each bar is the median over cell types.

**How to read it.** C2 predicts that the rare bar is taller than the abundant bar, and that the coloured
(seed) part of the rare bar is about as big as the grey (dataset) part, or bigger.

**What the smoke test shows.**
- **totalVI**: the rare bar is much taller, and mostly seed. The seed accounts for about 82% of the
  run-to-run variance for rare types. That is the C2 pattern, but almost certainly because the model was
  barely trained.
- **WNN**: almost all of the rare-type variation is between donors (seed share 0.5%). This is the
  opposite of C2.
- **scMODAL**: seed variance dominates for both rare and abundant types, so rarity makes no difference.

**In the thesis.** This figure links your work to the 2024 benchmark that found seeds matter *less*
than data on average. Your question is whether that is still true for rare types specifically.

---

## Figure 3: Each method against WNN, cell type by cell type

![Figure 3](fig3_method_pairs.png)

**What it shows.** Each dot is a cell type: its seed SD under WNN (x) against its seed SD under the other
method (y). Dots above the dashed diagonal mean that method is less stable than WNN for that type.

**What the smoke test shows.** Every dot sits above the line for both totalVI and scMODAL (15 of 15
types). For abundant types this is clear in the statistics (paired Wilcoxon, Holm p = 0.006). For the
5 rare types it isn't (Holm p = 0.19). With only 5 types the smallest possible p-value is 0.0625, so
the real data needs more rare types or more donors to say anything.

**In the thesis.** This answers the secondary question, whether methods differ. Remember that WNN
isn't fully deterministic: its approximate neighbour search changes about 1 in 20 neighbours between
seeds. Measure its variation instead of treating it as zero.

---

## Figure 4: How sure are we about the method differences?

![Figure 4](fig4_bootstrap.png)

**What it shows.** For rare types only, the median difference in seed SD between two methods (dot),
with a 95% interval (line). The interval comes from resampling whole donors (a cluster bootstrap).
Right of 0 means the first method is less stable. One row per pair of methods and per score.

**How to read it.** An interval that doesn't cross 0 suggests a real difference. With only 4 donors, as
here, the intervals are rough, so treat them as descriptive.

**What the smoke test shows.** On the headline score, totalVI minus WNN = 0.089 [0.069, 0.100] and
scMODAL minus WNN = 0.048 [0.038, 0.065]. On the cluster-based score (Best-cluster F1) the intervals are
much wider and some cross 0. That score is fragile: in this same run, a tiny numerical difference in the
PCA baseline made the cluster score of one rare type jump by 0.08.

---

## Figure 5: Do a cell's neighbours stay the same between seeds?

![Figure 5](fig5_overlap_vs_abundance.png)

**What it shows.** A check that needs no cell type labels at all. For each cell type, the average
overlap between a cell's 20 neighbours in one run and in another run with a different seed
(1 = identical, 0 = completely different).

**How to read it.** If rare types are less stable, their dots sit lower than the abundant ones.

**What the smoke test shows.** WNN keeps about 94% of neighbours, and totalVI and scMODAL keep under 25%.
Rare types actually have *higher* overlap than abundant ones here (scMODAL 0.23 vs 0.07). That's because
a small, tight group of cells has few candidate neighbours to swap between. So this figure argues
*against* C1 on simulated data.

**In the thesis.** This is a useful honesty check. If labels say rare types are unstable but neighbour
overlap says they aren't, the instability is about where the type's boundary falls, not about the cells
themselves moving. That distinction is worth discussing.

---

## Figure 6: Making a type rare on purpose

![Figure 6](fig6_rarity_titration.png)

**What it shows.** The titration experiment. One abundant type (B naive here) is cut down to fewer
cells, and its seed SD is measured at each level. The ringed dot on the right is the untouched data
(about 150 cells).

**How to read it.** C3 predicts the lines rise to the left: fewer cells, less stable. This figure is the
strongest test of the hypothesis, because it changes rarity while keeping everything else the same.

**What the smoke test shows.**

| Cells kept | WNN | totalVI | scMODAL |
|---|---|---|---|
| 150 (untouched) | 0.001 | 0.016 | 0.054 |
| 60 | 0.000 | 0.028 | 0.057 |
| 20 | 0.000 | 0.103 | 0.068 |

totalVI rises six-fold as the type gets rarer, scMODAL rises slightly, and WNN stays flat. This is only
2 donors and 2 seeds per level, so it is an illustration, not a result.

---

## Supplementary figures

- **S1, mean scores** (`figS1_mean_scores.png`): the average score of every type under every method,
  with the rarest types at the top. Read the SD figures next to this one. A type with a mean score near 0
  or 1 has little room to move, so a small SD there can mean "stuck", not "stable".
- **S2, the other scores** (`figS2_*`): Figure 1 redrawn for raw purity, kNN-vote F1 and best-cluster F1.
- **S3, arcsine scale** (`figS3_*`): Figure 1 after a transform that evens out the squeeze near 0 and 1.
  A conclusion that holds in both Figure 1 and S3 isn't an artefact of the score's limits.

## Bottom line

| Claim | What the smoke test shows | Can it count as evidence? |
|---|---|---|
| C1: rare types vary more between seeds | Yes for totalVI, no for WNN or scMODAL; Figure 5 points the other way | No: simulated data, undertrained models |
| C2: seed share is large for rare types | Yes for totalVI, no for WNN | No |
| C3: rarity causes instability | totalVI rises six-fold as cells are removed | No: 2 donors, 2 seeds |
| Methods differ | totalVI and scMODAL are less stable than WNN for all 15 types | No: undertrained models |

The pipeline works, the controls pass, and every figure measures what it is meant to measure. Whether
the hypothesis is supported will be decided by the Hao run. A mixed or negative result is still a
valid thesis result, as long as the method is sound.
