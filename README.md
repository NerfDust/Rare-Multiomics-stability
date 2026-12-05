# Rare-Multiomics-stability

*How stable are rare cell types? Run-to-run variability in single-cell multi-omics integration.*

Undergraduate thesis code (work in progress).

Integration methods for CITE-seq data (RNA + surface protein in the same cells)
are usually reported from a single run. This project re-runs each method many
times, with different random seeds and on different replicate datasets, and asks:

- How much does the preservation of each cell type change from run to run?
- How much of that change comes from the method's own randomness (the seed),
  and how much from the data (which donor or sample)?
- Are rare cell types (under 1% of cells) less stable than abundant ones?

Methods compared: **WNN** (via muon), **totalVI** (scvi-tools), **scMODAL**,
plus a naive PCA baseline and a deliberately noisy positive control.

## Status

| Step | Command | State |
|---|---|---|
| 1. prepare | `python run.py prepare --config config_smoke.yaml` | tested on simulated data |
| 2. integrate | `python run.py integrate --config config_smoke.yaml` | smoke test passes (all 5 methods, main + titration) |
| 3. evaluate | `python run.py evaluate --config config_smoke.yaml` | smoke test passes |
| 4. analyze | `python run.py analyze --config config_smoke.yaml` | smoke test passes; both control checks pass |

Nothing has been run on real data yet. `config_hao.yaml` is ready for the real
experiment; the easiest way to run it is `colab_pipeline.ipynb` on a free
Colab T4 GPU (results are saved to Google Drive, and the run resumes across
sessions).

## Example output

`examples/smoke_test/` holds the figures and summaries from the smoke test,
with an explanation of every figure. They come from **simulated** data and
very short training runs: they show what the pipeline produces and how to read
it, and are not results.

## Tests

```bash
pip install pytest
pytest -q tests      # 16 tests, under a minute
```

They check the building blocks against hand-worked answers, run the analysis
on a made-up table with a known answer, and run the whole pipeline on tiny
simulated data with the two fast control methods.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -U setuptools wheel   # older setuptools cannot build annoy
pip install scanpy mudata muon scvi-tools leidenalg igraph annoy umap-learn statsmodels pyyaml matplotlib
bash setup_scmodal.sh   # fetches scMODAL and the protein-gene table (not bundled: own licences)
```

## Layout

```
run.py                 command line entry point
config_smoke.yaml      small simulated test setup
config_hao.yaml        the real experiment: Hao et al. 2021 PBMC atlas, day 0, one dataset per donor
colab_pipeline.ipynb   runs everything on Google Colab
tests/                 pytest tests
setup_scmodal.sh       downloads scMODAL + MaxFuse protein-gene table into third_party/
stability/
  config.py            every setting, with defaults
  data.py              load a CITE-seq dataset into one standard format
  synthetic.py         simulated CITE-seq data for testing
  design.py            replicate datasets and seeds (seeds nested in replicates)
  prepare.py           step 1
  preprocess.py        shared feature selection and normalisation
  methods/             one wrapper per method (wnn, totalvi, scmodal, baselines)
  neighbors.py         every method's output -> k-nearest-neighbour table
  runner.py            step 2, resumable
  metrics.py           per-cell-type preservation scores
  evaluate.py          step 3
  stats.py             variance components and hypothesis tests
  analyze.py           step 4: runs the statistics, writes tables + summary_<design>.md
  figures.py           thesis figures (called by analyze.py)
```

## Outputs of the analyze step

Under `<work_dir>/tables/`: `summary_main.md` (plain-language summary of the
headline numbers), `variability_main.csv` (seed / dataset / total SD for every
method, cell type and metric), the method comparison and rare-vs-abundant test
tables, and `controls_main.csv` (the deterministic baseline must show zero
seed-to-seed spread and the noisy control must not; if either fails, the
pipeline is broken). Under `<work_dir>/figures/`: figures 1 to 5 plus
supplementary figures, as PNG and PDF.

Run the titration experiment after the main one:

```bash
python run.py integrate --config config_smoke.yaml --design titration
python run.py evaluate  --config config_smoke.yaml --design titration
python run.py analyze   --config config_smoke.yaml --design titration
```

## Data

The main dataset is the Hao et al. (2021) PBMC CITE-seq atlas, downloaded on
first use. Third-party code and data are not included in this repository.

## License

The code in this repository is under the MIT License (see `LICENSE`). scMODAL (GPL-3.0) and the MaxFuse protein-gene table are downloaded separately by `setup_scmodal.sh` and keep their own licences.
