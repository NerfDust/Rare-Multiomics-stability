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
| 2. integrate | `python run.py integrate --config config_smoke.yaml` | each method tested alone; runner not yet run |
| 3. evaluate | `python run.py evaluate --config config_smoke.yaml` | written, not yet run |
| 4. analyze | `python run.py analyze --config config_smoke.yaml` | statistics written; `analyze.py` and figures not yet written |

Nothing has been run on real data yet.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install scanpy mudata muon scvi-tools leidenalg igraph annoy umap-learn statsmodels pyyaml matplotlib
bash setup_scmodal.sh   # fetches scMODAL and the protein-gene table (not bundled: own licences)
```

## Layout

```
run.py                 command line entry point
config_smoke.yaml      small simulated test setup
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
```

## Data

The main dataset is the Hao et al. (2021) PBMC CITE-seq atlas, downloaded on
first use. Third-party code and data are not included in this repository.

## License

The code in this repository is under the MIT License (see `LICENSE`). scMODAL (GPL-3.0) and the MaxFuse protein-gene table are downloaded separately by `setup_scmodal.sh` and keep their own licences.
