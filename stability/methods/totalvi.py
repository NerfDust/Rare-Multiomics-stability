"""totalVI (Gayoso et al., Nature Methods 2021), from the scvi-tools package.

totalVI is a variational autoencoder trained on the raw RNA and protein
counts of the same cells. Each cell gets a point in a low-dimensional latent
space, and that latent space is the integrated representation.

Sources of randomness, all controlled by the seed: the initial network
weights, the split into training and validation cells, the order of the
mini-batches, and the sampling inside the model during training.
"""

import logging
import warnings

import numpy as np


def run(adata, seed, settings, context):
    import scvi
    import torch

    scvi.settings.seed = seed
    scvi.settings.verbosity = logging.WARNING
    logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    logging.getLogger("lightning.fabric").setLevel(logging.ERROR)

    # totalVI models raw counts, restricted to the highly variable genes.
    genes = adata.var["highly_variable"].to_numpy()
    work = adata[:, genes].copy()
    several_batches = work.obs["batch"].nunique() > 1

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scvi.model.TOTALVI.setup_anndata(
            work,
            protein_expression_obsm_key="protein_counts",
            batch_key="batch" if several_batches else None,
        )
        model = scvi.model.TOTALVI(work, n_latent=settings["n_latent"])
        model.train(
            max_epochs=settings["max_epochs"],
            early_stopping=settings["early_stopping"],
            batch_size=settings["batch_size"],
            enable_progress_bar=False,
        )
        latent = model.get_latent_representation()

    epochs_trained = int(len(model.history["elbo_train"]))
    final_elbo = float(np.asarray(model.history["elbo_train"]).ravel()[-1])
    device = str(model.device)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "embedding": np.asarray(latent, dtype=np.float32),
        "knn": None,
        "extra": {},
        "info": {"epochs_trained": epochs_trained, "final_train_elbo": final_elbo, "device": device},
    }
