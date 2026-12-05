"""Integration methods.

Every method is one function with the same signature:

    run(adata, seed, settings, context) -> dictionary

    adata     one dataset in the standard format (see data.py), with the
              highly variable genes marked in adata.var["highly_variable"]
    seed      the random seed for this run
    settings  this method's section of the config
    context   {"k": neighbours per cell, "links": protein-gene table or None,
               "scratch_dir": folder for temporary files}

The returned dictionary has
    "embedding"  cells x dimensions array, or None if the method has none
    "knn"        cells x k neighbour table, or None to derive it from the embedding
    "extra"      {name: array} of additional outputs worth saving
    "info"       {name: value} of small facts about the run (goes into run.json)

To add a method, write such a function in a new file and add it to METHODS.
"""

import importlib

# name -> (module, function). Modules are imported only when used, so the
# light methods work even if PyTorch is not installed.
METHODS = {
    "wnn": ("stability.methods.wnn", "run"),
    "totalvi": ("stability.methods.totalvi", "run"),
    "scmodal": ("stability.methods.scmodal", "run"),
    "pca_concat": ("stability.methods.baseline", "run_pca_concat"),
    "noise_control": ("stability.methods.baseline", "run_noise_control"),
}

# Labels used in tables and figures.
DISPLAY_NAMES = {
    "wnn": "WNN",
    "totalvi": "totalVI",
    "scmodal": "scMODAL",
    "pca_concat": "PCA concat",
    "noise_control": "Noise control",
}


def get_method(name):
    if name not in METHODS:
        raise KeyError(f"Unknown method '{name}'. Known methods: {sorted(METHODS)}")
    module_name, function_name = METHODS[name]
    return getattr(importlib.import_module(module_name), function_name)


def display_name(name):
    return DISPLAY_NAMES.get(name, name)
