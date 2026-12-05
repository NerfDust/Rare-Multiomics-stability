"""Run-to-run stability of rare cell type preservation in single-cell
multi-omics integration.

Read the modules in this order to follow the pipeline:

    config.py      every setting, with its default value
    data.py        load a CITE-seq dataset and put it in one standard format
    design.py      which datasets and which seeds each method is run on
    preprocess.py  feature selection and normalisation shared by all methods
    methods/       one small wrapper per integration method
    neighbors.py   turn any method's output into k-nearest-neighbour lists
    metrics.py     score how well each cell type is preserved in one run
    runner.py      run every (method, dataset, seed) and save the result
    evaluate.py    score every finished run -> one tidy table
    stats.py       variance components and hypothesis tests
    figures.py     thesis figures
"""

__version__ = "0.1.0"
