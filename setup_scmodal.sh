#!/usr/bin/env bash
# Fetch the two things scMODAL needs that cannot be installed with pip:
#   1. the scMODAL source code, at the exact version this pipeline was tested with
#   2. the protein -> gene conversion table from MaxFuse, which the scMODAL
#      authors use for CITE-seq data
#
# Both are downloaded from their authors' GitHub repositories and are covered
# by their own licences (scMODAL: GPL-3.0; MaxFuse: Stanford academic licence),
# which is why they are not bundled with this project.
#
# Usage:  bash setup_scmodal.sh
set -euo pipefail

cd "$(dirname "$0")"
mkdir -p third_party

SCMODAL_COMMIT=7ef67e2c2494bc4b944f5de6a966ae37750ebc58

if [ ! -d third_party/scMODAL/scmodal ]; then
    git clone https://github.com/gefeiwang/scMODAL.git third_party/scMODAL
fi
git -C third_party/scMODAL checkout --quiet "$SCMODAL_COMMIT"
echo "scMODAL ready at commit $SCMODAL_COMMIT"

if [ ! -f third_party/protein_gene_conversion.csv ]; then
    curl -L --fail -o third_party/protein_gene_conversion.csv \
        https://raw.githubusercontent.com/shuxiaoc/maxfuse/main/docs/protein_gene_conversion.csv
fi
echo "Protein-gene conversion table ready: third_party/protein_gene_conversion.csv"

# scMODAL imports these two packages.
python -m pip install --quiet annoy umap-learn
echo "Done."
