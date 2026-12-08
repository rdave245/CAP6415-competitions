#!/bin/bash
# Full Competition 1 pipeline. Run from this folder:  bash run.sh /path/to/data
# (data = Kaggle competition files + the Dec 7 test-set zip, unzipped anywhere under one folder)
set -e
DATA=${1:-/workspace/data}
python verify_data.py "$DATA"     # must end with "data verified - safe to train"
python run_all.py "$DATA"         # GPU: extract + cache features (cache/), fit heads, NNLS ensemble -> submission.csv
python final.py "$DATA"           # CPU: compare ensembles -> submission_final.csv + results_final.md
mkdir -p submission && cp submission_final.csv submission/submission_final.csv
