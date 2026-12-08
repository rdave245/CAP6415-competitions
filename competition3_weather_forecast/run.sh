#!/bin/bash
# Full Competition 3 pipeline. Run from this folder:  bash run.sh /path/to/data
# (data = Kaggle CSVs + images.zip + the professor's test-set zip, all unzipped somewhere under it)
set -e
DATA=${1:-/workspace/comp3/data}
python verify_data.py "$DATA"                                     # must print "data verified - safe to train"
python gbm.py "$DATA"                                             # boosted trees, ~5 min (CPU)
python train_cnn.py "$DATA" --model convnext_tiny.fb_in22k --frames 3 --size 256 --tag cnx_t3
python train_cnn.py "$DATA" --model convnext_tiny.fb_in22k --frames 1 --size 256 --tag cnx_t1
python train_cnn.py "$DATA" --model tf_efficientnetv2_s.in21k --frames 5 --size 256 --tag effv2_t5
python train_cnn.py "$DATA" --model convnext_small.fb_in22k --frames 1 --size 256 --epochs 15 --tag cnxs_t1
python train_cnn.py "$DATA" --model convnext_tiny.fb_in22k --frames 1 --size 256 --epochs 15 --seed 7 --tag cnx_t1_s7
python ensemble.py "$DATA"                                        # compares all combinations -> results_final.md
python make_final.py "$DATA"                                      # selected final: mean of cnx_t1_s7 + cnx_t1 -> submission/submission_v3avg.csv
