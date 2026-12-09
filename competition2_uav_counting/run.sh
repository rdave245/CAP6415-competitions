#!/bin/bash
# Competition 2 - full pipeline as run for the final submission (one H100 80 GB, ~4 h).
# Run from this folder:  bash run.sh /path/to/data   (data = Kaggle CSVs + images.zip + the professor's test-set zip, unzipped)
set -e
DATA=${1:-/workspace/comp2/data}
python verify_data.py "$DATA"                                                       # must print "data verified"
python det_features.py "$DATA" --model yolo11x.pt --tag y11x                         # COCO YOLO11x, full image + 3x2 tiles
python det_features.py "$DATA" --model yolo11x.pt --tag y11x_g43 --grid 4x3          # same, 4x3 tiles
python det_features.py "$DATA" --model yolov8x-worldv2.pt --tag yw                   # open-vocabulary YOLO-World
python count_cnn.py "$DATA" --model convnext_tiny.fb_in22k --tag cnx_t               # global count network, 1024x576, 15 epochs
python count_cnn.py "$DATA" --model convnext_tiny.fb_in22k --w 1344 --h 768 --epochs 12 --head density --tag cnx_dens
python count_cnn.py "$DATA" --model convnext_small.fb_in22k --w 1344 --h 768 --epochs 12 --bs 16 --head density --tag cnx_dens_s
python stack.py "$DATA" --det y11x,y11x_g43,yw --tag final --final                   # -> submission/submission_final.csv
