# Competition 2 - Object Detection from UAV Perspective (CAP6415)

Count **vehicles** (car + truck + bus) and **people** (pedestrian + person riding/sitting) in drone images.
Metric: MAE over both columns (lower is better).

| | |
|---|---|
| Student / Kaggle username | Rutvikkumar Dave / `rutvikkumardave` |
| Final submission (selected on Kaggle) | [`submission/submission_final.csv`](submission/submission_final.csv) - 669 rows, all predicted |
| Public leaderboard | **5.14 - rank 3** (Dec 8, 2026; one submission) |
| Cross-validation MAE (5 folds of whole videos, 6,471 images) | **5.506** (vehicles 5.444, people 5.568); median baseline 14.85 |
| Details | [`results_final.md`](results_final.md), [`logs/`](logs/) |
| **Report (PDF)** | [`report/Competition2_Report_Rutvikkumar_Dave.pdf`](report/Competition2_Report_Rutvikkumar_Dave.pdf) |

## Data
| | |
|---|---|
| Training | 6,471 images with image-level counts only (`training.csv`); vehicles mean 25 (max 332), people mean 16 (max 888) |
| Test | 669 images: 548 released with the training images + **121 released on Dec 8, 6 PM** (scrambled file names, no video id) |
| Sizes | 480x360 up to 2000x1500 (11 different sizes) |

`verify_data.py` checks every listed image before training; with the final test set it reports 669/669 test images.

**Data use.** The images come from the public VisDrone2019-DET dataset (same file names). We used **only the competition data**
(images and the counts in `training.csv`) and public, general-purpose pretrained weights. VisDrone's original box annotations
were **not** used, so the detector never saw drone-specific box labels. Test images were used only to produce predictions; no
test labels, no hand labelling.

Note on the labels: dense crowds are often not counted individually in the source annotations, so the "true" count can be
lower than what is visible. The models therefore learn the dataset's counting conventions from `training.csv` instead of
simply counting every detection.

## Validation
5 folds of **whole video sequences** (the first field of the file name; 208 videos), balanced by image count (1,294-1,295 images and 41-42 videos per fold). Frames of one video never
appear on both sides of a split; a random split would leak near-identical frames. All models and all combinations use the same
folds, so their out-of-fold (OOF) predictions are directly comparable.

## Approach at a glance
```mermaid
flowchart LR
    A["7,140 drone images<br/>(6,471 train + 669 test)"] --> B["verify_data.py<br/>check every image"]
    B --> C["det_features.py x 3<br/>YOLO11x 3x2 + 4x3 tiles, YOLO-World<br/>418 zero-shot count features"]
    B --> D["count_cnn.py x 3<br/>ConvNeXt global + 2 density networks<br/>5 video folds each"]
    C --> E["stack.py<br/>14 candidates on the same folds<br/>LightGBM, CatBoost, residual, blends"]
    D --> E
    E --> F["per-column blend<br/>submission_final.csv<br/>(refuses to write if any test image is missing)"]
```

## How complex is this solution
| | |
|---|---|
| Detectors | YOLO11x (3x2 and 4x3 tiles) and YOLO-World (3x2): 27 detector passes per image, ~193,000 passes over 7,140 images |
| Detector features | 418 per image (counts at 9 confidence levels, confidence sums, box sizes; full image and tiles) |
| Networks | 3 configurations x 5 folds = **15 networks** (ConvNeXt-Tiny ~28 M parameters: global + density; ConvNeXt-Small ~50 M: density); one more high-resolution global network stopped after its first fold |
| Training | **195 network epochs** (~1.0 million training images seen at 1024x576 or 1344x768) |
| Second level | 14 candidates; 50 LightGBM + 10 CatBoost models (2 columns x 5 folds per variant); per-column pair/weight search inside the folds |
| Validation | 5 leakage-free folds of whole videos; all models and combinations on the same folds |
| Compute | 1x NVIDIA H100 SXM 80 GB; 189 min of network training according to the logs, plus the three detector passes |
| Reproducibility | fixed seeds, all logs, detector features and network predictions saved; byte-identical rebuild of the final CSV |

## Pipeline
| Step | Script | What it does |
|---|---|---|
| 1 | `det_features.py --tag y11x` | **YOLO11x (COCO-pretrained)** on the full image (1536 px) + a 3x2 grid of overlapping tiles (each enlarged to 1024 px), merged with class-wise NMS. Per image: counts of person / bicycle / car / motorcycle / bus / truck at 9 confidence levels, confidence sums, median box size. |
| 2 | `det_features.py --tag y11x_g43 --grid 4x3` | same with 12 smaller tiles (for tiny objects) |
| 3 | `det_features.py --model yolov8x-worldv2.pt --tag yw` | **YOLO-World** (open-vocabulary, prompted with "car", "truck", "bus", "van", "person", "pedestrian", ...) as a second, different detector |
| 4 | `count_cnn.py --tag cnx_t` | **ConvNeXt-Tiny** (ImageNet-22k) regressing the two counts from the whole image (1024x576), L1 loss on log(1+count) + raw count; 15 epochs |
| 5 | `count_cnn.py --head density --tag cnx_dens` | **density-map counting**: ConvNeXt-Tiny at 1344x768 predicts a non-negative count for each 32x32 patch (42x24 grid); the image count is the sum. Trained only with the image-level counts (weak supervision); 12 epochs |
| 6 | `count_cnn.py --head density --tag cnx_dens_s` | same with **ConvNeXt-Small** |
| 7 | `stack.py --final` | combines everything (below); refuses to write the final file unless all 669 test images have real predictions |

Network training: AdamW (lr 2e-4, weight decay 0.05), warm-up + cosine schedule, bf16, gradient clipping, exponential moving
average of the weights (0.998), flips as augmentation, 4-way flip test-time augmentation; all images held in GPU memory.
The EMA weights of every fold are saved, so new test images are predicted without retraining (`--predict_only`).

**Combination (`stack.py`).** Candidates, all scored on the same video folds: detector count x factor (`det_cal`), each network,
LightGBM (L1 objective) on the 418 detector features, LightGBM / CatBoost on detector features + network predictions, a
log-target LightGBM, a residual model on top of the best network, a video-context model (predictions for the other images of
the same video), and a per-column blend of the best candidates with weights chosen inside the folds (`blend_opt`), plus an
isotonic-calibrated version. The lowest OOF MAE is used. Test images without a video id (the 121 released images) get the best
candidate that does not use video context - the final pick does not use it anyway.

## Results (out-of-fold MAE, mean of vehicles and people)
| Candidate | MAE | Vehicles | People |
|---|---|---|---|
| median baseline | 14.852 | 16.46 | 13.24 |
| YOLO11x count x factor | 8.524 | 10.435 | 6.612 |
| ConvNeXt-Tiny global count (1024 px) | 6.183 | 6.053 | 6.314 |
| LightGBM on 3 detectors | 6.152 | 6.401 | 5.903 |
| ConvNeXt-Tiny density (1344 px) | 5.769 | 5.650 | 5.887 |
| ConvNeXt-Small density (1344 px) | 5.727 | 5.511 | 5.943 |
| CatBoost on detectors + networks | 5.693 | 5.679 | 5.708 |
| LightGBM on detectors + networks | 5.549 | 5.543 | 5.555 |
| **Final: per-column blend** | **5.506** | **5.444** | **5.568** |

Final blend: vehicles = 0.70 x (ConvNeXt-Small density + LightGBM residual correction) + 0.30 x LightGBM;
people = 0.80 x LightGBM + 0.20 x CatBoost.

**How it developed** (each step validated before it was kept):

| Version | Added | CV MAE |
|---|---|---|
| v1 | YOLO11x full image + 3x2 tiles, ConvNeXt-Tiny global, LightGBM | 5.873 |
| v2 | + YOLO11x 4x3 tiles | 5.848 |
| v3 | + YOLO-World | 5.696 |
| v4 | + density network, per-column blending | 5.535 |
| final | + ConvNeXt-Small density, residual and CatBoost candidates | **5.506** |

**What did not help:** a higher-resolution *global* ConvNeXt at 1344x768 (first fold: vehicles 6.89 / people 8.06 vs. density 6.54 / 8.10 - it was stopped in
favour of the density head; `logs/cnn_hr.log`); video-context features (5.600 vs. 5.549); a log-target combiner (5.755);
isotonic calibration (5.879). An error audit of an intermediate (v4-stage) blend (`analysis/`) shows the remaining error is concentrated in crowded images: the
worst 10% of images cause 38% of the error, and images with 75+ objects are systematically under-counted.

## Reproduce
```bash
pip install -r requirements.txt            # exact versions used: requirements-lock.txt
bash run.sh /path/to/data                  # full pipeline on one H100 80 GB (networks: 189 min in the logs, plus 3 detector passes)
```
Quick check without retraining: the detector results (`cache/det_*.npz`) and the networks' out-of-fold + test predictions
(`preds/*.npz`) are included, so
```bash
python stack.py /path/to/data --det y11x,y11x_g43,yw --tag final --final
```
rebuilds `submission/submission_final.csv` on a CPU in a few minutes (it needs the Kaggle CSVs; the images are only needed to
confirm that all test images exist). This was checked on the training pod: the rebuilt file is byte-identical to the submitted one
(MD5 `d489353a5e4fc06d7db659926eb9ffe8`). Seeds are fixed (42); GPU non-determinism can change the last decimals of a full retraining.

| File | Purpose |
|---|---|
| `common2.py` | data loading, video folds, image cache |
| `verify_data.py`, `det_features.py`, `count_cnn.py`, `stack.py` | the pipeline steps above |
| `run.sh` | runs everything in order |
| `preds/`, `cache/` | saved network predictions and detector features |
| `submission/submission_final.csv` | final submission; `submission/previous_versions/` = v1-v4 (548 real predictions + placeholder rows for the 121 images released later; never submitted) |
| `results_final.md`, `logs/` | final comparison and every training / detection / stacking log |
| `analysis/` | error audit (`audit_uav_v4.py`, output and the 10% worst images) |

Hardware: RunPod, 1x NVIDIA H100 SXM 80 GB.

## Pretrained models
`yolo11x.pt` (Ultralytics, COCO), `yolov8x-worldv2.pt` (Ultralytics YOLO-World), `convnext_tiny.fb_in22k`,
`convnext_small.fb_in22k` (timm, ImageNet-22k). All public, general-purpose weights; none trained on VisDrone.

## Use of AI
The competition rules (Kaggle "Rules" tab) state: *"Any use of AI needs to be disclosed."*
Disclosure: code, analysis and documentation were developed with the help of AI assistants
(Claude by Anthropic; the error-audit script in `analysis/` was drafted with another AI assistant and reviewed before use).
All experiments were run, and all results checked, by the student.
