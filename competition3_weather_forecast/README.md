# Competition 3 - Weather Forecast from Satellite Images (CAP6415)

Estimate the rain amount (rainfall rate x coverage) of a region from its GOES satellite tile.
Metric: RMSE (lower is better).

| | |
|---|---|
| Student / Kaggle username | Rutvikkumar Dave / `rutvikkumardave` |
| Final submission (selected on Kaggle) | [`submission/submission_v3avg.csv`](submission/submission_v3avg.csv) - 10,993 rows |
| Public leaderboard | **0.18 - rank 1 of 13** (Dec 7, 2026; v2 and v3avg both 0.18) |
| Cross-validation RMSE (5 week-based folds, 40,000 tiles) | **0.4661** (constant-mean baseline: 1.0922) |
| Details | [`results_final.md`](results_final.md) |

The CV RMSE is higher than the leaderboard RMSE because the training year contains the heaviest
storms (rain amounts up to 48); the summer test period is calmer (the all-0.01 sample file scores
0.52 on the leaderboard but 1.10 on the training data).

## Data
| | |
|---|---|
| Training | 40,000 tiles, 256x256 grayscale PNG, ~3,000 GOES scenes, Sept 1 2025 - June 19 2026 |
| Test | 10,000 tiles from June 20 - Aug 31 2026 (same tile positions) + 993 tiles from 48 scenes with scrambled names at positions not seen in training (professor's test set, released Dec 7) |
| Target | `rain_amount` = `rainfall_rate_mm_h` x `rain_coverage_pct` (checked: identical up to rounding) |
| Distribution | 49% zeros; long tail (99th percentile 3.1, max 48) - RMSE is dominated by the few heavy-rain tiles |

`verify_data.py` checks that every image named in `train.csv` / `test.csv` exists and opens, and
must print `data verified - safe to train` before any training.

Scene ids follow GOES naming (`YYYYDDDHHMMSSs`), so each tile has a timestamp. Frames of the same
tile position are 20 min - 3 h apart, and a tile's rain amount correlates 0.89 with the same tile in
the previous frame. This motivated the "neighbouring frames" inputs and features below.

## Validation
5 folds made of whole calendar weeks, dealt round-robin (week mod 5) so every fold covers all
seasons. Tiles of the same day are never on both sides of a split - a random split would leak
(neighbouring frames are near-duplicates) and give far too optimistic scores. Every model uses the
same folds, so out-of-fold (OOF) predictions can be compared and combined honestly.

## Models
| Script | Model | Input | OOF RMSE |
|---|---|---|---|
| `gbm.py` | LightGBM, squared error | ~330 hand-made statistics per tile (percentiles, share of very dark/bright pixels, texture, change vs. neighbouring frames, whole-scene statistics) | 0.7435 |
| `gbm.py` | LightGBM, Tweedie (zero-inflated target) | same | 0.7649 |
| `train_cnn.py` | ConvNeXt-Tiny (ImageNet-22k, timm) | tile only | **0.4747** |
| `train_cnn.py` | ConvNeXt-Tiny (ImageNet-22k) | tile + previous + next frame (3 channels) | 0.5130 |
| `train_cnn.py` | EfficientNetV2-S (ImageNet-21k) | 5 frames | 0.6056 |
| `train_cnn.py` | ConvNeXt-Small (ImageNet-22k), 15 epochs | tile only | 0.4894 |
| `train_cnn.py` | ConvNeXt-Tiny, seed 7, 15 epochs | tile only | **0.4661** (p x amount head) |

CNN training (`train_cnn.py`): all images are held in GPU memory; augmentation (flips, 90-degree
rotations) runs on the GPU. Five outputs are trained jointly - rain yes/no (BCE), log(1+amount),
amount, and the two extra training columns log(1+rate) and log(1+coverage) as auxiliary targets.
AdamW (lr 2e-4 backbone, 1e-3 head, weight decay 0.05), half-epoch warm-up + cosine decay, bf16,
gradient clipping, exponential moving average of the weights (decay 0.998), 12 epochs, batch 96,
8x test-time augmentation. Multi-frame models hide the neighbouring frames for 20% of training tiles
so they also work on the scrambled test scenes, which have no timestamps.

Findings: feeding neighbouring frames into the network did **not** help (single frame 0.475 vs.
3 frames 0.513 vs. 5 frames 0.606); the larger ConvNeXt-Small was not better than Tiny (0.489 vs. 0.475);
15 epochs were slightly better than 12 (0.466 vs. 0.475). Training loss keeps falling after ~8 epochs while
validation RMSE flattens, so longer training would mainly overfit.

## Final combination (`ensemble.py`)
Candidates, all scored on the same week folds: best single model (raw and linearly calibrated),
non-negative linear blend, LightGBM stacker with neighbour-frame and scene context, plain averages
of the best models, and blending with the same tile's prediction in neighbouring frames. Fitted
combinations were unstable because a handful of storm tiles dominate the squared error
(LightGBM stacker 0.5412, NNLS blend 0.4871 with all 7 models). Out-of-fold RMSE of the candidates:

| Candidate | OOF RMSE |
|---|---|
| A best single, linearly calibrated | 0.4689 |
| B non-negative linear blend | 0.4871 |
| C LightGBM stacker (with neighbour-frame and scene context) | 0.5412 |
| D average of B and C | 0.4996 |
| E best single model, raw (cnx_t1_s7) | 0.4661 |
| **F plain average of cnx_t1_s7 and cnx_t1 (final, "v3avg")** | **0.4661** |
| G E blended with neighbouring-frame predictions | 0.4668 |

E and F tie on cross-validation; F was chosen because averaging two independently trained networks is
more robust on unseen data (it is also closer to the proven v2: largest prediction 37.2 vs. 42.9).
`make_final.py` rebuilds this file (`submission/submission_v3avg.csv`) from the saved predictions in `preds/`.

| Kaggle submission | CV RMSE | Public LB |
|---|---|---|
| v2: cnx_t1 alone | 0.4747 | 0.18 |
| **v3avg: mean of cnx_t1_s7 and cnx_t1 (selected as final)** | **0.4661** | **0.18** |

## Submission history
The final file is **`submission/submission_v3avg.csv`** (the only file directly in `submission/`; same name as the
submission selected on Kaggle). Earlier versions are kept in `submission/previous_versions/` to show how the
solution developed:

| File | What it is | CV RMSE | Kaggle public |
|---|---|---|---|
| `previous_versions/submission_v1.csv` | first full run (5 models), best single model with a linear calibration | 0.4854 | not submitted |
| `previous_versions/submission_v2.csv` | ConvNeXt-Tiny single frame (`cnx_t1`), raw output | 0.4747 | 0.18 (rank 1) |
| `previous_versions/submission_v3.csv` | second ConvNeXt-Tiny alone (`cnx_t1_s7`, seed 7, 15 epochs) | 0.4661 | not submitted |
| **`submission_v3avg.csv`** | **average of `cnx_t1_s7` and `cnx_t1` - final, selected on Kaggle for the private leaderboard** | **0.4661** | **0.18 (rank 1)** |

`results_v1.md` and `results_v3.md` are the comparison tables of the first run (5 models) and of the full run
(7 models); `results_final.md` is `results_v3.md` plus the note on the final selection.

## Test-set check (scrambled scenes)
The 993 professor-released tiles get much higher predictions than the normal test tiles (mean 1.57
vs. 0.06). Checked before submitting: their brightness distribution matches the normal test images
(mean 187 vs. 191, no blank or saturated areas), and all five models - including the boosted trees,
which work on completely different inputs - agree that these scenes are rainy. Predictions were kept.

## Pretrained models and data use
Public ImageNet weights via `timm`: `convnext_tiny.fb_in22k`, `convnext_small.fb_in22k`,
`tf_efficientnetv2_s.in21k`. All models were trained only on the 40,000 provided training tiles; test
images were used only to produce predictions (the multi-frame models also read the neighbouring test
frames as input - images only, never labels; the final submission uses single-frame models only).
No test labels, hand labelling or external data.

## Use of AI
As required by the competition rules: code, analysis and documentation were developed with the help of
Claude (Anthropic), an AI assistant. All experiments were run, and all results checked, by the student.

## Reproduce
Data (not stored in this repo), all unzipped anywhere under one folder:
the Kaggle CSVs from the competition's Data tab
(<https://www.kaggle.com/competitions/cap6415-competition-weather-forecast-from-satellite-imager/data>),
`images.zip` (training + dated test images) and the professor's `WeatherForecastFromSatelliteImages-testset.zip`
(the 993 scrambled-name test tiles), both linked on that page. `verify_data.py` checks that all 50,993 images are found.
```bash
pip install -r requirements.txt          # exact versions used: requirements-lock.txt
bash run.sh /path/to/data                # verify -> trees -> 5 CNNs -> ensemble -> final CSV
```
Quick check without a GPU: `python make_final.py /path/to/data` rebuilds the final CSV from the saved
predictions in `preds/` in a few seconds and prints the out-of-fold RMSE (0.4661); the result was checked to be
byte-identical to the file selected on Kaggle.

| File | Purpose |
|---|---|
| `common.py` | data loading, GOES timestamps, week-based folds, neighbouring frames, image cache |
| `verify_data.py` | data check before training |
| `gbm.py` | hand-made features + LightGBM (squared error, Tweedie) |
| `train_cnn.py` | CNN training with 5-fold out-of-fold and test predictions |
| `ensemble.py` | compares all combinations on the same folds -> `results_final.md` (also writes its own pick to `submission/submission_final.csv`, not used) |
| `make_final.py` | builds the selected final CSV `submission/submission_v3avg.csv` from `preds/` |
| `run.sh` | runs everything in order |
| `preds/` | saved out-of-fold + test predictions of all 7 models |
| `results_final.md`, `results_v1.md`, `results_v3.md` | final comparison; first run (5 models); full run (7 models) |
| `run.log`, `extra.log` | training logs: every epoch and fold of all models |
| `requirements.txt`, `requirements-lock.txt` | packages; exact versions used on the H100 pod |
Hardware: RunPod, 1x NVIDIA H100 NVL (94 GB). About 25 s per epoch for ConvNeXt-Tiny; the whole
pipeline (7 models) takes about 3.5 h. Seeds are fixed (42; the second ConvNeXt-Tiny uses 7). The script creates
`cache/` (decoded images, features), `preds/` (per-model OOF and test predictions),
`submission/submission_v3avg.csv` (final) and `results_final.md`. GPU non-determinism can change the last
decimals.
