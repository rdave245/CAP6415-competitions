# Competition 3 - Weather Forecast from Satellite Images (CAP6415)

Estimate the rain amount (rainfall rate x coverage) of a region from its GOES satellite tile.
Metric: RMSE (lower is better).

| | |
|---|---|
| Student / Kaggle username | Rutvikkumar Dave / `rutvikkumardave` |
| Final submission (selected on Kaggle) | [`submission/submission_v3avg.csv`](submission/submission_v3avg.csv) - 10,993 rows |
| Public leaderboard | **0.18 - rank 1 of 12 teams** (Dec 7, 2026; v2 and v3avg both 0.18) |
| Cross-validation RMSE (5 week-based folds, 40,000 tiles) | **0.4661** (constant-mean baseline: 1.0922) |
| Approach / complexity | [Approach in detail](#approach-in-detail), [How complex is this solution](#how-complex-is-this-solution) |
| Details | [`results_final.md`](results_final.md) |
| **Report (PDF)** | [`report/Competition3_Report_Rutvikkumar_Dave.pdf`](report/Competition3_Report_Rutvikkumar_Dave.pdf) |

The CV RMSE is higher than the leaderboard RMSE because the training year contains the heaviest
storms (rain amounts up to 48); the summer test period is calmer (the all-0.01 sample file scores
0.52 on the leaderboard but 1.10 on the training data).

## Data
| | |
|---|---|
| Training | 40,000 tiles, 256x256 grayscale PNG, ~3,000 GOES scenes, Sept 1 2025 - June 19 2026 |
| Test | 10,000 tiles from June 20 - Aug 31 2026 (same tile positions) + 993 tiles from 48 scenes with scrambled names at 139 positions not seen in training (professor's test set, released Dec 7) |
| Target | `rain_amount` = `rainfall_rate_mm_h` x `rain_coverage_pct` (checked: identical up to rounding) |
| Distribution | 49% zeros; long tail (99th percentile 3.1, max 48) - RMSE is dominated by the few heavy-rain tiles |

`verify_data.py` checks that every image named in `train.csv` / `test.csv` exists and opens, and
must print `data verified - safe to train` before any training.

Scene ids follow GOES naming (`YYYYDDDHHMMSSs`), so each training and regular test tile has a timestamp. Consecutive
frames of the same tile position are usually 10 min to a few hours apart (median 1.8 h); for frames at most 3 h apart,
a tile's rain amount correlates 0.89 with the same tile in the previous frame. This motivated the "neighbouring frames" inputs and features below.

## Approach at a glance
```mermaid
flowchart LR
    A["50,993 satellite tiles<br/>(40,000 train + 10,993 test)"] --> B["verify_data.py<br/>check every image"]
    B --> C["common.py<br/>GOES timestamps, week folds,<br/>neighbouring frames, image cache"]
    C --> D["gbm.py<br/>114 hand-made features<br/>LightGBM L2 + Tweedie"]
    C --> E["train_cnn.py<br/>5 pretrained CNNs x 5 folds<br/>5-output multi-task head"]
    D --> F["preds/<br/>out-of-fold + test predictions<br/>of all 7 models"]
    E --> F
    F --> G["ensemble.py<br/>7 combination strategies<br/>scored on the same folds"]
    G --> H["make_final.py<br/>average of the 2 best ConvNeXt-Tiny<br/>submission_v3avg.csv"]
```

## Approach in detail
### Step 1 - Understand the target before modelling
`rain_amount` is the product of the two extra training columns (`rainfall_rate_mm_h` x `rain_coverage_pct`, checked to be
identical up to rounding). It is extremely skewed: 49% of the tiles are exactly 0, the 99th percentile is 3.1 and the
maximum is 48. **Only 0.6% of the tiles have a rain amount above 5, yet they hold 90% of the total squared rain amount.**
For RMSE this means one thing: the score is decided by the few storm tiles, and a model that is "safe" on them (predicts
small values everywhere) cannot win. Every later decision (loss functions, outputs, how models are combined) follows from this.

### Step 2 - Validation that cannot leak
Neighbouring frames of the same tile are often only 10 min - 3 h apart and nearly identical (rain amount correlation 0.89
with the previous frame when at most 3 h apart). A random split would put almost the same image on both sides and report a score that is far too good.
Instead, `common.py` parses the GOES scene id (`YYYYDDDHHMMSSs`) into a timestamp, groups tiles into **whole calendar weeks**
and deals the weeks round-robin to 5 folds (week mod 5), so each fold covers every season and no day is split.
All 7 models use exactly these folds, so their out-of-fold (OOF) predictions can be compared and combined honestly.
The folds are not equally hard (per-fold RMSE of the final model: 0.37 / 0.21 / 0.51 / 0.69 / 0.49) - fold 3 is by far the
hardest - which is why we always look at all five folds and not only the mean.

### Step 3 - Model family A: boosted trees on hand-made features (`gbm.py`)
A fast, completely different second opinion. For every tile, 114 features:
- **image statistics (28):** mean, std, min, max, 9 percentiles, share of very dark / very bright pixels at 5 thresholds
  each, centre-region statistics and texture (mean / std of gradients);
- **time context (45):** difference of 10 key statistics against the same tile 1 and 2 frames earlier and later
  (= cloud growth or decay), time gaps to those frames, number of available neighbours;
- **scene context (41):** mean / min / max / std of the key statistics over all tiles of the same satellite scene.

Two LightGBM models (learning rate 0.03, 63 leaves, early stopping on the validation fold): squared error, which is what
RMSE rewards, and Tweedie (variance power 1.3), which is designed for "many zeros + long tail". 15% of the training rows
have their neighbour frames hidden, so the model also learns the case of the scrambled test scenes, which have no timestamps.
OOF RMSE 0.7435 / 0.7649 - clearly better than the constant baseline (1.0922), but far behind the CNNs.

### Step 4 - Model family B: pretrained CNNs with a multi-task head (`train_cnn.py`)
ImageNet-pretrained backbones from `timm` (ConvNeXt-Tiny / Small on ImageNet-22k, EfficientNetV2-S on ImageNet-21k),
fine-tuned end-to-end on the 256x256 grayscale tiles. Details that matter:
- **Five outputs trained jointly** instead of one number: rain yes/no (binary cross-entropy), log(1+amount), the amount
  itself, and the two extra training columns log(1+rate) and log(1+coverage) as auxiliary targets. The log outputs learn the
  many small values, the raw output keeps the storm tiles (the RMSE-relevant part) in focus, the auxiliary targets give
  extra supervision for free. The log losses are scaled by their variance so no output dominates.
  From the outputs two estimates are built: the raw amount, and p(rain) x expm1(log-amount).
- **Optional neighbouring frames as extra input channels** (1, 3 or 5 frames, time-ordered). During training 20% of the tiles
  get their neighbours replaced by the tile itself, so the network also works without them.
- **Training recipe:** AdamW (lr 2e-4 for the backbone, 1e-3 for the new head, weight decay 0.05), half-epoch warm-up
  followed by cosine decay, bf16 mixed precision, channels-last, gradient clipping (2.0), dropout 0.2, exponential moving
  average of the weights (decay 0.998; the EMA weights are used for prediction), batch 96, 12-15 epochs.
- **Speed:** all 50,993 images (3.3 GB) live in GPU memory and the augmentation (flips + 90-degree rotations = the 8
  symmetries of a square) runs on the GPU, so there is no data-loader bottleneck (~25 s per ConvNeXt-Tiny epoch on an H100).
- **8x test-time augmentation:** every validation and test tile is predicted in all 8 orientations and averaged.
- **Resumable:** each finished fold is saved (`preds/_part_<tag>_fold<k>.npz`), so a crashed run continues where it stopped.

Five networks were trained, each as 5 fold models (25 trained networks in total), to answer concrete questions:

| Model (tag) | Question it answers | OOF RMSE |
|---|---|---|
| ConvNeXt-Tiny, 3 frames (`cnx_t3`) | do neighbouring frames help? | 0.5130 |
| ConvNeXt-Tiny, 1 frame (`cnx_t1`) | ... compared with the tile alone | **0.4747** |
| EfficientNetV2-S, 5 frames (`effv2_t5`) | more frames + a different architecture? | 0.6056 |
| ConvNeXt-Small, 1 frame, 15 epochs (`cnxs_t1`) | does a bigger network help? | 0.4894 |
| ConvNeXt-Tiny, 1 frame, 15 epochs, seed 7 (`cnx_t1_s7`) | longer training / second independent run | **0.4661** |

**Findings.** More frames made the result worse (1 frame 0.475 < 3 frames 0.513 < 5 frames 0.606), even though the labels of
neighbouring frames are strongly correlated - the extra channels most likely add noise and make
overfitting easier.
The bigger ConvNeXt-Small was not better than Tiny. The 15-epoch run (also a different seed) was slightly better than the 12-epoch run; the validation error was
still improving slowly at the end (fold 0: 0.42 after epoch 9, 0.40 after epoch 15), so a somewhat longer schedule might
still help a little - more than 15 epochs was not tested.

### Step 5 - Combining the models (`ensemble.py`)
The 7 models give 27 prediction columns (5 per CNN + 2 trees). Seven combination strategies were compared on the same week folds;
fitted strategies are always fitted inside the folds, so their scores are honest:

| Candidate | OOF RMSE |
|---|---|
| A best single column, linearly calibrated | 0.4689 |
| B non-negative least-squares blend of all columns | 0.4871 |
| C LightGBM stacker with neighbour-frame and scene context of the predictions | 0.5412 |
| D average of B and C | 0.4996 |
| E best single model, raw (`cnx_t1_s7`) | 0.4661 |
| **F plain average of `cnx_t1_s7` and `cnx_t1` (final, "v3avg")** | **0.4661** |
| G E blended with the predictions of the neighbouring frames | 0.4668 |

**Lesson:** the more a combination is fitted to the target (B, C, D), the worse it gets. With a handful of storm tiles
dominating the squared error, a fitted blender learns those few tiles instead of a general rule. Simple, nearly parameter-free
combinations (E, F, G) are the most reliable. E and F tie on CV; F was chosen because averaging two independently trained
networks is more robust on unseen data, and its predictions are less extreme (max 37.2 vs. 42.9).

### Step 6 - Final file and sanity checks (`make_final.py`)
`make_final.py` rebuilds the final submission from the saved predictions in `preds/` in seconds (no GPU), prints the OOF RMSE
(0.4661) and the per-fold scores, and asserts 10,993 rows with finite values. The rebuilt file is byte-identical (same MD5) to
the file selected on Kaggle. The scrambled-name test scenes were checked separately (see "Test-set check" below).

## How complex is this solution
| | |
|---|---|
| Model families | 2 (gradient-boosted trees on hand-made features; fine-tuned pretrained CNNs) |
| Architectures | ConvNeXt-Tiny (~28 M parameters), ConvNeXt-Small (~50 M), EfficientNetV2-S (~20 M), LightGBM |
| Trained models | 5 CNN configurations x 5 folds = **25 networks**, + 2 x 5 = 10 LightGBM models |
| Training | **330 CNN epochs** in total (each over ~32,000 tiles = ~10.6 million training images seen) |
| Prediction | 8x test-time augmentation: ~3.8 million network forward passes for OOF + test predictions |
| CNN outputs | 5 jointly trained heads (classification + 4 regressions, 2 of them auxiliary) |
| Hand-made features | 114 per tile (image, time context, scene context) |
| Combination | 27 prediction columns, 7 strategies compared on identical folds |
| Validation | 5 leakage-free folds of whole calendar weeks, all models on the same folds |
| Compute | 1x NVIDIA H100 (94 GB), 164 min of CNN training according to the logs, plus data loading and prediction; mixed precision, data and augmentation on the GPU |
| Reproducibility | fixed seeds, saved OOF/test predictions of every model, resumable folds, byte-identical rebuild of the final CSV |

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
The 993 professor-released tiles get much higher predictions than the normal test tiles (mean 1.58
vs. 0.06). Checked before submitting: their brightness distribution matches the normal test images
(mean 187 vs. 191, no blank or saturated areas), and all seven models - including the boosted trees,
which work on completely different inputs - agree that these scenes are rainy. Predictions were kept.

## Pretrained models and data use
Public ImageNet weights via `timm`: `convnext_tiny.fb_in22k`, `convnext_small.fb_in22k`,
`tf_efficientnetv2_s.in21k`. All models were trained only on the 40,000 provided training tiles; test
images were used only to produce predictions (the multi-frame models also read the neighbouring test
frames as input - images only, never labels; the final submission uses single-frame models only).
No test labels, hand labelling or external data.

## Use of AI
The competition rules (Kaggle "Rules" tab) state: *"Any use of AI needs to be disclosed."*
Disclosure: code, analysis and documentation were developed with the help of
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
pipeline (7 models) takes roughly 3 h (164 min of logged CNN training plus loading and prediction). Seeds are fixed (42; the second ConvNeXt-Tiny uses 7). The script creates
`cache/` (decoded images, features), `preds/` (per-model OOF and test predictions),
`submission/submission_v3avg.csv` (final) and `results_final.md`. GPU non-determinism can change the last
decimals.
