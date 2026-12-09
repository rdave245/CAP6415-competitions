# Competition 1 - Generative Prompt Age Estimation

**Task:** predict the age written in the text prompt that generated each image. **Metric:** MAE (lower is better).
**Data:** 424 labelled training images, 26 distinct ages (4, 7, 10 ... 97, 103), about 16 images per age. 96 test images (full test set released Dec 7). Predicting the training median gives MAE 25.46.

**Final submission:** [`submission/submission_final.csv`](submission/submission_final.csv) - selected on Kaggle as the submission for the private leaderboard.

**Report (PDF):** [`report/Competition1_Report_Rutvikkumar_Dave.pdf`](report/Competition1_Report_Rutvikkumar_Dave.pdf)

## Approach at a glance
![Approach diagram](report/approach_diagram.png)

Grey: data and features; blue: models, all scored on the same out-of-fold predictions; orange: the final submission. Each box is one script of this folder.

## How complex is this solution
| | |
|---|---|
| Backbones | 5 frozen foundation models (CLIP ViT-L/14, CLIP ViT-H/14 LAION-2B, SigLIP-so400m, SigLIP2-so400m, DINOv2-L) |
| Feature extraction | 8 backbone/view combinations (full image, 70% centre crop) x 2 flips x 520 images = 8,320 image passes; 90 age prompts per text encoder |
| Feature sets | 15 (8 image embeddings, 6 prompt-similarity sets, 1 concatenation of all embeddings) |
| First-level models | 15 feature sets x 13 heads = 195 models, each scored with 5-fold CV repeated 3 times (2,925 fits) |
| Second level | NNLS ensemble over the best head per feature set (15 inputs, 10 with non-zero weight); 360 more classifier fits in `final.py`; 22 final candidates |
| Validation | repeated 5-fold CV (3 repeats), every choice made on out-of-fold predictions |
| Compute | RunPod RTX 4090 (24 GB) for feature extraction; all model fitting on CPU |


## Approach
1. **Frozen foundation-model embeddings.** With only ~400 images we do not fine-tune; we extract features from CLIP ViT-L/14, CLIP ViT-H/14 (LAION-2B), SigLIP-so400m, SigLIP2-so400m and DINOv2-L, on the full image and/or a 70% center crop, averaged over a horizontal-flip test-time augmentation.
2. **Zero-shot prompt-similarity features.** Cosine similarity between each CLIP/SigLIP image embedding and the prompts "a photo of a N year old person" (N = 1..90), mirroring how the images were generated.
3. **Heads.** Ridge, SVR, RBF kernel ridge, and a 26-class logistic-regression classifier decoded by expected value or median (the labels lie on a coarse grid).
4. **Validation.** 5-fold cross-validation repeated 3 times; every choice is made on out-of-fold (OOF) predictions only.
5. **Ensembles.** (a) non-negative least squares over the best head per feature set (`run_all.py`); (b) averaging the class probabilities of per-backbone classifiers (`final.py`); (c) a 50/50 blend of the two. Optionally snapped to the nearest training age. `final.py` keeps the candidate with the lowest OOF MAE.

## Results
| Model | CV MAE (424 training images) |
|---|---|
| Median baseline | 25.46 |
| CLIP-L crop embedding, best regression head (SVR) | 4.35 |
| CLIP-L crop embedding, best classification head | 4.07 |
| v2: all embeddings concatenated, classifier | 3.97 |
| v2: NNLS ensemble (CLIP-L, SigLIP, DINOv2) | 3.76 |
| v2: NNLS ensemble + snap to age grid | 3.70 |
| v3: best single backbone, probability model (CLIP-H crop) | 3.92 |
| v3: all embeddings concatenated, classifier | 3.89 |
| v3: NNLS ensemble (CLIP-L, CLIP-H, SigLIP, SigLIP2, DINOv2, concat) | 3.685 |
| **v3 final: NNLS ensemble + snap to age grid** (`results_final.md`) | **3.613** |

| Kaggle | Score |
|---|---|
| v2, public leaderboard (only 48 of 96 test images available) | 5.20 |
| v3 final, public leaderboard (selected as final) | 5.78 |
| v3 final, private leaderboard | _after the competition closes_ |

Why v3 is the final choice although its public score is lower: v2 had only 48 of the 96 test images and
filled the other 48 rows with the training median (55). Its public score of 5.20 strongly suggests that the public
leaderboard is computed on those 48 known images, so the private leaderboard very likely uses the other 48,
where v2 guesses 55 for every image (expected MAE around 25). v3 predicts all 96 images and has the
better cross-validation score (3.61 vs 3.70); 5.20 vs 5.78 on 48 images is within noise.

Selecting heads and ensemble weights on the same OOF predictions makes the CV numbers mildly optimistic.

v3 ensemble weights (NNLS): concat_emb classifier 0.181, CLIP-L crop prompt-similarity KRR 0.205,
SigLIP2 crop classifier 0.167, SigLIP2 prompt-similarity KRR 0.117, CLIP-H crop classifier 0.106,
CLIP-L crop classifier 0.092, CLIP-H prompt-similarity KRR 0.045, SigLIP crop classifier 0.043,
SigLIP full prompt-similarity KRR 0.024, DINOv2 crop classifier 0.021 (`run_all.log`).

## Ablations (best CV MAE per setting, final v3 run, all numbers in `run_all.log`)
| Question | Result |
|---|---|
| Full image vs 70% centre crop (CLIP-L) | 4.225 -> **4.068** |
| Full image vs 70% centre crop (SigLIP) | 4.259 -> **4.151** |
| Full image vs 70% centre crop (DINOv2-L) | 4.545 -> **4.402** |
| Best regression head vs best classification head (CLIP-L crop) | 4.347 -> **4.068** |
| Image embeddings vs prompt-similarity features (best of each) | **4.051** vs 4.430 (prompt features still get 39% of the ensemble weight) |
| Best single backbone vs all embeddings concatenated | 4.051 -> **3.891** |
| Concatenation vs NNLS ensemble vs ensemble snapped to the age grid | 3.891 -> 3.685 -> **3.613** |

The first run (v2: CLIP-L, SigLIP, DINOv2) reached 3.763 with the NNLS ensemble and 3.700 after snapping;
adding CLIP-H, SigLIP2 and the SigLIP crop in v3 lowered this to 3.685 / 3.613 on the same CV splits.

## Reproduce
Data (not stored in this repo): the Kaggle files from the competition's Data tab
(<https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation/data>) and the
professor's Dec 7 test-set zip (`GenerativePromptAgeEstimation-testset.zip`), unzipped anywhere under one folder.
```bash
pip install -r requirements.txt          # exact versions used: requirements-lock.txt
bash run.sh /path/to/data                # = the three steps below
```
Quick check without a GPU: the extracted features are included in `cache/`, so
`python final.py /path/to/data` re-creates the final CSV on a CPU (the images must still be present, because the script checks which test images exist).

Step by step:
```bash
# data: Kaggle competition files + the Dec 7 test-set zip unzipped anywhere under one folder
python verify_data.py /path/to/data      # must end with "data verified - safe to train"
python run_all.py     /path/to/data      # GPU: extracts + caches features, writes submission.csv
python final.py       /path/to/data      # CPU: compares ensembles, writes submission_final.csv + results_final.md
```
Seeds are fixed (42). Features are cached in `cache/` together with the list of images they belong to, so a changed image set is re-extracted automatically. Feature extraction needs a GPU (we used one RTX 4090); all model fitting runs on the CPU.

| File | Purpose |
|---|---|
| `common.py` | finds the CSVs and images (old download + new test set), writes a submission with every test row |
| `verify_data.py` | data checks before training (missing / unreadable / duplicate images, train-test leaks, stale cache) |
| `run_all.py` | feature extraction, heads, repeated CV, NNLS ensemble |
| `final.py` | probability-averaging ensemble, blends, final selection |
| `run.sh` | runs the whole pipeline |
| `run_all.log`, `results_final.md` | full log of the final run (every model score: 15 feature sets x 13 heads = 195 models) and the final comparison |
| `cache/` | extracted features of all 520 images (lets `final.py` run without a GPU) |

Hardware: RunPod RTX 4090 (24 GB). Software: PyTorch 2.8.0 (CUDA 12.8), transformers 4.57.6, scikit-learn 1.9.1
(`requirements-lock.txt`).

## Pretrained models and data use
Public pretrained weights from Hugging Face, used frozen (no fine-tuning): `openai/clip-vit-large-patch14`,
`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, `google/siglip-so400m-patch14-384`, `google/siglip2-so400m-patch14-384`,
`facebook/dinov2-large`. Models were trained only on the 424 provided training images; test images were used
only to produce predictions. No test labels, hand labelling or external data.

## Use of AI
The competition rules (Kaggle "Rules" tab) state: *"Any use of AI needs to be disclosed."*
Disclosure: code, analysis and documentation were developed with the help of
Claude (Anthropic), an AI assistant. All experiments were run, and all results checked, by the student.
