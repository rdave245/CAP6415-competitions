# Competition 1 - Generative Prompt Age Estimation

**Task:** predict the age written in the text prompt that generated each image. **Metric:** MAE (lower is better).
**Data:** 424 labelled training images, 26 distinct ages (4, 7, 10 ... 97, 103), about 16 images per age. 96 test images (full test set released Dec 7). Predicting the training median gives MAE 25.46.

**Final submission:** [`submission/submission_final.csv`](submission/submission_final.csv) - selected on Kaggle as the submission for the private leaderboard.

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
| Best single backbone, regression head (CLIP crop, SVR) | 4.35 |
| Best single backbone, classification head (CLIP crop) | 4.07 |
| All embeddings concatenated, classifier | 3.97 |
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
filled the other 48 rows with the training median (55). Its public score of 5.20 shows that the public
leaderboard is computed on those 48 known images; the private leaderboard therefore uses the other 48,
where v2 guesses 55 for every image (expected MAE around 25). v3 predicts all 96 images and has the
better cross-validation score (3.61 vs 3.70); 5.20 vs 5.78 on 48 images is within noise.

Selecting heads and ensemble weights on the same OOF predictions makes the CV numbers mildly optimistic.

v3 ensemble weights (NNLS): concat_emb classifier 0.181, CLIP-L crop prompt-similarity KRR 0.205,
SigLIP2 crop classifier 0.167, SigLIP2 prompt-similarity KRR 0.117, CLIP-H crop classifier 0.106,
CLIP-L crop classifier 0.092, CLIP-H prompt-similarity KRR 0.045, SigLIP crop classifier 0.043,
SigLIP full prompt-similarity KRR 0.024, DINOv2 crop classifier 0.021 (`run_all.log`).

## Ablations (best CV MAE per setting, v2)
| Question | Result |
|---|---|
| Full image vs 70% center crop (CLIP) | 4.23 -> **4.07** |
| Full image vs crop (DINOv2) | 4.55 -> **4.40** |
| Regression vs classification (CLIP crop) | 4.35 -> **4.07** |
| Embeddings vs prompt-similarity features alone | 4.2-4.3 vs 4.5 (text-similarity features still get ensemble weight) |
| One backbone vs concatenation | 4.07 -> 3.97 |
| Single best vs ensemble vs snapped | 3.97 -> 3.76 -> 3.70 |

## Reproduce
Data (not stored in this repo): the Kaggle files from the competition's Data tab
(<https://www.kaggle.com/competitions/cap6415-competition-generative-prompt-age-estimation/data>) and the
professor's Dec 7 test-set zip (`GenerativePromptAgeEstimation-testset.zip`), unzipped anywhere under one folder.
```bash
pip install -r requirements.txt          # exact versions used: requirements-lock.txt
bash run.sh /path/to/data                # = the three steps below
```
Quick check without a GPU: the extracted features are included in `cache/`, so
`python final.py /path/to/data` re-creates the final CSV in a few minutes on a CPU.

Step by step:
```bash
# data: Kaggle competition files + the Dec 7 test-set zip unzipped anywhere under one folder
python verify_data.py /path/to/data      # must end with "data verified - safe to train"
python run_all.py     /path/to/data      # GPU: extracts + caches features, writes submission.csv
python final.py       /path/to/data      # CPU: compares ensembles, writes submission_final.csv + results_final.md
```
Seeds are fixed (42). Features are cached in `cache/` together with the list of images they belong to, so a changed image set is re-extracted automatically. Runtime on one RTX 4090: about 20-25 min of feature extraction, then a few minutes of CPU model fitting.

| File | Purpose |
|---|---|
| `common.py` | finds the CSVs and images (old download + new test set), writes a submission with every test row |
| `verify_data.py` | data checks before training (missing / unreadable / duplicate images, train-test leaks, stale cache) |
| `run_all.py` | feature extraction, heads, repeated CV, NNLS ensemble |
| `final.py` | probability-averaging ensemble, blends, final selection |

| `run.sh` | runs the whole pipeline |
| `run_all.log`, `results_final.md` | full log of the final run (every model score: 8 feature sets x 13 heads + text features) and the final comparison |
| `cache/` | extracted features of all 520 images (lets `final.py` run without a GPU) |

Hardware: RunPod RTX 4090 (24 GB). Software: PyTorch 2.8.0 (CUDA 12.8), transformers 4.57.6, scikit-learn 1.9.1
(`requirements-lock.txt`).

## Pretrained models and data use
Public pretrained weights from Hugging Face, used frozen (no fine-tuning): `openai/clip-vit-large-patch14`,
`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`, `google/siglip-so400m-patch14-384`, `google/siglip2-so400m-patch14-384`,
`facebook/dinov2-large`. Models were trained only on the 424 provided training images; test images were used
only to produce predictions. No test labels, hand labelling or external data.

## Use of AI
As required by the competition rules: code, analysis and documentation were developed with the help of
Claude (Anthropic), an AI assistant. All experiments were run, and all results checked, by the student.
