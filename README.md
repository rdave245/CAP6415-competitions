# CAP6415 Course Competitions

Student: Rutvikkumar Dave · Kaggle username: `rutvikkumardave`

| # | Competition | Final submission | Public LB | Documentation |
|---|---|---|---|---|
| 1 | Generative Prompt Age Estimation (MAE) | [submission_final.csv](competition1_age_estimation/submission/submission_final.csv) | 5.78 (CV 3.61) | [README](competition1_age_estimation/README.md) |
| 2 | Object Detection from UAV Perspective | _test set released Dec 8, 6 PM_ | | |
| 3 | Weather Forecast from Satellite Imagery (RMSE) | [submission_final.csv](competition3_weather_forecast/submission/submission_final.csv) | **0.18, rank 1** (CV 0.466) | [README](competition3_weather_forecast/README.md) |
| 4 | Feature to Image Inversion | no test set | | |

Each folder holds the code, a README with how to reproduce the result, and the final CSV that is selected on Kaggle for the private leaderboard.
Datasets, downloaded pretrained weights and large caches are not stored here (see `.gitignore`). Small saved
results are included so the final CSVs can be rebuilt without a GPU: extracted features (`competition1_age_estimation/cache/`)
and per-model predictions (`competition3_weather_forecast/preds/`).

Run each competition from its own folder: `bash run.sh /path/to/data` (details in each README).

## Use of AI
As required by the competition rules: code, analysis and documentation in this repository were developed
with the help of Claude (Anthropic), an AI assistant. All experiments were run, and all results checked,
by the student.
