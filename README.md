# CAP6415 Course Competitions

Student: Rutvikkumar Dave · Kaggle username: `rutvikkumardave`

| # | Competition | Final submission | Public LB | Documentation | Report |
|---|---|---|---|---|---|
| 1 | Generative Prompt Age Estimation (MAE) | [submission_final.csv](competition1_age_estimation/submission/submission_final.csv) | 5.78 (CV 3.61) | [README](competition1_age_estimation/README.md) | [PDF](competition1_age_estimation/report/Competition1_Report_Rutvikkumar_Dave.pdf) |
| 2 | Object Detection from UAV Perspective (MAE) | [submission_final.csv](competition2_uav_counting/submission/submission_final.csv) | **5.14, rank 3** (CV 5.51) | [README](competition2_uav_counting/README.md) | [PDF](competition2_uav_counting/report/Competition2_Report_Rutvikkumar_Dave.pdf) |
| 3 | Weather Forecast from Satellite Imagery (RMSE) | [submission_v3avg.csv](competition3_weather_forecast/submission/submission_v3avg.csv) | **0.18, rank 1** (CV 0.466) | [README](competition3_weather_forecast/README.md) | [PDF](competition3_weather_forecast/report/Competition3_Report_Rutvikkumar_Dave.pdf) |

Each folder holds the code, a README with how to reproduce the result, and the final CSV that is selected on Kaggle for the private leaderboard.
Datasets, downloaded pretrained weights and large caches are not stored here (see `.gitignore`). Small saved
results are included so the final CSVs can be rebuilt without a GPU: extracted features (`competition1_age_estimation/cache/`),
detector features and network predictions (`competition2_uav_counting/cache/`, `preds/`) and per-model predictions
(`competition3_weather_forecast/preds/`). For Competitions 2 and 3 the rebuilt file was checked to be byte-identical to the
submitted one. Each competition also has a detailed PDF report (approach, results, complexity, references) in its `report/` folder.

Run each competition from its own folder: `bash run.sh /path/to/data` (details in each README).

## Use of AI
The competition rules (Kaggle "Rules" tab) state: *"Any use of AI needs to be disclosed."*
Disclosure: code, analysis and documentation in this repository were developed
with the help of AI assistants (mainly Claude by Anthropic; see each competition's README). All experiments were run, and all
results checked, by the student.
