# Competition 3 - final ensemble

Cross-validation: 5 folds by calendar week (same folds for every model), 40000 training tiles.
Constant-mean baseline OOF RMSE: 1.0922

## Base models

- cnx_t1: model=convnext_tiny.fb_in22k frames=1 size=256 epochs=12 oof_rmse_raw=0.4747 oof_rmse_p*amt=0.4785
- cnx_t3: model=convnext_tiny.fb_in22k frames=3 size=256 epochs=12 oof_rmse_raw=0.5130 oof_rmse_p*amt=0.5229
- effv2_t5: model=tf_efficientnetv2_s.in21k frames=5 size=256 epochs=12 oof_rmse_raw=0.6056 oof_rmse_p*amt=0.6268
- gbm_l2: oof_rmse=0.7435
- gbm_tweedie: oof_rmse=0.7649

| column | raw OOF RMSE | calibrated OOF RMSE |
|---|---|---|
| cnx_t1:amount | 0.4747 | 0.4854 |
| cnx_t1:p_x_amt | 0.4785 | 0.4892 |
| cnx_t1:p_x_rate_cov | 0.4996 | 0.5111 |
| cnx_t3:amount | 0.5130 | 0.5305 |
| cnx_t3:p_x_amt | 0.5229 | 0.5407 |
| cnx_t3:p_x_rate_cov | 0.5445 | 0.5750 |
| effv2_t5:amount | 0.6056 | 0.5892 |
| effv2_t5:p_x_amt | 0.6268 | 0.5957 |
| effv2_t5:p_x_rate_cov | 0.6350 | 0.6172 |
| gbm_l2:amount | 0.7435 | 0.7520 |
| gbm_tweedie:amount | 0.7649 | 0.7711 |

## Level-2 candidates (OOF RMSE)

| candidate | OOF RMSE |
|---|---|
| A_best_single (picked) | 0.4854 |
| B_nnls_blend | 0.4890 |
| C_lgbm_stack | 0.5466 |
| D_avg_B_C | 0.5016 |

NNLS blend weights: cnx_t1:amount 0.683, cnx_t1:p_x_amt 0.256, nbr_mean:cnx_t1:p_x_amt 0.120, nbr_mean:cnx_t1:p_x_rate_cov 0.045

Submission: submission/submission_final.csv, 10993 rows (993 from the scrambled-name test scenes), mean 0.2163, max 35.840, share > 0.01: 26.6%
