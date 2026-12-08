# Competition 3 - final ensemble

Cross-validation: 5 folds by calendar week (same folds for every model), 40000 training tiles.
Constant-mean baseline OOF RMSE: 1.0922

## Base models

- cnx_t1: model=convnext_tiny.fb_in22k frames=1 size=256 epochs=12 oof_rmse_raw=0.4747 oof_rmse_p*amt=0.4785
- cnx_t1_s7: model=convnext_tiny.fb_in22k frames=1 size=256 epochs=15 oof_rmse_raw=0.4669 oof_rmse_p*amt=0.4661
- cnx_t3: model=convnext_tiny.fb_in22k frames=3 size=256 epochs=12 oof_rmse_raw=0.5130 oof_rmse_p*amt=0.5229
- cnxs_t1: model=convnext_small.fb_in22k frames=1 size=256 epochs=15 oof_rmse_raw=0.4894 oof_rmse_p*amt=0.4904
- effv2_t5: model=tf_efficientnetv2_s.in21k frames=5 size=256 epochs=12 oof_rmse_raw=0.6056 oof_rmse_p*amt=0.6268
- gbm_l2: oof_rmse=0.7435
- gbm_tweedie: oof_rmse=0.7649

| column | raw OOF RMSE | calibrated OOF RMSE |
|---|---|---|
| cnx_t1:amount | 0.4747 | 0.4854 |
| cnx_t1:p_x_amt | 0.4785 | 0.4892 |
| cnx_t1:p_x_rate_cov | 0.4996 | 0.5111 |
| cnx_t1_s7:amount | 0.4669 | 0.4714 |
| cnx_t1_s7:p_x_amt | 0.4661 | 0.4689 |
| cnx_t1_s7:p_x_rate_cov | 0.4955 | 0.5061 |
| cnx_t3:amount | 0.5130 | 0.5305 |
| cnx_t3:p_x_amt | 0.5229 | 0.5407 |
| cnx_t3:p_x_rate_cov | 0.5445 | 0.5750 |
| cnxs_t1:amount | 0.4894 | 0.4983 |
| cnxs_t1:p_x_amt | 0.4904 | 0.5012 |
| cnxs_t1:p_x_rate_cov | 0.5057 | 0.5326 |
| effv2_t5:amount | 0.6056 | 0.5892 |
| effv2_t5:p_x_amt | 0.6268 | 0.5957 |
| effv2_t5:p_x_rate_cov | 0.6350 | 0.6172 |
| gbm_l2:amount | 0.7435 | 0.7520 |
| gbm_tweedie:amount | 0.7649 | 0.7711 |

## Level-2 candidates (OOF RMSE)

| candidate | OOF RMSE |
|---|---|
| A_best_single | 0.4689 |
| B_nnls_blend | 0.4871 |
| C_lgbm_stack | 0.5412 |
| D_avg_B_C | 0.4996 |
| E_best_single_raw (picked) | 0.4661 |
| F_mean_top2 | 0.4661 |
| G_E_smooth_w0.1 | 0.4668 |

F averages: cnx_t1_s7:p_x_amt, cnx_t1:amount
Picked E_best_single_raw; per-fold RMSE: 0.3773 0.2063 0.5126 0.6759 0.5026

NNLS blend weights: cnx_t1_s7:p_x_amt 0.836, cnx_t1_s7:amount 0.150, nbr_mean:cnx_t1_s7:p_x_amt 0.100, nbr_mean:cnx_t1:p_x_amt 0.062

Submission: submission/submission_final.csv, 10993 rows (993 from the scrambled-name test scenes), mean 0.1988, max 42.885, share > 0.01: 18.5%

## Final selection (v3avg)
E and F tie at 0.4661. The submitted final is **F**: the plain average of cnx_t1_s7 (p x amount) and cnx_t1
(amount), per-fold RMSE 0.3732 0.2099 0.5115 0.6908 0.4867. `python make_final.py <data>` rebuilds
`submission/submission_final.csv` from `preds/` - verified byte-identical to the file selected on Kaggle.
Public leaderboard: v2 (cnx_t1 alone) 0.18, v3avg 0.18 (rank 1, Dec 7 2026).
