# Competition 2 - final

5 folds of whole video sequences, 6471 training images. Picked blend_opt (images with video id) / blend_opt (scrambled test images). Median baseline MAE 14.852.

```
  blend_opt                5.506   vehicles 5.444  people 5.568
  blend                    5.512   vehicles 5.453  people 5.571
  gbm_all                  5.549   vehicles 5.543  people 5.555
  gbm_all_ctx              5.600   vehicles 5.612  people 5.587
  resid_cnx_dens_s         5.604   vehicles 5.462  people 5.745
  cat_all                  5.693   vehicles 5.679  people 5.708
  cnn_cnx_dens_s           5.727   vehicles 5.511  people 5.943
  cnn_mean                 5.727   vehicles 5.556  people 5.898
  gbm_all_log              5.755   vehicles 5.616  people 5.894
  cnn_cnx_dens             5.769   vehicles 5.650  people 5.887
  blend_opt_iso            5.879   vehicles 5.632  people 6.127
  gbm_det                  6.152   vehicles 6.401  people 5.903
  cnn_cnx_t                6.183   vehicles 6.053  people 6.314
  det_cal                  8.524   vehicles 10.435  people 6.612
```

Picked **blend_opt**. Test images predicted: 669 of 669 (missing ones got the training median).
