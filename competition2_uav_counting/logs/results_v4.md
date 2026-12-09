# Competition 2 - v4

5 folds of whole video sequences, 6471 training images. Picked blend_opt (images with video id) / blend_opt (scrambled test images). Median baseline MAE 14.852.

```
  blend_opt                5.535   vehicles 5.491  people 5.579
  blend                    5.575   vehicles 5.532  people 5.617
  gbm_all                  5.595   vehicles 5.602  people 5.587
  gbm_all_ctx              5.651   vehicles 5.703  people 5.599
  cnn_cnx_dens             5.769   vehicles 5.650  people 5.887
  cnn_mean                 5.840   vehicles 5.699  people 5.982
  gbm_det                  6.152   vehicles 6.401  people 5.903
  cnn_cnx_t                6.183   vehicles 6.053  people 6.314
  det_cal                  8.524   vehicles 10.435  people 6.612
```

Picked **blend_opt**. Test images predicted: 548 of 669 (missing ones got the training median).
