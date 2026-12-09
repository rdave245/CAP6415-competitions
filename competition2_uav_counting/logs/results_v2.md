# Competition 2 - v2

5 folds of whole video sequences, 6471 training images. Median baseline MAE 14.852.

```
  blend                    5.848   vehicles 5.872  people 5.825
  gbm_all                  5.882   vehicles 5.973  people 5.792
  cnn_cnx_t                6.183   vehicles 6.053  people 6.314
  gbm_det                  6.788   vehicles 7.360  people 6.217
  det_cal                  8.524   vehicles 10.435  people 6.612
```

Picked **blend**. Test images predicted: 548 of 669 (missing ones got the training median).
