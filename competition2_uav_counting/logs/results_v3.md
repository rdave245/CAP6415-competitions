# Competition 2 - v3

5 folds of whole video sequences, 6471 training images. Median baseline MAE 14.852.

```
  gbm_all                  5.696   vehicles 5.755  people 5.636
  blend                    5.742   vehicles 5.744  people 5.740
  gbm_det                  6.152   vehicles 6.401  people 5.903
  cnn_cnx_t                6.183   vehicles 6.053  people 6.314
  det_cal                  8.524   vehicles 10.435  people 6.612
```

Picked **gbm_all**. Test images predicted: 548 of 669 (missing ones got the training median).
