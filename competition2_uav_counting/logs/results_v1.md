# Competition 2 - v1

5 folds of whole video sequences, 6471 training images. Median baseline MAE 14.852.

```
  blend                    5.873   vehicles 5.868  people 5.878
  gbm_all                  5.910   vehicles 5.964  people 5.856
  cnn_cnx_t                6.183   vehicles 6.053  people 6.314
  gbm_det                  6.890   vehicles 7.472  people 6.307
  det_cal                  8.524   vehicles 10.435  people 6.612
```

Picked **blend**. Test images predicted: 548 of 669 (missing ones got the training median).
