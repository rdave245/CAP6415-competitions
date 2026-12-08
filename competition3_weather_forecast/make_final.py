"""make_final.py - rebuild the selected Competition 3 submission from saved predictions (CPU, seconds).

The final submission (v3avg) is the plain average of two single-frame ConvNeXt-Tiny models:
    cnx_t1_s7 (seed 7, 15 epochs):  p(rain) x expm1(log-amount head)
    cnx_t1    (seed 42, 12 epochs): amount head
Their out-of-fold predictions and test predictions are stored in preds/*.npz by train_cnn.py.

Usage:  python make_final.py /path/to/data
Output: submission/submission_v3avg.csv (the final submission, same name as on Kaggle) and the out-of-fold RMSE of the average (0.4661).
"""
import os
import sys

import numpy as np
import pandas as pd

from common import find_file, load_tables, make_folds


def p_x_amt(z):
    c = list(z["cols"])
    f = lambda X: np.clip(X[:, c.index("p")], 0, 1) * np.expm1(np.clip(X[:, c.index("logamt")], 0, None))
    return f(z["oof"]), f(z["test"])


def amount(z):
    c = list(z["cols"])
    f = lambda X: np.clip(X[:, c.index("amount")], 0, None)
    return f(z["oof"]), f(z["test"])


root = sys.argv[1] if len(sys.argv) > 1 else "."
tr, te, test_raw, _ = load_tables(root)
y = tr["y"].values
oa, ta = p_x_amt(np.load("preds/cnx_t1_s7.npz"))
ob, tb = amount(np.load("preds/cnx_t1.npz"))
oof, tst = (oa + ob) / 2, (ta + tb) / 2

folds = make_folds(tr)
r = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2)))
print(f"OOF RMSE  cnx_t1_s7 {r(oa, y):.4f} | cnx_t1 {r(ob, y):.4f} | average {r(oof, y):.4f}")
print("per fold:", " ".join(f"{r(oof[folds == f], y[folds == f]):.4f}" for f in range(folds.max() + 1)))

os.makedirs("submission", exist_ok=True)
sub = pd.DataFrame({"Image": test_raw["Image"].values, "Rain_amount": tst})
assert len(sub) == 10993 and np.isfinite(tst).all()
sub.to_csv("submission/submission_v3avg.csv", index=False, float_format="%.6f")
print(f"wrote submission/submission_v3avg.csv: {len(sub)} rows, mean {tst.mean():.4f}, max {tst.max():.2f}")
