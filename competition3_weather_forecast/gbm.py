"""gbm.py - gradient-boosted trees on hand-made image statistics.

Per tile: brightness statistics of every channel (percentiles, fraction of very
dark / very bright pixels, texture), the change against the same tile in the
neighbouring frames, and statistics of the whole scene the tile belongs to.
Two LightGBM models: plain squared error (what RMSE rewards) and Tweedie
(made for "many zeros + a long tail", which is exactly this target).

Usage:  python gbm.py /workspace/comp3
Output: preds/gbm_l2.npz, preds/gbm_tweedie.npz
"""
import os
import time

import numpy as np
import pandas as pd

from common import (CACHE, K_NEIGH, MAX_GAP_H, SEED, data_root, load_images, load_tables,
                    make_folds, rmse, save_preds, scene_groups, temporal_neighbours)

try:
    import lightgbm as lgb
except ImportError:       # fallback so the script still runs without lightgbm
    lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor

PCTS = [1, 5, 10, 25, 50, 75, 90, 95, 99]
NEIGH_DROP = 0.15        # share of training rows that pretend to have no neighbour frames


def image_features(imgs, lo_thr, hi_thr):
    """imgs: N x H x W x C.  Returns N x F float32 and the feature names."""
    N, H, W, C = imgs.shape
    feats, names = [], []
    bs = 2048
    h0, h1, w0, w1 = H // 4, H - H // 4, W // 4, W - W // 4
    for s in range(0, N, bs):
        x = imgs[s:s + bs].astype(np.float32)
        cols = []
        for c in range(C):
            v = x[..., c].reshape(len(x), -1)
            cols += [v.mean(1), v.std(1), v.min(1), v.max(1)]
            cols += list(np.percentile(v, PCTS, axis=1))
            cols += [(v <= t).mean(1) for t in lo_thr[c]]
            cols += [(v >= t).mean(1) for t in hi_thr[c]]
            ctr = x[:, h0:h1, w0:w1, c].reshape(len(x), -1)
            cols += [ctr.mean(1), np.percentile(ctr, 5, axis=1), np.percentile(ctr, 95, axis=1)]
            gy = np.abs(np.diff(x[..., c], axis=1)).reshape(len(x), -1)
            gx = np.abs(np.diff(x[..., c], axis=2)).reshape(len(x), -1)
            g = np.concatenate([gx, gy], 1)
            cols += [g.mean(1), g.std(1)]
        if C >= 2:
            for c in range(C - 1):
                d = (x[..., c] - x[..., c + 1]).reshape(len(x), -1)
                cols += [d.mean(1), d.std(1)]
        feats.append(np.stack(cols, 1))
        print(f"  features {min(s + bs, N)}/{N}", flush=True)
    for c in range(C):
        names += [f"c{c}_{k}" for k in ["mean", "std", "min", "max"]]
        names += [f"c{c}_p{p}" for p in PCTS]
        names += [f"c{c}_lo{j}" for j in range(len(lo_thr[c]))]
        names += [f"c{c}_hi{j}" for j in range(len(hi_thr[c]))]
        names += [f"c{c}_ctr_mean", f"c{c}_ctr_p5", f"c{c}_ctr_p95", f"c{c}_grad_mean", f"c{c}_grad_std"]
    if C >= 2:
        for c in range(C - 1):
            names += [f"d{c}{c+1}_mean", f"d{c}{c+1}_std"]
    return np.concatenate(feats).astype(np.float32), names


def build_base(root):
    tr, te, test_raw, allt = load_tables(root)
    path = os.path.join(CACHE, "gbm_base_feats.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=True)
        if list(z["images"]) == list(allt["image"]):
            print("features: loaded cache")
            return tr, te, test_raw, allt, z["X"], list(z["names"])
    imgs = load_images(root, allt["image"])
    ntr = len(tr)
    C = imgs.shape[3]
    sample = imgs[:ntr:20].astype(np.float32)
    lo_thr = [np.percentile(sample[..., c], [1, 3, 5, 10, 20]) for c in range(C)]
    hi_thr = [np.percentile(sample[..., c], [80, 90, 95, 97, 99]) for c in range(C)]
    X, names = image_features(imgs, lo_thr, hi_thr)
    np.savez(path, X=X, names=np.array(names), images=np.array(allt["image"]))
    return tr, te, test_raw, allt, X, names


def add_context(X, names, nidx, ngap, sid):
    """Temporal differences against neighbour frames + scene aggregates."""
    key = [i for i, n in enumerate(names)
           if n.endswith(("_mean", "_p5", "_p50", "_p95", "_lo1", "_hi3")) and not n.startswith("d")]
    parts, pn = [X], list(names)
    for j in range(nidx.shape[1]):
        side = f"{'p' if j < K_NEIGH else 'n'}{j % K_NEIGH + 1}"
        parts.append(X[nidx[:, j]][:, key] - X[:, key])
        pn += [f"{side}_diff_{names[i]}" for i in key]
    parts.append(ngap)
    pn += [f"gap{j}" for j in range(ngap.shape[1])]
    has = (ngap < MAX_GAP_H).sum(1, keepdims=True).astype(np.float32)
    parts.append(has)
    pn.append("n_neighbours")
    # scene aggregates (every tile of the same scene, the tile itself included)
    df = pd.DataFrame(X[:, key], columns=[names[i] for i in key])
    df["sid"] = sid
    g = df.groupby("sid")
    for fn in ["mean", "min", "max", "std"]:
        a = g.transform(fn).fillna(0).values.astype(np.float32)
        parts.append(a)
        pn += [f"scene_{fn}_{names[i]}" for i in key]
    cnt = pd.Series(sid).map(pd.Series(sid).value_counts()).values[:, None].astype(np.float32)
    parts.append(cnt)
    pn.append("scene_ntiles")
    return np.concatenate(parts, 1), pn


def fit_predict(objective, Xtr, ytr, Xva, yva, Xte):
    if lgb is not None:
        params = dict(objective=objective, learning_rate=0.03, num_leaves=63, min_child_samples=30,
                      feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                      n_estimators=4000, verbose=-1, random_state=SEED, n_jobs=-1)
        if objective == "tweedie":
            params["tweedie_variance_power"] = 1.3
        m = lgb.LGBMRegressor(**params)
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="rmse",
              callbacks=[lgb.early_stopping(200, verbose=False)])
        return m.predict(Xva), m.predict(Xte), m.best_iteration_
    loss = "poisson" if objective == "tweedie" else "squared_error"
    m = HistGradientBoostingRegressor(loss=loss, learning_rate=0.05, max_iter=500,
                                      early_stopping=True, random_state=SEED)
    m.fit(Xtr, ytr)
    return m.predict(Xva), m.predict(Xte), m.n_iter_


def main():
    root = data_root()
    tr, te, test_raw, allt, X, names = build_base(root)
    ntr = len(tr)
    y = tr["y"].values
    folds = make_folds(tr)
    nidx, ngap = temporal_neighbours(allt)
    sid = scene_groups(allt)

    # real neighbours for prediction; some training rows lose theirs so the
    # model also learns the "no neighbour frames" case (the scrambled test scenes)
    rng = np.random.default_rng(SEED)
    drop = np.zeros(len(allt), bool)
    drop[:ntr] = rng.random(ntr) < NEIGH_DROP
    nidx_tr, ngap_tr = nidx.copy(), ngap.copy()
    nidx_tr[drop] = np.arange(len(allt))[drop, None]
    ngap_tr[drop] = MAX_GAP_H
    Xa, fn = add_context(X, names, nidx_tr, ngap_tr, sid)   # training version
    Xb, _ = add_context(X, names, nidx, ngap, sid)          # honest version (val + test)
    print(f"{Xa.shape[1]} features, {ntr} train rows, {len(te)} test rows")

    for objective in ["regression", "tweedie"]:
        t0 = time.time()
        oof = np.zeros(ntr)
        tst = np.zeros(len(te))
        for f in range(folds.max() + 1):
            trn, val = folds != f, folds == f
            pv, pt, it = fit_predict(objective, Xa[:ntr][trn], y[trn], Xb[:ntr][val], y[val], Xb[ntr:])
            oof[val] = np.clip(pv, 0, None)
            tst += np.clip(pt, 0, None) / (folds.max() + 1)
            print(f"  {objective} fold {f}: rmse {rmse(oof[val], y[val]):.4f}  iters {it}")
        name = "gbm_l2" if objective == "regression" else "gbm_tweedie"
        print(f"{name}: OOF RMSE {rmse(oof, y):.4f}  ({time.time() - t0:.0f}s)")
        save_preds(name, oof[:, None], tst[:, None], ["amount"], f"oof_rmse={rmse(oof, y):.4f}")


if __name__ == "__main__":
    main()
