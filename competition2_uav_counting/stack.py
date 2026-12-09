"""stack.py - combine detector counts and counting networks into the final vehicle / people counts.

Candidates (all scored with the same 5 sequence folds as the networks, mean MAE over both columns):
  det_cal   detector count above a threshold x a factor (threshold and factor chosen inside the folds)
  cnn       each counting network, and the average of all networks
  gbm_det   LightGBM (L1 objective) on the ~130 detector features
  gbm_all   LightGBM on detector features + network predictions
  blend     average of gbm_all and the network average
The lowest cross-validated MAE writes submission/submission_<tag>.csv (header of sample-solution.csv).
Test images that are not available yet get the training median and are reported.

Usage: python stack.py /workspace/comp2/data --det y11x --tag v1
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from common2 import CACHE, PRED_DIR, SEED, TARGETS, load_tables, make_folds

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--det", default="y11x")
p.add_argument("--tag", default="v1")
p.add_argument("--final", action="store_true", help="refuse to write unless all test images have real predictions")
a = p.parse_args()

tr, te, ss = load_tables(a.root)
ntr, nte = len(tr), len(te)
Y = tr[TARGETS].values.astype(float)
folds = make_folds(tr); nf = folds.max() + 1
Ds, fn = [], []
for k, tag in enumerate(a.det.split(",")):
    z = np.load(os.path.join(CACHE, f"det_{tag}.npz"), allow_pickle=True)
    f_ = list(z["fnames"]); dmap = dict(zip(z["names"], z["feats"]))
    Ds.append(np.array([dmap.get(n, np.full(len(f_), np.nan)) for n in list(tr.Image) + list(te.Image)], np.float32))
    fn += f_ if k == 0 else [f"{tag}:{x}" for x in f_]      # first detector keeps plain names (used by det_cal)
D = np.concatenate(Ds, 1)
avail = ~np.isnan(D[ntr:]).any(1)
print(f"detector features: {len(fn)} | train rows {np.isfinite(D[:ntr, 0]).sum()}/{ntr} | test rows {avail.sum()}/{nte}")

nets = {}
for f in sorted(glob.glob(os.path.join(PRED_DIR, "*.npz"))):
    zz = np.load(f); o, t = zz["oof"], zz["test"]
    if len(o) != ntr: continue
    nm = os.path.basename(f)[:-4]
    nets[nm] = (np.stack([(o[:, 0] + o[:, 2]) / 2, (o[:, 1] + o[:, 3]) / 2], 1),
                np.stack([(t[:, 0] + t[:, 2]) / 2, (t[:, 1] + t[:, 3]) / 2], 1), str(zz["info"]))
blend_parts = ""
print("networks:", {k: v[2] for k, v in nets.items()})
mae = lambda P, idx=slice(None): float(np.mean(np.abs(P[idx] - Y[idx])))
res = {}

# det_cal
TH = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
SC = np.arange(0.8, 3.01, 0.02)
cols = {"vehicles": ["car", "truck", "bus"], "people": ["person"]}
oo, tt = np.zeros((ntr, 2)), np.zeros((nte, 2))
for j, t in enumerate(TARGETS):
    cnt = np.stack([sum(D[:, fn.index(f"tiled_{c}_n{th}")] for c in cols[t]) for th in TH], 1)
    def fit(idx):
        e = np.abs(cnt[idx][:, :, None] * SC[None, None] - Y[idx, j, None, None]).mean(0)
        return np.unravel_index(e.argmin(), e.shape)
    for f in range(nf):
        i, k = fit(np.where(folds != f)[0]); v = folds == f
        oo[v, j] = cnt[:ntr][v, i] * SC[k]
    i, k = fit(np.arange(ntr)); tt[:, j] = cnt[ntr:, i] * SC[k]
    print(f"  det_cal {t}: threshold {TH[i]} x {SC[k]:.2f}")
res["det_cal"] = (oo, tt)

for k, (o, t, _) in nets.items():
    res[f"cnn_{k}"] = (o, t)
if len(nets) > 1:
    res["cnn_mean"] = (np.mean([v[0] for v in nets.values()], 0), np.mean([v[1] for v in nets.values()], 0))


def gbm(Xall, name, target="raw", base=None):
    """target raw: predict counts; log: predict log1p(counts) (L1 -> median, back-transformed);
    resid: predict counts minus a base prediction (base = (oof, test) of one model)."""
    o, t = np.zeros((ntr, 2)), np.zeros((nte, 2))
    for j in range(2):
        yj = Y[:, j]
        if target == "log":
            yj = np.log1p(Y[:, j])
        elif target == "resid":
            yj = Y[:, j] - base[0][:, j]
        for f in range(nf):
            trn, va = folds != f, folds == f
            if lgb is not None:
                m = lgb.LGBMRegressor(objective="l1", learning_rate=0.03, n_estimators=3000, num_leaves=31,
                                      min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                                      random_state=SEED, verbose=-1)
                m.fit(Xall[:ntr][trn], yj[trn], eval_set=[(Xall[:ntr][va], yj[va])], eval_metric="l1",
                      callbacks=[lgb.early_stopping(200, verbose=False)])
            else:
                m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, random_state=SEED).fit(Xall[:ntr][trn], yj[trn])
            o[va, j] = m.predict(Xall[:ntr][va]); t[:, j] += m.predict(Xall[ntr:]) / nf
        if target == "log":
            o[:, j], t[:, j] = np.expm1(o[:, j]), np.expm1(t[:, j])
        elif target == "resid":
            o[:, j] += base[0][:, j]; t[:, j] += base[1][:, j]
    res[name] = (np.clip(o, 0, None), np.clip(t, 0, None))


gbm(D, "gbm_det")
if nets:
    NN = np.concatenate([np.concatenate([v[0], v[1]]) for v in nets.values()], 1)
    gbm(np.concatenate([D, NN], 1), "gbm_all")
    gbm(np.concatenate([D, NN], 1), "gbm_all_log", target="log")
    try:   # CatBoost with MAE loss on the same inputs (kept only if it helps the blend)
        from catboost import CatBoostRegressor
        Xa = np.concatenate([D, NN], 1); o, t = np.zeros((ntr, 2)), np.zeros((nte, 2))
        for j in range(2):
            for f in range(nf):
                trn, va = folds != f, folds == f
                m = CatBoostRegressor(loss_function="MAE", iterations=800, depth=6, learning_rate=0.05, thread_count=4,
                                      random_seed=SEED, verbose=False, allow_writing_files=False)
                m.fit(Xa[:ntr][trn], Y[trn, j])
                o[va, j] = m.predict(Xa[:ntr][va]); t[:, j] += m.predict(Xa[ntr:]) / nf
        res["cat_all"] = (np.clip(o, 0, None), np.clip(t, 0, None))
    except ImportError:
        print("catboost not installed - skipped")
    best_net = min(nets, key=lambda k: mae(np.round(nets[k][0])))
    gbm(np.concatenate([D, NN], 1), "resid_" + best_net, target="resid", base=(nets[best_net][0], nets[best_net][1]))
    # video context: mean prediction of the OTHER images of the same video (names carry the video id).
    # Uses images only (never labels of the image itself); the scrambled test images have no video -> NaN.
    from common2 import sequence_id
    allnames = list(tr.Image) + list(te.Image)
    seq = np.array([sequence_id(n) if "_" in n else f"__solo{i}" for i, n in enumerate(allnames)])
    base = np.concatenate([NN, D[:, [fn.index("tiled_car_n0.25"), fn.index("tiled_person_n0.1")]]], 1)
    df = pd.DataFrame(base); df["seq"] = seq
    s_ = df.groupby("seq").transform("sum").values; n_ = df.groupby("seq")[0].transform("count").values[:, None]
    ctx = np.where(n_ > 1, (s_ - base) / np.maximum(n_ - 1, 1), np.nan).astype(np.float32)
    rng = np.random.default_rng(SEED); drop = np.zeros(len(seq), bool); drop[:ntr] = rng.random(ntr) < 0.15
    ctx_tr = ctx.copy(); ctx_tr[drop] = np.nan
    nseq = np.where(n_ > 1, n_ - 1, 0).astype(np.float32)
    Xc_eval = np.concatenate([D, NN, ctx, nseq], 1)
    Xc_train = np.concatenate([D, NN, ctx_tr, nseq], 1)
    o, t = np.zeros((ntr, 2)), np.zeros((nte, 2))
    for j in range(2):
        for f in range(nf):
            trn, va = folds != f, folds == f
            if lgb is not None:
                m = lgb.LGBMRegressor(objective="l1", learning_rate=0.03, n_estimators=3000, num_leaves=31,
                                      min_child_samples=20, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                                      random_state=SEED, verbose=-1)
                m.fit(Xc_train[:ntr][trn], Y[trn, j], eval_set=[(Xc_eval[:ntr][va], Y[va, j])], eval_metric="l1",
                      callbacks=[lgb.early_stopping(200, verbose=False)])
            else:
                m = HistGradientBoostingRegressor(loss="absolute_error", max_iter=500, random_state=SEED).fit(Xc_train[:ntr][trn], Y[trn, j])
            o[va, j] = m.predict(Xc_eval[:ntr][va]); t[:, j] += m.predict(Xc_eval[ntr:]) / nf
    res["gbm_all_ctx"] = (np.clip(o, 0, None), np.clip(t, 0, None))
    cm = res["cnn_mean"] if "cnn_mean" in res else res[f"cnn_{list(nets)[0]}"]
    res["blend"] = ((res["gbm_all"][0] + cm[0]) / 2, (res["gbm_all"][1] + cm[1]) / 2)

# per-column blend: weight w for a pair of candidates, chosen inside the folds by MAE (honest)
cands = [k for k in res if k.startswith(("gbm_all", "cnn_", "resid_", "cat_"))]
blend_parts = ""
if len(cands) >= 2:
    W = np.linspace(0, 1, 21)
    best_o, best_t = np.zeros((ntr, 2)), np.zeros((nte, 2))
    for j in range(2):
        sc = sorted(cands, key=lambda k: np.abs(res[k][0][:, j] - Y[:, j]).mean())[:3]
        pairs = [(x, y) for i_, x in enumerate(sc) for y in sc[i_ + 1:]]
        def err(idx, x, y, w):
            return np.abs(np.round(w * res[x][0][idx, j] + (1 - w) * res[y][0][idx, j]) - Y[idx, j]).mean()
        for f in range(nf):
            trn, va = np.where(folds != f)[0], np.where(folds == f)[0]
            x, y, w = min(((x, y, w) for x, y in pairs for w in W), key=lambda c: err(trn, *c))
            best_o[va, j] = w * res[x][0][va, j] + (1 - w) * res[y][0][va, j]
        x, y, w = min(((x, y, w) for x, y in pairs for w in W), key=lambda c: err(np.arange(ntr), *c))
        best_t[:, j] = w * res[x][1][:, j] + (1 - w) * res[y][1][:, j]
        print(f"  blend_opt {TARGETS[j]}: {w:.2f} x {x} + {1 - w:.2f} x {y}")
        blend_parts += x + y
    res["blend_opt"] = (best_o, best_t)
    # monotone calibration of blend_opt (fixes the pull-to-the-mean on crowded images), cross-fitted per fold
    from sklearn.isotonic import IsotonicRegression
    io, it = np.zeros((ntr, 2)), np.zeros((nte, 2))
    for j in range(2):
        for f in range(nf):
            trn, va = folds != f, folds == f
            ir = IsotonicRegression(out_of_bounds="clip").fit(best_o[trn, j], Y[trn, j])
            io[va, j] = ir.predict(best_o[va, j])
        ir = IsotonicRegression(out_of_bounds="clip").fit(best_o[:, j], Y[:, j])
        # beyond the largest training prediction keep the blend's own scale (no flat clipping of huge crowds)
        hi = best_o[:, j].max()
        it[:, j] = np.where(best_t[:, j] > hi, best_t[:, j] * ir.predict([hi])[0] / max(hi, 1e-9), ir.predict(best_t[:, j]))
    res["blend_opt_iso"] = (io, it)

print("\nOOF MAE (mean of vehicles and people; per column):")
lines = []
for k, (o, _) in sorted(res.items(), key=lambda kv: mae(np.round(kv[1][0]))):
    r = np.round(o)
    s = f"  {k:24s} {mae(r):.3f}   vehicles {np.abs(r[:, 0] - Y[:, 0]).mean():.3f}  people {np.abs(r[:, 1] - Y[:, 1]).mean():.3f}"
    print(s); lines.append(s)
pick = min(res, key=lambda k: mae(np.round(res[k][0])))
# test images without a video id (the professor's scrambled names) get the best candidate that does NOT use
# video context, judged on the same folds - context features would be missing for them.
noctx = [k for k in res if (not k.endswith("_ctx") and not k.startswith("blend_opt")) or (k.startswith("blend_opt") and "ctx" not in blend_parts)]
pick_noctx = min(noctx, key=lambda k: mae(np.round(res[k][0])))
print(f"-> picked {pick} for images with a video id; {pick_noctx} for images without (scrambled test names)")
solo = np.array(["_" not in n for n in te.Image])
pred = np.round(np.clip(np.where(solo[:, None], res[pick_noctx][1], res[pick][1]), 0, None))
med = np.median(Y, 0)
if a.final and not avail.all():
    raise SystemExit(f"STOP: {(~avail).sum()} test images have no prediction yet - final submission NOT written. "
                     "Run det_features.py and count_cnn.py --predict_only after adding the new images.")
if (~avail).any():
    print(f"WARNING: {(~avail).sum()} test images missing -> filled with the training median. DO NOT SUBMIT THIS FILE.")
pred[~avail] = med
out = pd.DataFrame({"Image": te.Image, "vehicles": pred[:, 0].astype(int), "people": pred[:, 1].astype(int)})
out = out[list(ss.columns)]
os.makedirs("submission", exist_ok=True)
path = f"submission/submission_{a.tag}.csv"
out.to_csv(path, index=False)
with open(f"results_{a.tag}.md", "w") as fh:
    fh.write(f"# Competition 2 - {a.tag}\n\n5 folds of whole video sequences, {ntr} training images. "
             f"Picked {pick} (images with video id) / {pick_noctx} (scrambled test images). "
             f"Median baseline MAE {mae(np.tile(med, (ntr, 1))):.3f}.\n\n```\n" + "\n".join(lines) + f"\n```\n\nPicked **{pick}**. "
             f"Test images predicted: {avail.sum()} of {nte} (missing ones got the training median).\n")
print(f"wrote {path}: {len(out)} rows, predicted {avail.sum()} of {nte} test images")
