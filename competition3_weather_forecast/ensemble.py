"""ensemble.py - combine every model in preds/ into the final submission.

Level-2 inputs per tile:
  * every model's outputs (and the combinations p*amount, rate*coverage)
  * the same predictions for the tile in the neighbouring frames and the
    average over the whole scene (rain is persistent and spatially coherent,
    so smoothing over time / space removes noise)
Candidates, all scored with the SAME week-based folds as the base models:
  A  best single model (with a linear calibration)
  B  non-negative linear blend
  C  LightGBM stacker on all of the above
  D  average of B and C
The one with the lowest out-of-fold RMSE writes submission/submission_final.csv.

Usage:  python ensemble.py /workspace/comp3
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from common import (K_NEIGH, MAX_GAP_H, PRED_DIR, SEED, data_root, load_tables, make_folds, rmse,
                    scene_groups, temporal_neighbours)

try:
    import lightgbm as lgb
except ImportError:
    lgb = None
    from sklearn.ensemble import HistGradientBoostingRegressor

NEIGH_DROP = 0.15


def load_models(ntr, nte):
    cols, oof, tst, info = [], [], [], []
    files = sorted(f for f in glob.glob(os.path.join(PRED_DIR, "*.npz"))
                   if not os.path.basename(f).startswith("_part_"))
    if not files:
        sys.exit("no prediction files in preds/ - run gbm.py / train_cnn.py first")
    for f in files:
        z = np.load(f)
        name = os.path.basename(f)[:-4]
        o, t, c = z["oof"], z["test"], list(z["cols"])
        if o.shape[0] != ntr or t.shape[0] != nte:
            print(f"  skip {name}: made for a different data set")
            continue
        add_o, add_t, add_c = [], [], []
        if c == ["amount"]:
            add_o, add_t, add_c = [o[:, 0]], [t[:, 0]], ["amount"]
        else:
            g = {k: i for i, k in enumerate(c)}
            for X, out in ((o, add_o), (t, add_t)):
                pr = np.clip(X[:, g["p"]], 0, 1)
                amt_log = np.expm1(np.clip(X[:, g["logamt"]], 0, None))
                rc = np.expm1(np.clip(X[:, g["lograte"]], 0, None)) * np.expm1(np.clip(X[:, g["logcov"]], 0, None))
                out += [np.clip(X[:, g["amount"]], 0, None), pr * amt_log, pr * rc, pr, X[:, g["logamt"]]]
            add_c = ["amount", "p_x_amt", "p_x_rate_cov", "p", "logamt"]
        for a, b, cc in zip(add_o, add_t, add_c):
            oof.append(a)
            tst.append(b)
            cols.append(f"{name}:{cc}")
        info.append(f"{name}: {str(z['info'])}")
    return np.stack(oof, 1), np.stack(tst, 1), cols, info


def context(P, cols, nidx, ngap, sid):
    """neighbour-frame and scene averages of the 'amount-like' columns."""
    key = [i for i, c in enumerate(cols) if c.endswith(("amount", "p_x_amt", "p_x_rate_cov"))]
    parts, names = [P], list(cols)
    K = K_NEIGH
    w = (ngap < MAX_GAP_H).astype(np.float32)
    for side, sl in (("prev", slice(0, K)), ("next", slice(K, 2 * K))):
        for j in range(K):
            col = sl.start + j
            parts.append(P[nidx[:, col]][:, key])
            names += [f"{side}{j + 1}:{cols[i]}" for i in key]
    # gap-weighted mean of all neighbours (self when none)
    wn = w / (1.0 + ngap)
    num = sum(P[nidx[:, j]][:, key] * wn[:, j:j + 1] for j in range(2 * K))
    den = wn.sum(1, keepdims=True)
    parts.append(np.where(den > 0, num / np.maximum(den, 1e-6), P[:, key]))
    names += [f"nbr_mean:{cols[i]}" for i in key]
    df = pd.DataFrame(P[:, key])
    df["sid"] = sid
    g = df.groupby("sid")
    for fn in ("mean", "max"):
        parts.append(g.transform(fn).values.astype(np.float32))
        names += [f"scene_{fn}:{cols[i]}" for i in key]
    parts += [ngap, w.sum(1, keepdims=True)]
    names += [f"gap{j}" for j in range(2 * K)] + ["n_neighbours"]
    return np.concatenate(parts, 1).astype(np.float32), names


def gbm_fit(Xtr, ytr, Xva=None, yva=None, n_iter=None):
    if lgb is not None:
        m = lgb.LGBMRegressor(objective="regression", learning_rate=0.02, num_leaves=15,
                              min_child_samples=50, feature_fraction=0.7, bagging_fraction=0.8,
                              bagging_freq=1, lambda_l2=5.0, n_estimators=n_iter or 3000,
                              verbose=-1, random_state=SEED)
        if Xva is not None:
            m.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[lgb.early_stopping(200, verbose=False)])
            return m, m.best_iteration_
        m.fit(Xtr, ytr)
        return m, n_iter
    m = HistGradientBoostingRegressor(learning_rate=0.05, max_iter=n_iter or 300, random_state=SEED)
    m.fit(Xtr, ytr)
    return m, m.n_iter_


def main():
    root = data_root()
    tr, te, test_raw, allt = load_tables(root)
    ntr, nte = len(tr), len(te)
    y = tr["y"].values
    folds = make_folds(tr)
    nf = folds.max() + 1
    Po, Pt, cols, info = load_models(ntr, nte)
    print(f"{len(info)} models, {len(cols)} columns")
    for s in info:
        print("  " + s)

    nidx, ngap = temporal_neighbours(allt)
    sid = scene_groups(allt)
    P = np.concatenate([Po, Pt]).astype(np.float32)
    rng = np.random.default_rng(SEED)
    drop = np.zeros(len(allt), bool)
    drop[:ntr] = rng.random(ntr) < NEIGH_DROP
    nidx_d, ngap_d = nidx.copy(), ngap.copy()
    nidx_d[drop] = np.arange(len(allt))[drop, None]
    ngap_d[drop] = MAX_GAP_H
    Xa, names = context(P, cols, nidx_d, ngap_d, sid)    # training version
    Xb, _ = context(P, cols, nidx, ngap, sid)            # honest version

    amount_cols = [i for i, c in enumerate(cols) if c.endswith(("amount", "p_x_amt", "p_x_rate_cov"))]
    results = {}

    # A: best single column, calibrated with y ~ a*x (fit inside the folds)
    best = None
    lines = []
    for i in amount_cols:
        o = np.zeros(ntr)
        for f in range(nf):
            t, v = folds != f, folds == f
            a = (Po[t, i] @ y[t]) / max(Po[t, i] @ Po[t, i], 1e-9)
            o[v] = a * Po[v, i]
        r = rmse(o, y)
        lines.append(f"| {cols[i]} | {rmse(Po[:, i], y):.4f} | {r:.4f} |")
        if best is None or r < best[0]:
            best = (r, i, o)
    a_all = (Po[:, best[1]] @ y) / (Po[:, best[1]] @ Po[:, best[1]])
    results["A_best_single"] = (best[0], best[2], np.clip(a_all * Pt[:, best[1]], 0, None))

    # B: non-negative linear blend of amount-like columns + their neighbour means
    lin = amount_cols + [names.index(f"nbr_mean:{cols[i]}") for i in amount_cols]
    oB = np.zeros(ntr)
    for f in range(nf):
        t, v = folds != f, folds == f
        w, _ = nnls(Xa[:ntr][t][:, lin].astype(np.float64), y[t])
        oB[v] = Xb[:ntr][v][:, lin] @ w
    wB, _ = nnls(Xa[:ntr][:, lin].astype(np.float64), y)
    tB = Xb[ntr:][:, lin] @ wB
    results["B_nnls_blend"] = (rmse(oB, y), oB, np.clip(tB, 0, None))
    blend_w = sorted(((wB[k], names[j]) for k, j in enumerate(lin) if wB[k] > 1e-4), reverse=True)

    # C: LightGBM stacker
    oC = np.zeros(ntr)
    iters = []
    for f in range(nf):
        t, v = folds != f, folds == f
        m, it = gbm_fit(Xa[:ntr][t], y[t], Xb[:ntr][v], y[v])
        oC[v] = np.clip(m.predict(Xb[:ntr][v]), 0, None)
        iters.append(it)
    m, _ = gbm_fit(Xa[:ntr], y, n_iter=int(np.mean(iters) * 1.1) + 1)
    tC = np.clip(m.predict(Xb[ntr:]), 0, None)
    results["C_lgbm_stack"] = (rmse(oC, y), oC, tC)

    # D: average of B and C
    results["D_avg_B_C"] = (rmse((oB + oC) / 2, y), (oB + oC) / 2, (results["B_nnls_blend"][2] + tC) / 2)

    # ---- robust candidates: nothing fitted to the target except 1-2 settings ----
    # E: best raw column as it is
    raw = sorted((rmse(Po[:, i], y), i) for i in amount_cols)
    results["E_best_single_raw"] = (raw[0][0], Po[:, raw[0][1]], np.clip(Pt[:, raw[0][1]], 0, None))
    # F: plain average of the best column of each of the m best models
    best_per_model = {}
    for r, i in raw:
        best_per_model.setdefault(cols[i].split(":")[0], (r, i))
    ranked = sorted(best_per_model.values())
    bestF = None
    for m in range(2, len(ranked) + 1):
        ids = [i for _, i in ranked[:m]]
        o, t = Po[:, ids].mean(1), Pt[:, ids].mean(1)
        if bestF is None or rmse(o, y) < bestF[0]:
            bestF = (rmse(o, y), o, t, m, [cols[i] for i in ids])
    if bestF is not None:
        results[f"F_mean_top{bestF[3]}"] = (bestF[0], bestF[1], np.clip(bestF[2], 0, None))

    # G: blend the best of E/F with the same tile's prediction in neighbouring frames
    def nbr_mean(v):
        wn = (ngap < MAX_GAP_H).astype(np.float64) / (1.0 + ngap)
        num = sum(v[nidx[:, j]] * wn[:, j] for j in range(nidx.shape[1]))
        den = wn.sum(1)
        return np.where(den > 0, num / np.maximum(den, 1e-9), v)
    base_key = min([k for k in results if k[0] in "EF"], key=lambda k: results[k][0])
    v_all = np.concatenate([results[base_key][1], results[base_key][2]])
    nb = nbr_mean(v_all)
    bestG = None
    for w in (0.1, 0.2, 0.3, 0.4, 0.5):
        s = (1 - w) * v_all + w * nb
        r = rmse(s[:ntr], y)
        if bestG is None or r < bestG[0]:
            bestG = (r, s, w)
    results[f"G_{base_key[:1]}_smooth_w{bestG[2]}"] = (bestG[0], bestG[1][:ntr], np.clip(bestG[1][ntr:], 0, None))

    pick = min(results, key=lambda k: results[k][0])
    fold_lines = " ".join(f"{rmse(results[pick][1][folds == f], y[folds == f]):.4f}" for f in range(nf))
    print(f"picked {pick}: OOF {results[pick][0]:.4f}; per fold {fold_lines}")
    if bestF is not None:
        print(f"F uses: {bestF[4]}")
    final = np.clip(results[pick][2], 0, None)
    assert len(final) == nte and np.isfinite(final).all()

    os.makedirs("submission", exist_ok=True)
    sub = pd.DataFrame({"Image": test_raw["Image"].values, "Rain_amount": final})
    out = "submission/submission_final.csv"
    sub.to_csv(out, index=False, float_format="%.6f")

    anon = ~allt["scene"].iloc[ntr:].str.isdigit().values
    with open("results_final.md", "w") as fh:
        fh.write("# Competition 3 - final ensemble\n\n")
        fh.write(f"Cross-validation: {nf} folds by calendar week (same folds for every model), {ntr} training tiles.\n")
        fh.write(f"Constant-mean baseline OOF RMSE: {rmse(np.full(ntr, y.mean()), y):.4f}\n\n")
        fh.write("## Base models\n\n" + "\n".join(f"- {s}" for s in info) + "\n\n")
        fh.write("| column | raw OOF RMSE | calibrated OOF RMSE |\n|---|---|---|\n" + "\n".join(lines) + "\n\n")
        fh.write("## Level-2 candidates (OOF RMSE)\n\n| candidate | OOF RMSE |\n|---|---|\n")
        for k, v in results.items():
            fh.write(f"| {k}{' (picked)' if k == pick else ''} | {v[0]:.4f} |\n")
        if bestF is not None:
            fh.write(f"\nF averages: {', '.join(bestF[4])}\n")
        fh.write(f"Picked {pick}; per-fold RMSE: {fold_lines}\n")
        fh.write("\nNNLS blend weights: " + ", ".join(f"{n} {w:.3f}" for w, n in blend_w) + "\n\n")
        fh.write(f"Submission: {out}, {len(sub)} rows ({anon.sum()} from the scrambled-name test scenes), "
                 f"mean {final.mean():.4f}, max {final.max():.3f}, share > 0.01: {(final > 0.01).mean():.1%}\n")
    print(open("results_final.md").read())
    print(f"wrote {out}: {len(sub)} rows, picked {pick}")


if __name__ == "__main__":
    main()
