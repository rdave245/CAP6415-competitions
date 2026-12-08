"""
final.py - pick the final submission. CPU only, uses the features cached by run_all.py (run that first).

  python final.py /workspace/data

1. Per-backbone multinomial logistic regression -> average class probabilities -> median / expected-value decode.
2. The run_all.py NNLS ensemble (cache/run_all_results.npz).
3. 50/50 blends of the two.
All candidates are scored on out-of-fold (OOF) predictions for the same 424 training images; the lowest OOF MAE wins.
Writes submission_final.csv and results_final.md (paste the table into README.md).
"""
import os, glob, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error
from common import roots_from_argv, load_data, write_submission

SEED = 42
train, test_full, test, paths, info = load_data(roots_from_argv())
n = len(train)
names = list(train.Image) + list(test.Image)

F = {}
for fn in sorted(glob.glob("cache/*_c*.npz")):
    z = np.load(fn, allow_pickle=False)
    if "names" not in z.files or list(z["names"]) != names:
        raise SystemExit(f"{fn} does not match the current images - rerun run_all.py first.")
    F.update({k: z[k] for k in z.files if k.endswith("_emb")})
keys = sorted(F)
if not keys:
    raise SystemExit("No cached features in ./cache - run run_all.py first (from this same folder).")
print("feature sets:", keys)

y = train.Age.values.astype(int); U = np.unique(y); yi = np.searchsorted(U, y); K = len(U)
splits = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED).split(np.zeros(n), yi))
CS = (0.01, 0.03, 0.1)


def fitprob(Xtr, ytr, Xte, C):
    sc = StandardScaler().fit(Xtr)
    m = LogisticRegression(C=C, max_iter=3000).fit(sc.transform(Xtr), ytr)
    P = np.zeros((len(Xte), K)); P[:, m.classes_] = m.predict_proba(sc.transform(Xte))
    return P


def job(k, C, si):
    tr, va = splits[si]
    return k, C, si, fitprob(F[k][:n][tr], yi[tr], F[k][:n][va], C)


dec_med = lambda P: U[(np.cumsum(P, 1) >= 0.5).argmax(1)]
dec_ev = lambda P: P @ U
snap = lambda a: U[np.abs(np.asarray(a)[:, None] - U[None]).argmin(1)]
mae = lambda p: mean_absolute_error(y, p)
geo = lambda Ps: (lambda G: G / G.sum(1, keepdims=True))(np.exp(np.mean([np.log(p + 1e-9) for p in Ps], 0)))

print("fitting OOF probability models ...")
res = Parallel(n_jobs=-1)(delayed(job)(k, C, si) for k in keys for C in CS for si in range(len(splits)))
oof = {(k, C): np.zeros((n, K)) for k in keys for C in CS}; cnt = np.zeros(n)
for k, C, si, P in res:
    oof[(k, C)][splits[si][1]] += P
for _, va in splits:
    cnt[va] += 1
for key in oof:
    oof[key] /= cnt[:, None]

best = {}
for k in keys:
    scores = {C: mae(dec_med(oof[(k, C)])) for C in CS}
    best[k] = min(scores, key=scores.get)
    print(f"{k:16s} " + "  ".join(f"C={C}: {s:.3f}" for C, s in scores.items()) + f"   -> C={best[k]}")
single = {k: mae(dec_med(oof[(k, best[k])])) for k in keys}
order = sorted(keys, key=single.get)

# test-set probabilities, final models fit on all training images
Ptest = {k: fitprob(F[k][:n], yi, F[k][n:], best[k]) for k in keys}

# ---- candidates: (OOF predictions, test predictions)
cands = {}
for name, ks in {"all": keys, "top4": order[:4], "top3": order[:3]}.items():
    for pn, comb in (("mean", lambda Ps: np.mean(Ps, 0)), ("geo", geo)):
        Po, Pt = comb([oof[(k, best[k])] for k in ks]), comb([Ptest[k] for k in ks])
        cands[f"prob {name}/{pn}/median"] = (dec_med(Po), dec_med(Pt))
        cands[f"prob {name}/{pn}/ev"] = (dec_ev(Po), dec_ev(Pt))
        cands[f"prob {name}/{pn}/ev+snap"] = (snap(dec_ev(Po)), snap(dec_ev(Pt)))

ra_fn = "cache/run_all_results.npz"
if os.path.exists(ra_fn):
    z = np.load(ra_fn, allow_pickle=False)
    if list(z["names"]) == list(test.Image) and len(z["oof"]) == n:
        cands["run_all ensemble"] = (z["oof"], z["test"])
        cands["run_all ensemble+snap"] = (snap(z["oof"]), snap(z["test"]))
        prob_only = {k: v for k, v in cands.items() if k.startswith("prob") and not k.endswith("snap") and "median" not in k}
        bp = min(prob_only, key=lambda k: mae(prob_only[k][0]))
        bo, bt = (z["oof"] + prob_only[bp][0]) / 2, (z["test"] + prob_only[bp][1]) / 2
        cands[f"blend run_all + {bp}"] = (bo, bt)
        cands[f"blend run_all + {bp} +snap"] = (snap(bo), snap(bt))
    else:
        print("run_all_results.npz is from an older image list - rerun run_all.py to include the ensemble")
else:
    print("no cache/run_all_results.npz - run run_all.py first to include the ensemble")

lo, hi = y.min(), y.max()
scores = {k: mae(np.clip(o, lo, hi)) for k, (o, _) in cands.items()}
ranked = sorted(scores, key=scores.get)
print("\nOOF MAE (lower is better):")
for k in ranked:
    print(f"  {scores[k]:.3f}  {k}")

choice = ranked[0]
pred = np.clip(cands[choice][1], lo, hi)
print(f"\nCHOSEN: {choice}  (OOF MAE {scores[choice]:.3f})")
write_submission(test_full, test.Image, pred, np.median(y), "submission_final.csv")

with open("results_final.md", "w") as f:
    f.write(f"Test images predicted by the model: {len(test)} of {len(test_full)}\n\n")
    f.write("| Candidate | OOF MAE |\n|---|---|\n")
    for k in ranked[:10]:
        f.write(f"| {k}{' **(final)**' if k == choice else ''} | {scores[k]:.3f} |\n")
    f.write("\nBest single backbone (probability model, median decode): "
            + ", ".join(f"{k} {single[k]:.3f}" for k in order) + "\n")
print("wrote results_final.md")
