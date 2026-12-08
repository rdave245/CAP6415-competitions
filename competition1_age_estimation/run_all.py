"""
CAP6415 - Generative Prompt Age Estimation  (v2)
Frozen CLIP / SigLIP / DINOv2 embeddings (full image + center-crop views, flip TTA, cached)
+ zero-shot age-prompt similarity features
-> Ridge / SVR / KernelRidge / classification (expected-value) heads
-> repeated K-fold out-of-fold predictions -> NNLS ensemble -> optional snap to the label grid.

RunPod / Kaggle (GPU):  python run_all.py /workspace/data      -> submission.csv
(the Dec 7 test-set zip must be unzipped somewhere under /workspace/data, or passed as a 2nd folder)
Features are cached in ./cache, so re-runs only redo the cheap modelling part.
"""
import os, glob, random, numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.model_selection import RepeatedKFold
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.svm import SVR
from sklearn.kernel_ridge import KernelRidge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error
from scipy.optimize import nnls
from transformers import AutoModel, AutoProcessor, AutoImageProcessor, CLIPModel, CLIPProcessor

SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
CACHE = "cache"; os.makedirs(CACHE, exist_ok=True)

# ------------------------------------------------------------------ data
from common import roots_from_argv, load_data, write_submission
ROOT = roots_from_argv()
train, test_full, test, paths, info = load_data(ROOT)
y = train.Age.values.astype(float); n = len(train)
U = np.unique(y)
print(f"{len(U)} unique ages | range {y.min():.0f}-{y.max():.0f}")
print("baseline MAE (predict median):", round(float(np.mean(np.abs(y - np.median(y)))), 3))
if info["miss_tr"]:
    raise SystemExit("Training images missing on disk - re-download/unzip the full dataset.")
if info["conflicts"]:
    raise SystemExit("Some test filenames exist twice with different content - run verify_data.py and fix first.")
if info["miss_te"]:
    print(f"WARNING: {len(info['miss_te'])} test images still missing (e.g. {info['miss_te'][:3]}). "
          "Did you unzip the Dec 7 test-set zip under the data folder? Those rows get the training median.")

AGES = list(range(1, 91))
PROMPTS = [f"a photo of a {a} year old person" for a in AGES]


def load(names, flip=False, crop=1.0):
    out = []
    for nme in names:
        im = Image.open(paths[nme]).convert("RGB")
        if crop < 1.0:
            w, h = im.size; cw, ch = int(w * crop), int(h * crop)
            l, t = (w - cw) // 2, (h - ch) // 2
            im = im.crop((l, t, l + cw, t + ch))
        out.append(im.transpose(Image.FLIP_LEFT_RIGHT) if flip else im)
    return out


def T(o):
    """transformers>=5 returns an output object from get_*_features; 4.x returns a tensor."""
    return o if torch.is_tensor(o) else o.pooler_output


def l2(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


@torch.no_grad()
def extract(kind, name, names, crop, bs=16):
    tag = f"{kind}_c{crop}"
    fn = f"{CACHE}/{tag}.npz"
    if os.path.exists(fn):
        z = np.load(fn, allow_pickle=False)
        if "names" in z.files and list(z["names"]) == list(names):
            return {k: z[k] for k in z.files if k != "names"}
        print(f"cache {fn} was built for a different image list -> re-extracting")
    if kind in ("clip", "clipH"):
        model = CLIPModel.from_pretrained(name).to(DEV).half().eval(); proc = CLIPProcessor.from_pretrained(name)
    elif kind in ("siglip", "siglip2"):
        model = AutoModel.from_pretrained(name).to(DEV).half().eval(); proc = AutoProcessor.from_pretrained(name)
    else:
        model = AutoModel.from_pretrained(name).to(DEV).half().eval(); proc = AutoImageProcessor.from_pretrained(name)
    views = []
    for flip in (False, True):
        feats = []
        for i in range(0, len(names), bs):
            px = proc(images=load(names[i:i + bs], flip, crop), return_tensors="pt")["pixel_values"].to(DEV).half()
            if kind != "dino":
                f = T(model.get_image_features(pixel_values=px))
            else:
                h = model(pixel_values=px).last_hidden_state
                f = torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)
            feats.append(f.float().cpu().numpy())
        views.append(np.concatenate(feats))
    emb = l2(l2(views[0]) + l2(views[1]))
    res = {f"{tag}_emb": emb}
    if kind != "dino":
        kw = dict(padding="max_length", max_length=64) if kind.startswith("siglip") else dict(padding=True)
        t = proc(text=PROMPTS, return_tensors="pt", **kw).to(DEV)
        TX = l2(T(model.get_text_features(**{k: v for k, v in t.items() if k in ("input_ids", "attention_mask")})).float().cpu().numpy())
        res[f"{tag}_txt"] = emb @ TX.T * 100
    np.savez(fn, names=np.array(names), **res)
    del model; torch.cuda.empty_cache()
    return res


EXTRACTORS = [("clip", "openai/clip-vit-large-patch14", 1.0), ("clip", "openai/clip-vit-large-patch14", 0.7),
              ("siglip", "google/siglip-so400m-patch14-384", 1.0), ("siglip", "google/siglip-so400m-patch14-384", 0.7),
              # v3 additions: stronger / different backbones (each is skipped automatically if it fails to load)
              ("siglip2", "google/siglip2-so400m-patch14-384", 0.7),
              ("clipH", "laion/CLIP-ViT-H-14-laion2B-s32B-b79K", 0.7),
              ("dino", "facebook/dinov2-large", 1.0), ("dino", "facebook/dinov2-large", 0.7)]
allnames = list(train.Image) + list(test.Image)
F = {}
for kind, name, crop in EXTRACTORS:
    try:
        F.update(extract(kind, name, allnames, crop)); print("features ok:", kind, crop)
    except Exception as e:
        print("SKIP", kind, crop, "->", e)
if not F:
    raise SystemExit("No features could be extracted - check the SKIP messages above (internet / transformers version).")
embs = [v for k, v in F.items() if k.endswith("_emb")]
if len(embs) > 1:
    F["concat_emb"] = np.hstack(embs)

# ------------------------------------------------------------------ heads
class ClsReg:
    """Classify the prompt age, decode as expected value or median."""
    def __init__(self, C, mode):
        self.C, self.mode = C, mode
    def fit(self, X, yy):
        self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(C=self.C, max_iter=3000).fit(self.sc.transform(X), yy.astype(int))
        return self
    def predict(self, X):
        p = self.m.predict_proba(self.sc.transform(X)); cls = self.m.classes_.astype(float)
        return p @ cls if self.mode == "ev" else cls[(np.cumsum(p, 1) >= 0.5).argmax(1)]


def heads():
    for C in (3, 10, 30):
        yield f"svr_C{C}", lambda C=C: make_pipeline(StandardScaler(), SVR(C=C, epsilon=1.0, gamma="scale"))
    for a in (0.3, 1, 3, 10):
        yield f"ridge_a{a}", lambda a=a: make_pipeline(StandardScaler(), Ridge(alpha=a))
    for a in (0.05, 0.2):
        yield f"krr_a{a}", lambda a=a: make_pipeline(StandardScaler(), KernelRidge(alpha=a, kernel="rbf"))
    if len(U) <= 40:
        for C in (0.01, 0.05):
            for mode in ("ev", "med"):
                yield f"cls_C{C}_{mode}", lambda C=C, mode=mode: ClsReg(C, mode)


rkf = RepeatedKFold(n_splits=5, n_repeats=3, random_state=SEED)
cands = {}
for fname, X in F.items():
    Xtr, Xte = X[:n], X[n:]
    for hname, mk in heads():
        oof = np.zeros(n); cnt = np.zeros(n)
        for tr, va in rkf.split(Xtr):
            m = mk().fit(Xtr[tr], y[tr]); oof[va] += m.predict(Xtr[va]); cnt[va] += 1
        oof /= cnt
        mae = mean_absolute_error(y, np.clip(oof, y.min(), y.max()))
        cands[f"{fname}|{hname}"] = (mae, oof, mk().fit(Xtr, y).predict(Xte))
        print(f"{fname:16s} {hname:14s} CV-MAE {mae:.3f}")

# best head per feature set, then NNLS stack on OOF predictions
best = {}
for k, v in cands.items():
    f = k.split("|")[0]
    if f not in best or v[0] < cands[best[f]][0]:
        best[f] = k
keys = list(best.values())
O = np.stack([cands[k][1] for k in keys], 1); P = np.stack([cands[k][2] for k in keys], 1)
w, _ = nnls(O, y); w /= w.sum()
lo, hi = y.min(), y.max()
ens_oof = np.clip(O @ w, lo, hi); pred = np.clip(P @ w, lo, hi)
print("weights:", {k: round(float(x), 3) for k, x in zip(keys, w) if x > 0})
print(f"ENSEMBLE CV-MAE {mean_absolute_error(y, ens_oof):.3f} | best single {min(cands[k][0] for k in keys):.3f}")

# snap to label grid if it helps out-of-fold
snap = lambda a: U[np.abs(a[:, None] - U[None]).argmin(1)]
m_raw, m_snap = mean_absolute_error(y, ens_oof), mean_absolute_error(y, snap(ens_oof))
print(f"raw {m_raw:.3f} vs snapped-to-grid {m_snap:.3f}")
if len(U) <= 40 and m_snap < m_raw:
    pred = snap(pred); print("-> using snapped predictions")

write_submission(test_full, test.Image, pred, np.median(y), "submission.csv")
# keep OOF + test predictions so final.py can compare / blend honestly on the same training rows
np.savez(f"{CACHE}/run_all_results.npz", oof=ens_oof, test=np.clip(P @ w, lo, hi),
         names=np.array(list(test.Image)), weights=w, keys=np.array(keys))
