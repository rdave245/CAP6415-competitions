"""common.py - shared helpers for Competition 3 (Weather Forecast from Satellite Images).

Everything that more than one script needs lives here:
  * finding train.csv / test.csv / the png files under the data folder
  * parsing the scene id into a timestamp (GOES naming: YYYYDDDHHMMSSs)
  * the cross-validation folds (whole weeks, so tiles from the same day never
    sit on both sides of a split)
  * temporal neighbours: the same tile position in the previous / next scenes
  * loading every image once into one array that is cached on disk
"""
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
NFOLD = 5
MAX_GAP_H = 6.0          # a neighbour frame further away than this is ignored
K_NEIGH = 2              # neighbours used on each side (prev1, prev2, next1, next2)
CACHE = "cache"
PRED_DIR = "preds"


# ----------------------------------------------------------------------------- paths
def data_root():
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "."
    if not os.path.isdir(root):
        sys.exit(f"data folder not found: {root}")
    return root


def find_file(root, name):
    hits = []
    for dirpath, _, files in os.walk(root):
        if name in files:
            hits.append(os.path.join(dirpath, name))
    if not hits:
        sys.exit(f"ERROR: {name} not found under {root}")
    return sorted(hits, key=len)[0]          # shortest path = the Kaggle copy


def index_pngs(root):
    """file name -> full path for every png under root."""
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            if f.lower().endswith(".png"):
                out.setdefault(f, os.path.join(dirpath, f))
    return out


# ----------------------------------------------------------------------------- tables
def scene_time(scene):
    s = pd.Series(scene, dtype="string")
    return pd.to_datetime(s.str[:4] + s.str[4:7] + s.str[7:13],
                          format="%Y%j%H%M%S", errors="coerce").values


def load_tables(root):
    """Returns (train, test, test_csv_as_read, allt).  allt = train rows then test rows, with
    the columns every script uses: image, scene, pos, time, is_test, y."""
    train = pd.read_csv(find_file(root, "train.csv"), encoding="utf-8-sig")
    test = pd.read_csv(find_file(root, "test.csv"), encoding="utf-8-sig")
    train.columns = [c.strip() for c in train.columns]
    test.columns = [c.strip() for c in test.columns]
    tr = pd.DataFrame({"image": train["image"].str.strip(), "y": train["rain_amount"].astype(float),
                       "rate": train["rainfall_rate_mm_h"].astype(float),
                       "cov": train["rain_coverage_pct"].astype(float)})
    te = pd.DataFrame({"image": test["Image"].str.strip()})
    for df in (tr, te):
        stem = df["image"].str.replace(".png", "", regex=False)
        df["scene"] = stem.str.split("_").str[0]
        df["pos"] = stem.str.split("_", n=1).str[1]
        df["time"] = scene_time(df["scene"])
    tr["is_test"] = False
    te["is_test"] = True
    allt = pd.concat([tr, te], ignore_index=True)
    return tr, te, test, allt


def make_folds(tr):
    """Fold id per training row: whole calendar weeks, dealt round-robin to the
    5 folds so each fold covers every season.  Same split for every model."""
    t0 = pd.Timestamp(tr["time"].min()).normalize()
    week = ((pd.to_datetime(tr["time"]) - t0).dt.days // 7).values
    return (week % NFOLD).astype(int)


# ----------------------------------------------------------------------------- neighbours
def temporal_neighbours(allt, k=K_NEIGH, max_gap_h=MAX_GAP_H):
    """For every row: index of the same tile position in the k previous and k
    next scenes (within max_gap_h), else its own index.  Also the gaps in hours
    (max_gap_h when there is no neighbour).  Rows without a timestamp (the
    scrambled test scenes) get themselves."""
    n = len(allt)
    idx = np.tile(np.arange(n)[:, None], (1, 2 * k))     # cols: p1..pk, n1..nk
    gap = np.full((n, 2 * k), max_gap_h, dtype=np.float32)
    has_t = ~pd.isna(allt["time"]).values
    sub = allt[has_t].copy()
    sub["_i"] = np.where(has_t)[0]
    sub = sub.sort_values(["pos", "time"])
    for _, g in sub.groupby("pos", sort=False):
        ii = g["_i"].values
        tt = pd.to_datetime(g["time"]).values.astype("datetime64[s]").astype(np.int64) / 3600.0
        m = len(ii)
        for j in range(1, k + 1):
            # previous j
            src = np.arange(j, m)
            d = tt[src] - tt[src - j]
            ok = d <= max_gap_h
            idx[ii[src[ok]], j - 1] = ii[src[ok] - j]
            gap[ii[src[ok]], j - 1] = d[ok]
            # next j
            src = np.arange(0, m - j)
            d = tt[src + j] - tt[src]
            ok = d <= max_gap_h
            idx[ii[src[ok]], k + j - 1] = ii[src[ok] + j]
            gap[ii[src[ok]], k + j - 1] = d[ok]
    return idx, gap


def scene_groups(allt):
    """integer scene id per row (for scene-level aggregates)."""
    return pd.factorize(allt["scene"])[0]


# ----------------------------------------------------------------------------- images
def _read(path):
    im = Image.open(path)
    if im.mode == "P":
        im = im.convert("RGBA" if "transparency" in im.info else "RGB")
    elif im.mode == "LA":
        im = im.convert("L")
    elif im.mode in ("CMYK", "YCbCr", "HSV"):
        im = im.convert("RGB")
    elif im.mode in ("I", "F"):
        a = np.array(im, dtype=np.float64)
        return np.clip(a, 0, 65535).astype(np.uint16)[..., None]
    a = np.array(im)
    if a.ndim == 2:
        a = a[..., None]
    return a


def load_images(root, names, tag="all"):
    """Read every image in `names` (in order) into one array N x H x W x C,
    cached as cache/images_<tag>.npy so the next run starts in seconds."""
    os.makedirs(CACHE, exist_ok=True)
    npy = os.path.join(CACHE, f"images_{tag}.npy")
    lst = os.path.join(CACHE, f"images_{tag}.txt")
    names = list(names)
    if os.path.exists(npy) and os.path.exists(lst):
        with open(lst) as f:
            if f.read().split("\n") == names:
                arr = np.load(npy, mmap_mode="r")
                print(f"images: loaded cache {npy} {arr.shape} {arr.dtype}")
                return np.ascontiguousarray(arr)
        print("images: cache is for a different file list - re-reading")
    paths = index_pngs(root)
    missing = [n for n in names if n not in paths]
    if missing:
        sys.exit(f"ERROR: {len(missing)} images missing, e.g. {missing[:3]} - run verify_data.py")
    probe = [_read(paths[n]) for n in names[:: max(1, len(names) // 200)]]
    shape = Counter(p.shape for p in probe).most_common(1)[0][0]
    dtype = np.uint16 if any(p.dtype == np.uint16 for p in probe) else np.uint8
    H, W, C = shape
    print(f"images: reading {len(names)} files, size {H}x{W}x{C} {np.dtype(dtype).name}")
    out = np.zeros((len(names), H, W, C), dtype=dtype)
    resized = [0]

    def work(i):
        a = _read(paths[names[i]])
        if a.shape[2] != C:                        # channel mismatch: convert
            a = np.repeat(a[..., :1], C, axis=2) if a.shape[2] < C else a[..., :C]
        if a.shape[:2] != (H, W):
            resized[0] += 1
            chans = [np.array(Image.fromarray(a[..., c]).resize((W, H), Image.BILINEAR)) for c in range(C)]
            a = np.stack(chans, -1)
        out[i] = a.astype(dtype)

    with ThreadPoolExecutor(16) as ex:
        for j, _ in enumerate(ex.map(work, range(len(names)))):
            if j % 10000 == 0:
                print(f"  {j}/{len(names)}", flush=True)
    if resized[0]:
        print(f"  note: {resized[0]} images had a different size and were resized to {H}x{W}")
    # drop channels that carry no information (constant alpha, duplicated gray)
    keep = list(range(C))
    if C == 4 and out[..., 3].min() == out[..., 3].max():
        keep = [0, 1, 2]
    if len(keep) >= 3 and np.array_equal(out[::50, ..., 0], out[::50, ..., 1]) \
            and np.array_equal(out[::50, ..., 0], out[::50, ..., 2]):
        keep = [0]
    if keep != list(range(C)):
        print(f"  keeping channels {keep} of {C}")
        out = np.ascontiguousarray(out[..., keep])
    np.save(npy, out)
    with open(lst, "w") as f:
        f.write("\n".join(names))
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def save_preds(name, oof, test, cols, info=""):
    os.makedirs(PRED_DIR, exist_ok=True)
    np.savez(os.path.join(PRED_DIR, f"{name}.npz"), oof=oof.astype(np.float32),
             test=test.astype(np.float32), cols=np.array(cols), info=np.array(info))
    print(f"saved {PRED_DIR}/{name}.npz  oof {oof.shape} test {test.shape}")
