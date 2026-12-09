"""common2.py - shared helpers for Competition 2 (Object Detection from UAV Perspective).

Counts to predict per image:  vehicles = car + truck + bus ;  people = pedestrian + person riding/sitting.
Only the competition data (images + counts in training.csv) and public pretrained weights are used.
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from PIL import Image

SEED = 42
NFOLD = 5
TARGETS = ["vehicles", "people"]
CACHE = "cache"
PRED_DIR = "preds"


def data_root():
    root = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else "."
    if not os.path.isdir(root):
        sys.exit(f"data folder not found: {root}")
    return root


def find_file(root, name):
    hits = [os.path.join(d, name) for d, _, fs in os.walk(root) if name in fs]
    if not hits:
        sys.exit(f"ERROR: {name} not found under {root}")
    return sorted(hits, key=len)[0]


def index_images(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                out.setdefault(f, os.path.join(d, f))
    return out


def load_tables(root):
    tr = pd.read_csv(find_file(root, "training.csv"), encoding="utf-8-sig")
    te = pd.read_csv(find_file(root, "test.csv"), encoding="utf-8-sig")
    ss = pd.read_csv(find_file(root, "sample-solution.csv"), encoding="utf-8-sig")
    for df in (tr, te, ss):
        df.columns = [c.strip() for c in df.columns]
        df["Image"] = df["Image"].astype(str).str.strip()
    return tr, te, ss


def sequence_id(name):
    """VisDrone-style names 0000002_00005_d_0000014.jpg: the first field is the video sequence."""
    return name.split("_")[0] if "_" in name else name


def make_folds(tr):
    """5 folds of whole video sequences (frames of one video never sit on both sides)."""
    seqs = np.array(sorted({sequence_id(n) for n in tr.Image}))
    rng = np.random.default_rng(SEED)
    rng.shuffle(seqs)
    # greedy balance by image count
    sizes = tr.Image.map(sequence_id).value_counts()
    load = np.zeros(NFOLD)
    fold_of = {}
    for s in sorted(seqs, key=lambda s: -sizes[s]):
        f = int(load.argmin())
        fold_of[s] = f
        load[f] += sizes[s]
    return tr.Image.map(lambda n: fold_of[sequence_id(n)]).values.astype(int)


def load_resized(root, names, w, h, tag):
    """All images resized to w x h (RGB uint8), cached as cache/img_<tag>_<w>x<h>.npy; returns array + list of
    names that were available (missing images are zeros and flagged)."""
    os.makedirs(CACHE, exist_ok=True)
    npy = os.path.join(CACHE, f"img_{tag}_{w}x{h}.npy")
    lst = npy[:-4] + ".txt"
    paths = index_images(root)
    names = list(names)
    have = [n in paths for n in names]
    key = "\n".join(f"{n}\t{int(h_)}" for n, h_ in zip(names, have))
    if os.path.exists(npy) and os.path.exists(lst) and open(lst).read() == key:
        print(f"images: cache {npy}")
        return np.load(npy), np.array(have)
    out = np.zeros((len(names), h, w, 3), np.uint8)

    def work(i):
        if have[i]:
            with Image.open(paths[names[i]]) as im:
                out[i] = np.asarray(im.convert("RGB").resize((w, h), Image.BILINEAR))
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(work, range(len(names))))
    np.save(npy, out)
    open(lst, "w").write(key)
    print(f"images: read {sum(have)} of {len(names)} into {npy}")
    return out, np.array(have)


def save_preds(name, oof, test, cols, info=""):
    os.makedirs(PRED_DIR, exist_ok=True)
    np.savez(os.path.join(PRED_DIR, f"{name}.npz"), oof=np.asarray(oof, np.float32), test=np.asarray(test, np.float32),
             cols=np.array(cols), info=np.array(info))
    print(f"saved {PRED_DIR}/{name}.npz")


def mae2(pred, tr):
    """competition metric on the training rows: mean absolute error over both columns."""
    return float(np.mean(np.abs(np.asarray(pred) - tr[TARGETS].values)))
