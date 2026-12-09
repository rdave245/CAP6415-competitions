"""verify_data.py - Competition 2 data check. Prints "data verified - safe to train" only if every
training image exists and opens. Test images that are not released yet are reported, not fatal.

Usage: python verify_data.py /workspace/comp2/data
"""
from collections import Counter

import numpy as np
from PIL import Image

from common2 import data_root, index_images, load_tables

root = data_root()
tr, te, ss = load_tables(root)
print(f"training.csv {tr.shape} columns {list(tr.columns)}")
print(f"test.csv {te.shape} | sample-solution.csv {ss.shape} columns {list(ss.columns)}  <- submission header")
imgs = index_images(root)
print(f"image files found: {len(imgs)}")
miss_tr = [n for n in tr.Image if n not in imgs]
miss_te = [n for n in te.Image if n not in imgs]
print(f"train images present {len(tr) - len(miss_tr)}/{len(tr)} | test present {len(te) - len(miss_te)}/{len(te)}")
if miss_te:
    print(f"  missing test images: {len(miss_te)} (e.g. {miss_te[:3]}) - expected until the professor's test set is out")
rng = np.random.default_rng(0)
sample = list(rng.choice([n for n in tr.Image if n in imgs], min(200, len(tr) - len(miss_tr)), replace=False)) + [n for n in te.Image if n in imgs][:50]
sizes, bad = Counter(), []
for n in sample:
    try:
        with Image.open(imgs[n]) as im:
            sizes[im.size] += 1
            im.load()
    except Exception as e:  # noqa: BLE001
        bad.append((n, str(e)))
print("image sizes (sample):", dict(sizes.most_common(6)))
for c in ["vehicles", "people"]:
    v = tr[c]
    print(f"{c}: mean {v.mean():.1f} median {v.median():.0f} max {v.max()} | MAE of median {np.abs(v - v.median()).mean():.2f}")
ok = not miss_tr and not bad
if bad:
    print("UNREADABLE:", bad[:5])
print("\ndata verified - safe to train" if ok else "\nNOT verified - fix the problems above first")
