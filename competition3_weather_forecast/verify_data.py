"""verify_data.py - Competition 3 (Weather Forecast from Satellite Images).

Checks that every image listed in train.csv and test.csv exists somewhere
under the data folder, that the images open, and reports their size.
Prints "data verified - safe to train" only if nothing is missing.

Usage:  python verify_data.py /workspace/comp3
"""
import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image

root = sys.argv[1] if len(sys.argv) > 1 else "."


def find_file(name):
    for dirpath, _, files in os.walk(root):
        if name in files:
            return os.path.join(dirpath, name)
    sys.exit(f"ERROR: {name} not found under {root}")


train = pd.read_csv(find_file("train.csv"), encoding="utf-8-sig")
test = pd.read_csv(find_file("test.csv"), encoding="utf-8-sig")
print(f"train.csv: {len(train)} rows, columns {list(train.columns)}")
print(f"test.csv:  {len(test)} rows")

# index every png under the data folder (name -> path, and where they live)
pngs, folders = {}, Counter()
for dirpath, _, files in os.walk(root):
    for f in files:
        if f.lower().endswith(".png"):
            pngs.setdefault(f, os.path.join(dirpath, f))
            folders[os.path.relpath(dirpath, root)] += 1
print(f"\npng files found: {len(pngs)}")
for d, n in folders.most_common():
    print(f"  {n:6d}  {d}")

ok = True
for label, names in [("train", train["image"]), ("test", test["Image"])]:
    missing = [n for n in names if n not in pngs]
    print(f"\n{label}: {len(names) - len(missing)} of {len(names)} images present")
    if missing:
        ok = False
        print(f"  MISSING {len(missing)}, e.g. {missing[:5]}")
        anon = [m for m in missing if not m.split("_")[0].isdigit()]
        print(f"  of which {len(anon)} have scrambled scene names (professor's test-set zip)")

# open a sample of images to check they are readable and see their format
rng = np.random.default_rng(0)
sample = rng.choice(sorted(pngs), size=min(300, len(pngs)), replace=False)
shapes, modes, bad = Counter(), Counter(), []
for n in sample:
    try:
        with Image.open(pngs[n]) as im:
            shapes[im.size] += 1
            modes[im.mode] += 1
            im.load()
    except Exception as e:  # noqa: BLE001
        bad.append((n, str(e)))
print(f"\nsample of {len(sample)} images: sizes {dict(shapes)}, modes {dict(modes)}")
if bad:
    ok = False
    print(f"  UNREADABLE: {bad[:5]}")

y = train["rain_amount"]
print(f"\nrain_amount: {(y == 0).mean():.1%} zeros, mean {y.mean():.4f}, max {y.max():.2f}")

print("\ndata verified - safe to train" if ok else "\nNOT verified - fix the problems above first")
