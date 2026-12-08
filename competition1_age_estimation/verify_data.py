"""
verify_data.py - check the whole dataset BEFORE any training. No ML, runs in seconds on CPU.
Usage: python verify_data.py /workspace/data            (test-set zip unzipped somewhere under it)
   or: python verify_data.py /workspace/data /workspace/testset
"""
import os, glob, hashlib, numpy as np, pandas as pd
from PIL import Image
from common import roots_from_argv, load_data, find_files

ok = True
def flag(cond, good, bad):
    global ok
    print(("[OK]   " if cond else "[WARN] ") + (good if cond else bad)); ok &= bool(cond)

roots = roots_from_argv()
tr, te, te_avail, paths, info = load_data(roots)
print("train csv:", info["train_csv"], tr.shape, tr.columns.tolist())
print("test csv: ", info["test_csv"], te.shape, te.columns.tolist())
ss_files = find_files(roots, lambda b: b.lower().endswith(".csv") and "sample" in b.lower())
ss = pd.read_csv(ss_files[0]) if ss_files else None

flag(not info["warnings"], "no conflicting test.csv copies or image files", "; ".join(info["warnings"]))
flag(tr.Image.is_unique and te.Image.is_unique, "no duplicate names inside train/test", "duplicate names inside a CSV")
flag(not tr.Image.isin(te.Image).any(), "no train/test name overlap", f"{tr.Image.isin(te.Image).sum()} names in both train and test")
flag(not info["miss_tr"], "every training image exists", f"{len(info['miss_tr'])} training images missing")
flag(not info["miss_te"], f"all {len(te)} test images exist (new test set found)",
     f"{len(info['miss_te'])} of {len(te)} test images missing, e.g. {info['miss_te'][:3]} - unzip the Dec 7 test-set zip "
     "under the data folder (or pass its folder as a 2nd argument)")
if ss is not None:
    flag(set(ss.Image) == set(te.Image), f"{os.path.basename(ss_files[0])} lists the same images as test.csv",
         f"{os.path.basename(ss_files[0])} names differ from test.csv")
    print("[INFO] sample submission columns:", ss.columns.tolist())
flag(tr.Age.notna().all() and tr.Age.between(1, 120).all(), "all labels present and plausible", "missing or implausible labels")
vc = tr.Age.value_counts().sort_index()
print(f"[INFO] {len(vc)} distinct ages, {vc.min()}-{vc.max()} images each; ages: {vc.index.tolist()}")

# readability, size, mode, exact-duplicate detection - only for images named in train/test
need = [x for x in list(tr.Image) + list(te.Image) if x in paths]
bad, sizes, modes, hashes = [], {}, {}, {}
for name in need:
    p = paths[name]
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            sizes[im.size] = sizes.get(im.size, 0) + 1; modes[im.mode] = modes.get(im.mode, 0) + 1
        with open(p, "rb") as f:
            hashes.setdefault(hashlib.md5(f.read()).hexdigest(), []).append(name)
    except Exception as e:
        bad.append((name, str(e)[:60]))
flag(not bad, f"all {len(need)} images open without errors", f"{len(bad)} unreadable images: {bad[:3]}")
print("[INFO] image sizes:", dict(sorted(sizes.items(), key=lambda t: -t[1])[:5]), "| modes:", modes)
dups = [v for v in hashes.values() if len(v) > 1]
trn, ten = set(tr.Image), set(te.Image)
leak = [v for v in dups if any(x in trn for x in v) and any(x in ten for x in v)]
print(f"[INFO] byte-identical duplicate groups: {len(dups)}")
flag(not leak, "no identical image shared by train and test", f"{len(leak)} train/test leaks: {leak[:2]}")

names = list(tr.Image) + list(te_avail.Image)
for fn in sorted(glob.glob("cache/*_c*.npz")):
    z = np.load(fn, allow_pickle=False)
    if "names" in z.files and list(z["names"]) == names:
        print(f"[OK]   cache {os.path.basename(fn)} matches the current images")
    else:
        print(f"[INFO] cache {os.path.basename(fn)} is for an older image list - run_all.py will re-extract it automatically")
print("\nRESULT:", "data verified - safe to train" if ok else "fix the [WARN] items above before training")
