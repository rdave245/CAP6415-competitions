"""
common.py - shared data loading for run_all.py, final.py and verify_data.py.

Works with the original Kaggle data PLUS the test-set zip released Dec 7 unzipped anywhere under the
same root (e.g. /workspace/data/testset/). Pass extra folders as additional arguments if they live elsewhere:
    python run_all.py /workspace/data /workspace/testset
"""
import os, sys, glob, hashlib
import pandas as pd

IMG_EXT = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def roots_from_argv():
    roots = [a for a in sys.argv[1:] if os.path.isdir(a)]
    if not roots and os.environ.get("DATA_DIR"):
        roots = [os.environ["DATA_DIR"]]
    if not roots:
        k = glob.glob("/kaggle/input/*age-estimation*")
        roots = k[:1] if k else ["/workspace/data"]
    return roots


def _md5(p):
    with open(p, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def find_files(roots, name_pred):
    out = []
    for r in roots:
        out += [p for p in glob.glob(f"{r}/**/*", recursive=True) if os.path.isfile(p) and name_pred(os.path.basename(p))]
    return sorted(set(out))


def load_data(roots, verbose=True):
    """Return train, test_full (all rows Kaggle expects), test (rows whose image exists), paths, info."""
    say = print if verbose else (lambda *a, **k: None)
    info = {"warnings": []}

    tr_csvs = find_files(roots, lambda b: b.lower() in ("train.csv", "training.csv"))
    if not tr_csvs:
        raise SystemExit(f"No train.csv / training.csv found under {roots}")
    train = pd.read_csv(tr_csvs[0])

    # test.csv: the new test-set zip may bring its own copy. Use the one with the most rows;
    # warn if two copies list different images.
    te_csvs = find_files(roots, lambda b: b.lower() == "test.csv")
    if not te_csvs:
        raise SystemExit(f"No test.csv found under {roots}")
    tests = [(p, pd.read_csv(p)) for p in te_csvs]
    tests.sort(key=lambda t: len(t[1]), reverse=True)
    te_path, test_full = tests[0]
    for p, d in tests[1:]:
        if set(d.Image) != set(test_full.Image):
            info["warnings"].append(f"{p} lists different images than {te_path} ({len(d)} vs {len(test_full)} rows)")
    if len(tests) > 1:
        say(f"test.csv copies: {[p for p, _ in tests]} -> using {te_path}")

    # images: index every image file by basename. If a name appears in several folders
    # (old validation/ folder + new test zip), keep it only if the copies are identical.
    paths, conflicts = {}, []
    for p in find_files(roots, lambda b: b.endswith(IMG_EXT)):
        b = os.path.basename(p)
        if b in paths and paths[b] != p:
            if _md5(paths[b]) != _md5(p):
                conflicts.append((b, paths[b], p))
            continue
        paths[b] = p
    if conflicts:
        info["warnings"].append(f"{len(conflicts)} filenames have DIFFERENT content in two folders, e.g. {conflicts[:2]}")
    info["conflicts"] = conflicts

    miss_tr = [x for x in train.Image if x not in paths]
    miss_te = [x for x in test_full.Image if x not in paths]
    info.update(train_csv=tr_csvs[0], test_csv=te_path, miss_tr=miss_tr, miss_te=miss_te)
    test = test_full[test_full.Image.isin(paths)].reset_index(drop=True)
    say(f"data roots: {roots}")
    say(f"{len(train)} train rows | {len(test_full)} test rows | {len(paths)} image files | "
        f"missing train {len(miss_tr)} | missing test {len(miss_te)}")
    for w in info["warnings"]:
        say("WARNING:", w)
    return train, test_full, test, paths, info


def write_submission(test_full, test_names, pred, fallback, fn):
    """Kaggle needs every test row: rows whose image is missing get `fallback`."""
    out = test_full[["Image"]].merge(pd.DataFrame({"Image": list(test_names), "Age": [round(float(v), 2) for v in pred]}),
                                     on="Image", how="left")
    n_fill = int(out.Age.isna().sum())
    out["Age"] = out["Age"].fillna(float(fallback))
    out.to_csv(fn, index=False)
    print(f"wrote {fn}: {len(out)} rows, model predictions for {len(out) - n_fill}, filled {n_fill}")
    return out
