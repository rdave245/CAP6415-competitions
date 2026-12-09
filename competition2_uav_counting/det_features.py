"""det_features.py - zero-shot object counts from a COCO-pretrained YOLO detector.

Drone images contain many tiny objects, so every image is processed twice:
  * the full image at 1536 px, and
  * a 3 x 2 grid of overlapping tiles (20% overlap), each enlarged to 1024 px,
then all boxes are merged with class-wise non-maximum suppression. For the COCO classes person, bicycle, car,
motorcycle, bus and truck we record counts above several confidence levels, the sum of confidences and simple
size statistics. No competition label is used here; the features feed the combiner (stack.py).

Results are cached per image (cache/det_<tag>.npz), so images released later (the professor's test set) are
added in minutes by simply running this script again.

Usage: python det_features.py /workspace/comp2/data [--model yolo11x.pt] [--tag y11x]
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms
from ultralytics import YOLO

from common2 import CACHE, index_images, load_tables

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--model", default="yolo11x.pt")
p.add_argument("--tag", default="y11x")
p.add_argument("--full", type=int, default=1536)
p.add_argument("--tile", type=int, default=1024)
p.add_argument("--grid", default="3x2")
a = p.parse_args()

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
WORLD_CLASSES = ["person", "bicycle", "car", "motorcycle", "bus", "truck", "van", "pedestrian"]
TH = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6]
GX, GY = map(int, a.grid.split("x"))

tr, te, _ = load_tables(a.root)
paths = index_images(a.root)
names = [n for n in list(tr.Image) + list(te.Image) if n in paths]
os.makedirs(CACHE, exist_ok=True)
cache = os.path.join(CACHE, f"det_{a.tag}.npz")
done = {}
fnames = None
if os.path.exists(cache):
    z = np.load(cache, allow_pickle=True)
    done = dict(zip(z["names"], z["feats"]))
    fnames = list(z["fnames"])
todo = [n for n in names if n not in done]
print(f"{len(names)} images available, {len(todo)} to process")
if "world" in a.model.lower():          # open-vocabulary detector: classes are given as words
    from ultralytics import YOLOWorld
    model = YOLOWorld(a.model)
    model.set_classes(WORLD_CLASSES)
    COCO = dict(enumerate(WORLD_CLASSES))
else:
    model = YOLO(a.model)


def tiles(W, H):
    tw, th = int(W / GX * 1.2), int(H / GY * 1.2)
    xs = np.linspace(0, W - tw, GX).astype(int)
    ys = np.linspace(0, H - th, GY).astype(int)
    return [(x, y, tw, th) for y in ys for x in xs]


def run(img_bgr, size):
    r = model.predict(img_bgr, imgsz=size, conf=0.05, iou=0.6, max_det=1500, classes=list(COCO),
                      verbose=False, half=True)
    out = []
    for ri in r:
        b = ri.boxes
        out.append((b.xyxy.float(), b.conf.float(), b.cls.long()))
    return out


def features(boxes, confs, cls, W, H, prefix):
    f, nm = [], []
    for c, cname in COCO.items():
        m = cls == c
        cc = confs[m]
        for t in TH:
            f.append(float((cc >= t).sum())); nm.append(f"{prefix}_{cname}_n{t}")
        f.append(float(cc.sum())); nm.append(f"{prefix}_{cname}_soft")
        if cname in ("person", "car"):
            bb = boxes[m & (confs >= 0.25)]
            area = ((bb[:, 2] - bb[:, 0]) * (bb[:, 3] - bb[:, 1]) / (W * H)).cpu().numpy() if len(bb) else np.zeros(0)
            f.append(float(np.median(area)) if len(area) else 0.0); nm.append(f"{prefix}_{cname}_area_med")
    return f, nm


t0 = time.time()
for i, n in enumerate(todo):
    im = np.asarray(Image.open(paths[n]).convert("RGB"))[:, :, ::-1].copy()   # ultralytics wants BGR arrays
    H, W = im.shape[:2]
    (fb, fc, fl), = run(im, a.full)
    crops, offs = [], []
    for x, y, tw, th in tiles(W, H):
        crops.append(im[y:y + th, x:x + tw]); offs.append((x, y))
    tb, tc, tl = [fb], [fc], [fl]
    for (b, c, l), (x, y) in zip(run(crops, a.tile), offs):
        b = b.clone(); b[:, [0, 2]] += x; b[:, [1, 3]] += y
        tb.append(b); tc.append(c); tl.append(l)
    B, C, L = torch.cat(tb), torch.cat(tc), torch.cat(tl)
    keep = batched_nms(B, C, L, 0.5)
    f1, n1 = features(fb, fc, fl, W, H, "full")
    f2, n2 = features(B[keep], C[keep], L[keep], W, H, "tiled")
    done[n] = np.array(f1 + f2 + [W, H], np.float32)
    fnames = n1 + n2 + ["width", "height"]
    if i % 250 == 0:
        el = time.time() - t0
        print(f"  {i + 1}/{len(todo)}  {el:.0f}s  (~{el / (i + 1) * (len(todo) - i - 1) / 60:.0f} min left)", flush=True)
if todo:
    np.savez(cache, names=np.array(list(done)), feats=np.stack(list(done.values())), fnames=np.array(fnames))
print(f"saved {cache}: {len(done)} images x {len(fnames)} features")
