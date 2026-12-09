"""count_cnn.py - ConvNeXt counting network trained directly on the counts in training.csv.

Input: the whole image resized to 1024 x 576 (all images held in GPU memory; flips run on the GPU).
Outputs: log(1+vehicles), log(1+people) trained with an L1 loss (an L1 loss gives the median, which is what MAE
rewards), plus the raw counts / 20 as a second head. 5 folds of whole video sequences, weight EMA, 4x flip TTA.
The EMA weights of every fold are saved in models/, so new test images (the professor's set released later)
can be predicted without retraining:  python count_cnn.py <data> --tag cnx --predict_only

Usage: python count_cnn.py /workspace/comp2/data --model convnext_tiny.fb_in22k --tag cnx
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common2 import SEED, TARGETS, load_resized, load_tables, make_folds, mae2, save_preds

p = argparse.ArgumentParser()
p.add_argument("root")
p.add_argument("--model", default="convnext_tiny.fb_in22k")
p.add_argument("--w", type=int, default=1024)
p.add_argument("--h", type=int, default=576)
p.add_argument("--epochs", type=int, default=15)
p.add_argument("--bs", type=int, default=24)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--tag", default="cnx")
p.add_argument("--predict_only", action="store_true")
p.add_argument("--quick", action="store_true")
p.add_argument("--head", default="global", choices=["global", "density"],
               help="global: pooled feature -> counts; density: count per image patch, summed (counting by density map)")
a = p.parse_args()

import timm  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
torch.backends.cudnn.benchmark = True
dev = "cuda"
tr, te, _ = load_tables(a.root)
ntr, nte = len(tr), len(te)
imgs, have = load_resized(a.root, list(tr.Image) + list(te.Image), a.w, a.h, "all")
if not have[:ntr].all():
    raise SystemExit("some training images are missing - run verify_data.py")
if a.predict_only:
    # only the test images go to the GPU (small); the out-of-fold predictions are reused from preds/<tag>.npz
    saved = np.load(os.path.join("preds", f"{a.tag}.npz"))
    X = torch.from_numpy(np.ascontiguousarray(imgs[ntr:])).to(dev)
else:
    X = torch.from_numpy(imgs).to(dev)                   # N x H x W x 3 uint8
mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255
Y = tr[TARGETS].values.astype(np.float32)
Yt = torch.from_numpy(np.concatenate([np.log1p(Y), Y / 20.0], 1)).to(dev)   # 4 targets
folds = make_folds(tr)
os.makedirs("models", exist_ok=True)


def batch(idx, train):
    x = X[torch.as_tensor(idx, device=dev)].permute(0, 3, 1, 2).float()
    x = (x - mean) / std
    if train:
        if np.random.rand() < 0.5: x = x.flip(3)
        if np.random.rand() < 0.5: x = x.flip(2)
    return x.contiguous(memory_format=torch.channels_last)


class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.body = timm.create_model(a.model, pretrained=pretrained, num_classes=0)
        if a.head == "global":
            self.head = nn.Linear(self.body.num_features, 4)
        else:
            # one non-negative count per feature-map cell (stride 32) for vehicles and people; image count = sum
            self.dens = nn.Conv2d(self.body.num_features, 2, 1)
            cells = (a.w // 32) * (a.h // 32)
            init = np.log(np.expm1(np.array([25.0, 16.0]) / cells))     # start near the average counts
            nn.init.zeros_(self.dens.weight); self.dens.bias.data = torch.tensor(init, dtype=torch.float32)

    def forward(self, x):
        if a.head == "global":
            return self.head(self.body(x))
        f = self.body.forward_features(x)
        d = F.softplus(self.dens(f).float())                             # B x 2 x h x w, >= 0
        c = d.sum((2, 3))                                                # B x 2 image counts
        return torch.cat([torch.log1p(c), c / 20.0], 1)                  # same 4 outputs as the global head


@torch.no_grad()
def predict(model, idx):
    model.eval(); out = []
    for s in range(0, len(idx), a.bs * 2):
        x = batch(idx[s:s + a.bs * 2], False); acc = 0
        for fl in ((), (3,), (2,), (2, 3)):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + model(x.flip(fl) if fl else x).float()
        out.append((acc / 4).cpu().numpy())
    o = np.concatenate(out)
    return np.stack([np.expm1(np.clip(o[:, 0], 0, None)), np.expm1(np.clip(o[:, 1], 0, None)),
                     np.clip(o[:, 2], 0, None) * 20, np.clip(o[:, 3], 0, None) * 20], 1)  # veh_log, ppl_log, veh_raw, ppl_raw


test_idx = np.arange(nte) if a.predict_only else np.arange(ntr, ntr + nte)
oof = np.zeros((ntr, 4), np.float32); tst = np.zeros((nte, 4), np.float32)
run_folds = [0] if a.quick else range(int(folds.max()) + 1)
for f in run_folds:
    wpath = f"models/{a.tag}_fold{f}.pt"
    va = np.where(folds == f)[0]; trn = np.where(folds != f)[0]
    if a.predict_only or (os.path.exists(wpath) and not a.quick):
        m = Net(False).to(dev).to(memory_format=torch.channels_last); m.load_state_dict(torch.load(wpath, map_location=dev))
        if not a.predict_only:
            oof[va] = predict(m, va)
        tst += predict(m, test_idx) / len(run_folds)
        print(f"[{a.tag}] fold {f}: loaded {wpath}"); continue
    m = Net().to(dev).to(memory_format=torch.channels_last)
    ema = {k: v.detach().clone().float() for k, v in m.state_dict().items()}
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.05)
    epochs = 2 if a.quick else a.epochs
    spe = len(trn) // a.bs; total = epochs * spe; warm = spe // 2; step = 0; t0 = time.time()
    for ep in range(epochs):
        m.train(); perm = np.random.permutation(trn); tl = 0
        for b in range(spe):
            idx = perm[b * a.bs:(b + 1) * a.bs]
            lr = a.lr * (step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))))
            for g in opt.param_groups: g["lr"] = lr
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = m(batch(idx, True)).float()
            t = Yt[torch.as_tensor(idx, device=dev)]
            loss = F.l1_loss(o[:, :2], t[:, :2]) + 0.5 * F.l1_loss(o[:, 2:], t[:, 2:])
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 2.0); opt.step()
            with torch.no_grad():
                d = 0.998 if not a.quick else 0.9
                for k, v in m.state_dict().items():
                    if v.dtype.is_floating_point: ema[k].mul_(d).add_(v.float(), alpha=1 - d)
                    else: ema[k].copy_(v)
            tl += loss.item(); step += 1
        e = Net(False).to(dev).to(memory_format=torch.channels_last); e.load_state_dict({k: v.to(m.state_dict()[k].dtype) for k, v in ema.items()})
        pv = predict(e, va)
        maes = [np.abs(pv[:, j] - Y[va, j % 2]).mean() for j in range(4)]
        print(f"[{a.tag}] fold {f} ep {ep + 1}/{epochs} loss {tl / spe:.4f} val MAE veh {maes[0]:.2f}/{maes[2]:.2f} "
              f"ppl {maes[1]:.2f}/{maes[3]:.2f} (log/raw head)  {time.time() - t0:.0f}s", flush=True)
    torch.save(e.state_dict(), wpath)
    oof[va] = pv; tst += predict(e, test_idx) / len(run_folds)
    del m, e, opt; torch.cuda.empty_cache()

if a.quick:
    print("quick run OK"); raise SystemExit
if a.predict_only:
    oof = saved["oof"].astype(np.float32)
avail = have[ntr:]
tst[~avail] = np.nan
for j, nm in enumerate(["veh_log", "ppl_log", "veh_raw", "ppl_raw"]):
    print(f"[{a.tag}] OOF MAE {nm}: {np.abs(oof[:, j] - Y[:, j % 2]).mean():.3f}")
both = (oof[:, :2] + oof[:, 2:]) / 2
info = f"model={a.model} head={a.head} size={a.w}x{a.h} epochs={a.epochs} oof_mae_log={mae2(oof[:, :2], tr):.3f} oof_mae_avg={mae2(both, tr):.3f}"
print(f"[{a.tag}] {info}  | test images predicted: {avail.sum()} of {nte}")
save_preds(a.tag, oof, tst, ["veh_log", "ppl_log", "veh_raw", "ppl_raw"], info)
