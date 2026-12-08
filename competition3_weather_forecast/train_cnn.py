"""train_cnn.py - fine-tune a pretrained ImageNet CNN on the satellite tiles.

The network sees the tile together with the same tile position in the
previous and next frames (stacked as extra channels).  Rain lasts, so the
neighbouring frames help a lot: in the training labels a tile's rain amount
correlates 0.89 with the same tile one frame earlier.

It has five outputs, trained together:
    rain yes/no (logit), log(1+amount), amount itself,
    log(1+rainfall rate), log(1+coverage)     <- the two extra train.csv columns
The final ensemble (ensemble.py) turns these into one rain-amount estimate.

All images sit in GPU memory and augmentation (flips / 90-degree turns) runs on
the GPU, so there is no data-loader bottleneck.

Usage examples:
    python train_cnn.py /workspace/comp3 --model convnext_tiny.fb_in22k --tag cnx_t3
    python train_cnn.py /workspace/comp3 --model convnext_tiny.fb_in22k --frames 1 --tag cnx_t1
    python train_cnn.py /workspace/comp3 --quick        (1 fold, 2 epochs: smoke test)
Output: preds/<tag>.npz (out-of-fold + test predictions)
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import (K_NEIGH, PRED_DIR, SEED, data_root, load_images, load_tables, make_folds,
                    rmse, save_preds, temporal_neighbours)

p = argparse.ArgumentParser()
p.add_argument("root", nargs="?", default=".")
p.add_argument("--model", default="convnext_tiny.fb_in22k")
p.add_argument("--frames", type=int, default=3, choices=[1, 3, 5])
p.add_argument("--size", type=int, default=224)
p.add_argument("--epochs", type=int, default=12)
p.add_argument("--bs", type=int, default=96)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--wd", type=float, default=0.05)
p.add_argument("--neigh_drop", type=float, default=0.2)
p.add_argument("--tta", type=int, default=8, choices=[1, 2, 4, 8])
p.add_argument("--seed", type=int, default=SEED)
p.add_argument("--tag", default=None)
p.add_argument("--quick", action="store_true")
args = p.parse_args()
tag = args.tag or f"{args.model.split('.')[0]}_f{args.frames}_s{args.size}"

torch.manual_seed(args.seed)
np.random.seed(args.seed)
dev = "cuda"
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
import timm  # noqa: E402

# ----------------------------------------------------------------------------- data
root = data_root()
tr, te, _, allt = load_tables(root)
ntr, nte = len(tr), len(te)
imgs = load_images(root, allt["image"])                      # N x H x W x C
N, H, W, C = imgs.shape
folds = make_folds(tr)
nidx, ngap = temporal_neighbours(allt)
# neighbour columns: p1..pk, n1..nk  ->  frame order oldest .. newest
if args.frames == 1:
    order = []
elif args.frames == 3:
    order = [0, K_NEIGH]                                       # p1, n1
else:
    order = [1, 0, K_NEIGH, K_NEIGH + 1]                       # p2, p1, n1, n2
frame_idx = np.concatenate([np.arange(N)[:, None], nidx[:, order]], 1)  # col 0 = the tile itself
# reorder so the stack is time ordered: [older..., self, newer...]
half = len(order) // 2
perm = list(range(1, 1 + half)) + [0] + list(range(1 + half, 1 + 2 * half))
frame_idx = frame_idx[:, perm]
self_col = half

y = tr["y"].values.astype(np.float32)
y_scale = float(y.std())
targets = np.stack([(y > 0).astype(np.float32), np.log1p(y), y / y_scale,
                    np.log1p(tr["rate"].values), np.log1p(tr["cov"].values)], 1).astype(np.float32)
tgt_std = targets[:, [1, 3, 4]].std(0) + 1e-6                 # to balance the log losses

big = imgs.nbytes > 0.45 * torch.cuda.get_device_properties(0).total_memory
img_t = torch.from_numpy(imgs.astype(np.int32) if imgs.dtype == np.uint16 else imgs)
img_t = img_t.pin_memory() if big else img_t.to(dev)
sample = imgs[:ntr:25].astype(np.float32)
mean = torch.tensor(sample.mean((0, 1, 2)), device=dev).view(1, C, 1, 1)
std = torch.tensor(sample.std((0, 1, 2)) + 1e-6, device=dev).view(1, C, 1, 1)
del sample
print(f"[{tag}] images {imgs.shape} {imgs.dtype} on {'CPU(pinned)' if big else 'GPU'}; "
      f"frames={args.frames} -> {C * args.frames} input channels; size {args.size}")
frame_idx_t = torch.from_numpy(frame_idx).long()
targets_t = torch.from_numpy(targets).to(dev)


def make_batch(rows, train):
    """rows: LongTensor of row indices into allt.  Returns B x (C*frames) x S x S."""
    fi = frame_idx_t[rows].clone()                            # B x frames
    if train and args.frames > 1 and args.neigh_drop > 0:
        drop = torch.rand(len(rows)) < args.neigh_drop
        if drop.any():
            fi[drop] = fi[drop][:, self_col:self_col + 1].expand(-1, fi.shape[1])
    flat = fi.reshape(-1)
    x = img_t[flat.to(img_t.device) if not big else flat]
    x = x.to(dev, non_blocking=True).float()                  # (B*fr) x H x W x C
    x = x.permute(0, 3, 1, 2)
    x = (x - mean) / std
    x = x.reshape(len(rows), -1, H, W)                        # B x (fr*C) x H x W
    if train:
        k = np.random.randint(4)
        if k:
            x = torch.rot90(x, k, (2, 3))
        if np.random.rand() < 0.5:
            x = x.flip(3)
    if args.size != H or args.size != W:
        x = F.interpolate(x, size=(args.size, args.size), mode="bilinear", align_corners=False)
    return x.contiguous(memory_format=torch.channels_last)


def dihedral(x, t):
    if t >= 4:
        x = x.flip(3)
    return torch.rot90(x, t % 4, (2, 3)) if t % 4 else x


# ----------------------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.body = timm.create_model(args.model, pretrained=pretrained, num_classes=0,
                                      in_chans=C * args.frames)
        self.drop = nn.Dropout(0.2)
        self.head = nn.Linear(self.body.num_features, 5)

    def forward(self, x):
        return self.head(self.drop(self.body(x)))


def loss_fn(out, t):
    bce = F.binary_cross_entropy_with_logits(out[:, 0], t[:, 0])
    w = torch.tensor(1.0 / tgt_std ** 2, device=dev, dtype=out.dtype)
    l_log = (F.mse_loss(out[:, 1], t[:, 1]) * w[0] + F.mse_loss(out[:, 3], t[:, 3]) * w[1]
             + F.mse_loss(out[:, 4], t[:, 4]) * w[2]) / 3
    l_raw = F.mse_loss(out[:, 2], t[:, 2])
    return bce + l_log + 0.5 * l_raw


class EMA:
    def __init__(self, model, decay):
        self.m = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
        self.decay = decay

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.m[k].mul_(self.decay).add_(v.float(), alpha=1 - self.decay)
            else:
                self.m[k].copy_(v)

    def load_into(self, model):
        model.load_state_dict({k: v.to(model.state_dict()[k].dtype) for k, v in self.m.items()})


@torch.no_grad()
def predict(model, rows, tta):
    model.eval()
    outs = []
    bs = args.bs * 2
    for s in range(0, len(rows), bs):
        r = torch.as_tensor(rows[s:s + bs]).long()
        x = make_batch(r, train=False)
        acc = 0
        for t in range(tta):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o = model(dihedral(x, t)).float()
            o[:, 0] = torch.sigmoid(o[:, 0])
            acc = acc + o
        outs.append((acc / tta).cpu().numpy())
    out = np.concatenate(outs)
    out[:, 2] *= y_scale
    return out                                                 # p, logamt, amount, lograte, logcov


def quick_estimate(o):
    return np.clip(o[:, 2], 0, None), o[:, 0] * np.expm1(np.clip(o[:, 1], 0, None))


# ----------------------------------------------------------------------------- train
os.makedirs(PRED_DIR, exist_ok=True)
nf = folds.max() + 1
run_folds = [0] if args.quick else list(range(nf))
epochs = 2 if args.quick else args.epochs
oof = np.zeros((ntr, 5), np.float32)
tst = np.zeros((nte, 5), np.float32)
test_rows = np.arange(ntr, N)

for f in run_folds:
    part = os.path.join(PRED_DIR, f"_part_{tag}_fold{f}.npz")
    val_rows = np.where(folds == f)[0]
    if os.path.exists(part) and not args.quick:
        z = np.load(part)
        oof[val_rows], tst = z["val"], tst + z["test"] / nf
        print(f"[{tag}] fold {f}: loaded finished fold from {part}")
        continue
    trn_rows = np.where(folds != f)[0]
    model = Net().to(dev).to(memory_format=torch.channels_last)
    head_params = list(model.head.parameters())
    body_params = [q for n_, q in model.named_parameters() if not n_.startswith("head")]
    opt = torch.optim.AdamW([{"params": body_params, "lr": args.lr},
                             {"params": head_params, "lr": args.lr * 5}], weight_decay=args.wd)
    steps_per_epoch = len(trn_rows) // args.bs
    total = epochs * steps_per_epoch
    warm = steps_per_epoch // 2
    base_lrs = [g["lr"] for g in opt.param_groups]
    ema = EMA(model, decay=0.998 if not args.quick else 0.9)
    step = 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm_rows = np.random.permutation(trn_rows)
        run_loss = 0.0
        for b in range(steps_per_epoch):
            r = torch.as_tensor(perm_rows[b * args.bs:(b + 1) * args.bs]).long()
            x = make_batch(r, train=True)
            t = targets_t[r.to(dev)]
            sc = step / max(1, warm) if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, bl in zip(opt.param_groups, base_lrs):
                g["lr"] = bl * sc
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x).float()
            loss = loss_fn(out, t)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            ema.update(model)
            run_loss += loss.item()
            step += 1
        ema_model = Net(pretrained=False).to(dev).to(memory_format=torch.channels_last)
        ema.load_into(ema_model)
        o = predict(ema_model, val_rows, tta=1)
        raw, comb = quick_estimate(o)
        print(f"[{tag}] fold {f} ep {ep + 1}/{epochs} loss {run_loss / steps_per_epoch:.4f} "
              f"val rmse raw {rmse(raw, y[val_rows]):.4f} p*amt {rmse(comb, y[val_rows]):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
        del ema_model
    final = Net(pretrained=False).to(dev).to(memory_format=torch.channels_last)
    ema.load_into(final)
    ov = predict(final, val_rows, tta=args.tta)
    ot = predict(final, test_rows, tta=args.tta)
    raw, comb = quick_estimate(ov)
    print(f"[{tag}] fold {f} FINAL (tta {args.tta}) rmse raw {rmse(raw, y[val_rows]):.4f} "
          f"p*amt {rmse(comb, y[val_rows]):.4f}", flush=True)
    oof[val_rows] = ov
    tst += ot / nf
    if not args.quick:
        np.savez(part, val=ov, test=ot)
    del model, final, opt
    torch.cuda.empty_cache()

if args.quick:
    print("quick run finished - the pipeline works. Run without --quick for real.")
else:
    raw, comb = quick_estimate(oof)
    info = f"model={args.model} frames={args.frames} size={args.size} epochs={args.epochs} " \
           f"oof_rmse_raw={rmse(raw, y):.4f} oof_rmse_p*amt={rmse(comb, y):.4f}"
    print(f"[{tag}] OOF: {info}")
    save_preds(tag, oof, tst, ["p", "logamt", "amount", "lograte", "logcov"], info)
    for f in run_folds:
        os.remove(os.path.join(PRED_DIR, f"_part_{tag}_fold{f}.npz"))
