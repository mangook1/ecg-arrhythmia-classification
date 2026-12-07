"""训练脚本。

用法示例：
    python train.py --model msresnet                       # 完整模型
    python train.py --model msresnet --no-se               # 消融：去掉注意力
    python train.py --model msresnet --no-multiscale       # 消融：去掉多尺度
    python train.py --model msresnet --gamma 0             # 消融：焦点损失 -> 加权交叉熵
    python train.py --model cnn1d --tag cnn1d              # baseline
"""
import argparse
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from config import (BATCH_SIZE, CKPT_DIR, EPOCHS, FOCAL_GAMMA, KFOLD, LR,
                    NUM_WORKERS, SEED, WEIGHT_DECAY)
from dataset import BeatDataset, FocalLoss, class_weights, load_split
from models import build


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_cls: int) -> float:
    f1s = []
    for c in range(n_cls):
        tp = int(((y_pred == c) & (y_true == c)).sum())
        fp = int(((y_pred == c) & (y_true != c)).sum())
        fn = int(((y_pred != c) & (y_true == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device)
        pred = model(x).argmax(dim=1).cpu().numpy()
        ps.append(pred)
        ys.append(y.numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    acc = float((ys == ps).mean())
    return acc, macro_f1(ys, ps, 4), ys, ps


def train_one(train_ds, val_ds, args, device):
    kw = {}
    if args.model == "msresnet":                 # 仅主模型支持消融开关
        kw = {"use_multiscale": not args.no_multiscale, "use_se": not args.no_se}
    model = build(args.model, n_classes=4, **kw).to(device)

    w = class_weights(train_ds.dataset.y.numpy()).to(device) if args.weighted else None
    loss_fn = FocalLoss(weight=w, gamma=args.gamma).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    tl = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                    num_workers=NUM_WORKERS, drop_last=True)
    vl = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=NUM_WORKERS)

    best = {"f1": -1.0}
    for ep in range(1, args.epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
        sch.step()
        acc, f1, _, _ = evaluate(model, vl, device)
        if f1 > best["f1"]:
            best = {"f1": f1, "acc": acc, "epoch": ep,
                    "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
        print(f"  ep{ep:02d} loss={tot / max(n, 1):.4f} val_acc={acc:.4f} val_macroF1={f1:.4f}")
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="msresnet",
                    choices=["msresnet", "cnn1d", "resnet1d", "blstm"])
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--bs", type=int, default=BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--gamma", type=float, default=FOCAL_GAMMA)
    ap.add_argument("--no-se", action="store_true", help="消融：去掉 SE 注意力")
    ap.add_argument("--no-multiscale", action="store_true", help="消融：单尺度卷积")
    ap.add_argument("--no-weighted", dest="weighted", action="store_false",
                    help="消融：不使用类别加权")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}  model={args.model}  gamma={args.gamma}")

    x, y, rec = load_split("ds1")
    full = BeatDataset(x, y)
    recs = np.unique(rec)
    rs = np.random.RandomState(SEED)
    rs.shuffle(recs)
    folds = np.array_split(recs, KFOLD)

    tag = args.tag or args.model
    results = {"args": vars(args), "folds": []}
    for k in range(KFOLD):
        val_recs = set(folds[k].tolist())
        tr_idx = np.where(~np.isin(rec, list(val_recs)))[0]
        va_idx = np.where(np.isin(rec, list(val_recs)))[0]
        print(f"fold {k + 1}/{KFOLD}: train={len(tr_idx)} val={len(va_idx)}")
        t0 = time.time()
        best = train_one(Subset(full, tr_idx), Subset(full, va_idx), args, device)
        print(f"  fold{k + 1} best ep={best['epoch']} acc={best['acc']:.4f} f1={best['f1']:.4f}"
              f" ({time.time() - t0:.0f}s)")
        results["folds"].append({"fold": k + 1, "acc": best["acc"], "f1": best["f1"]})

        path = CKPT_DIR / f"{tag}_fold{k + 1}.pt"
        torch.save({"state": best["state"], "args": vars(args),
                    "fold": k + 1, "val_f1": best["f1"]}, path)

    accs = [f["acc"] for f in results["folds"]]
    f1s = [f["f1"] for f in results["folds"]]
    results["mean_acc"] = float(np.mean(accs))
    results["mean_f1"] = float(np.mean(f1s))
    results["std_f1"] = float(np.std(f1s))
    print(f"\n{tag}: val acc={results['mean_acc']:.4f}  macroF1={results['mean_f1']:.4f}"
          f" ± {results['std_f1']:.4f}")
    (CKPT_DIR / f"{tag}_cv.json").write_text(json.dumps(results, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
