"""在 DS2（测试集）上评估，输出论文实验章节所需的指标与混淆矩阵。

用法：
    python evaluate.py --tag msresnet          # 用 5 折中验证最优的那一折
    python evaluate.py --tag cnn1d
"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import CLASSES, CKPT_DIR, FIG_DIR
from dataset import BeatDataset, load_split
from models import build


def metrics(y_true, y_pred, n_cls=4):
    """返回总体准确率、宏平均 F1、各类敏感度/特异度、混淆矩阵。"""
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    acc = float(np.trace(cm) / max(cm.sum(), 1))
    f1s, se, sp = [], [], []
    for c in range(n_cls):
        tp = cm[c, c]
        fn = cm[c, :].sum() - tp
        fp = cm[:, c].sum() - tp
        tn = cm.sum() - tp - fn - fp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
        se.append(tp / (tp + fn) if tp + fn else 0.0)
        sp.append(tn / (tn + fp) if tn + fp else 0.0)
    return {"acc": acc, "macro_f1": float(np.mean(f1s)),
            "sensitivity": [float(v) for v in se],
            "specificity": [float(v) for v in sp],
            "f1_per_class": [float(v) for v in f1s],
            "confusion": cm.tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="msresnet")
    ap.add_argument("--fold", type=int, default=0, help="0=自动选验证最优折")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cv_path = CKPT_DIR / f"{args.tag}_cv.json"
    fold = args.fold
    if fold == 0 and cv_path.exists():
        cv = json.loads(cv_path.read_text(encoding="utf-8"))
        fold = max(cv["folds"], key=lambda f: f["f1"])["fold"]
    fold = fold or 1

    ckpt = torch.load(CKPT_DIR / f"{args.tag}_fold{fold}.pt", map_location=device)
    a = ckpt["args"]
    kw = {}
    if a["model"] == "msresnet":
        kw = {"use_multiscale": not a["no_multiscale"], "use_se": not a["no_se"]}
    model = build(a["model"], n_classes=4, **kw).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    x, y, _ = load_split("ds2")
    dl = DataLoader(BeatDataset(x, y), batch_size=256, shuffle=False)
    ps = []
    with torch.no_grad():
        for bx, _ in dl:
            ps.append(model(bx.to(device)).argmax(dim=1).cpu().numpy())
    pred = np.concatenate(ps)

    m = metrics(y, pred)
    print(f"== {args.tag} fold{fold} on DS2 ==")
    print(f"Acc={m['acc']:.4f}  macroF1={m['macro_f1']:.4f}")
    print("class   Se      Sp      F1")
    for i, c in enumerate(CLASSES):
        print(f"  {c}   {m['sensitivity'][i]:.4f}  {m['specificity'][i]:.4f}  {m['f1_per_class'][i]:.4f}")
    print("confusion matrix (行=真实, 列=预测):")
    print(np.array(m["confusion"]))

    out = CKPT_DIR / f"{args.tag}_ds2.json"
    out.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    print("已保存:", out)

    # 混淆矩阵图（论文用），缺 matplotlib 时跳过
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cm = np.array(m["confusion"])
        fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=200)
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(4), CLASSES)
        ax.set_yticks(range(4), CLASSES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        for i in range(4):
            for j in range(4):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
        fig.colorbar(im, ax=ax, shrink=0.85)
        fig.tight_layout()
        p = FIG_DIR / f"cm_{args.tag}.png"
        fig.savefig(p)
        print("混淆矩阵图:", p)
    except Exception as e:
        print("跳过绘图:", e)


if __name__ == "__main__":
    main()
