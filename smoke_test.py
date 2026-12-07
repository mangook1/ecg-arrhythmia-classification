"""冒烟测试：不依赖数据，验证模型前向、参数量与损失函数可用。"""
import numpy as np
import torch

from dataset import FocalLoss, class_weights
from models import build

if __name__ == "__main__":
    x = torch.randn(4, 1, 252)
    cases = [
        ("msresnet", {}),
        ("msresnet", {"use_se": False}),
        ("msresnet", {"use_multiscale": False}),
        ("cnn1d", {}),
        ("resnet1d", {}),
        ("blstm", {}),
    ]
    for name, kw in cases:
        model = build(name, n_classes=4, **kw)
        out = model(x)
        params = sum(p.numel() for p in model.parameters())
        suffix = ("(" + ",".join(kw) + ")") if kw else ""
        print(f"{name}{suffix}: out={tuple(out.shape)} params={params / 1e4:.1f}万")

    y = torch.tensor([0, 0, 0, 1])
    logits = torch.randn(4, 4)
    w = class_weights(np.array([0, 0, 0, 0, 0, 0, 1, 2, 3]))
    for g in (0.0, 2.0):
        loss = FocalLoss(weight=w, gamma=g)(logits, y)
        print(f"focal gamma={g}: loss={loss.item():.4f}")
    print("OK")
