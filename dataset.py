"""数据集与损失函数。"""
import numpy as np
import torch
from torch.utils.data import Dataset

from config import CLS2ID


class BeatDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = torch.as_tensor(x, dtype=torch.float32).unsqueeze(1)   # (N,1,L)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def load_split(tag: str):
    d = np.load(f"data/{tag}.npz")
    return d["x"], d["y"], d["record"]


def class_weights(y: np.ndarray) -> torch.Tensor:
    """平方根倒数频率加权（归一化到均值 1）。

    直接用倒数频率会把正常类（约 90%）压到 0.02 量级，模型几乎不学正常心搏，
    准确率崩掉；平方根倒数温和得多，是处理类别不平衡的常用折中。
    """
    counts = np.array([(y == i).sum() for i in range(len(CLS2ID))], dtype=np.float64)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


class FocalLoss(torch.nn.Module):
    """FL = -alpha_t * (1 - p_t)^gamma * log(p_t)；gamma=0 退化为加权交叉熵。"""

    def __init__(self, weight: torch.Tensor = None, gamma: float = 2.0):
        super().__init__()
        self.register_buffer("weight", weight if weight is not None else None)
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_p = torch.log_softmax(logits, dim=1)
        log_pt = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
        pt = log_pt.exp()
        loss = -((1 - pt) ** self.gamma) * log_pt
        if self.weight is not None:
            loss = loss * self.weight.to(logits.device)[target]
        return loss.mean()
