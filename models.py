"""模型定义：多尺度残差网络（主模型）与三个 baseline。

主模型 = 多尺度并行卷积（3/5/7） + 残差块 + SE 通道注意力 + 全局平均池化分类头。
消融时可分别用 use_multiscale / use_se 关闭对应模块。
"""
import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, ch: int, r: int = 8):
        super().__init__()
        self.fc1 = nn.Linear(ch, max(ch // r, 4))
        self.fc2 = nn.Linear(max(ch // r, 4), ch)

    def forward(self, x):                       # x: (B,C,L)
        s = x.mean(dim=2)                       # (B,C)
        s = torch.sigmoid(self.fc2(torch.relu(self.fc1(s))))
        return x * s.unsqueeze(2)


class ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=1, bias=False)
        self.b2 = nn.BatchNorm1d(ch)

    def forward(self, x):
        y = self.b1(self.c1(x))
        y = torch.relu(y)
        y = self.b2(self.c2(y))
        return torch.relu(x + y)


class MultiScaleResNet(nn.Module):
    def __init__(self, n_classes: int = 4, width: int = 32,
                 use_multiscale: bool = True, use_se: bool = True):
        super().__init__()
        self.use_multiscale, self.use_se = use_multiscale, use_se
        if use_multiscale:
            self.br = nn.ModuleList([
                nn.Sequential(nn.Conv1d(1, width, k, padding=k // 2, bias=False),
                              nn.BatchNorm1d(width), nn.ReLU())
                for k in (3, 5, 7)
            ])
            ch = width * 3
        else:
            self.br = nn.ModuleList([
                nn.Sequential(nn.Conv1d(1, width * 3, 5, padding=2, bias=False),
                              nn.BatchNorm1d(width * 3), nn.ReLU())
            ])
            ch = width * 3
        self.se = SEBlock(ch) if use_se else nn.Identity()
        self.blocks = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(ch, n_classes)

    def forward(self, x):                       # x: (B,1,L)
        feats = [b(x) for b in self.br]
        x = torch.cat(feats, dim=1) if len(feats) > 1 else feats[0]
        x = self.se(x)
        x = self.blocks(x)
        x = self.pool(x).squeeze(2)
        return self.fc(self.drop(x))


# ---------------- baseline ----------------

class CNN1D(nn.Module):
    """最简 1D-CNN：4 层卷积 + 全局池化。"""

    def __init__(self, n_classes: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, 32, 7, padding=3, bias=False), nn.BatchNorm1d(32), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(32, 64, 5, padding=2, bias=False), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(128, 128, 3, padding=1, bias=False), nn.BatchNorm1d(128), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        return self.fc(self.net(x).squeeze(2))


class ResNet1D(nn.Module):
    """残差结构 baseline：单尺度残差堆叠。"""

    def __init__(self, n_classes: int = 4, ch: int = 64):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2, bias=False),
                                  nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(ch, n_classes)

    def forward(self, x):
        x = self.blocks(self.stem(x))
        return self.fc(self.pool(x).squeeze(2))


class BLSTM(nn.Module):
    """双向 LSTM baseline。"""

    def __init__(self, n_classes: int = 4, hidden: int = 64):
        super().__init__()
        self.rnn = nn.LSTM(1, hidden, num_layers=2, batch_first=True,
                           bidirectional=True, dropout=0.2)
        self.fc = nn.Linear(hidden * 2, n_classes)

    def forward(self, x):                       # x: (B,1,L)
        h, _ = self.rnn(x.transpose(1, 2))      # (B,L,2H)
        return self.fc(h.mean(dim=1))


BUILDERS = {
    "msresnet": MultiScaleResNet,
    "cnn1d": CNN1D,
    "resnet1d": ResNet1D,
    "blstm": BLSTM,
}


def build(name: str, **kw) -> nn.Module:
    return BUILDERS[name](**kw)
