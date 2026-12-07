"""全局配置：路径、超参数、按患者划分（inter-patient，防止数据泄漏）。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # 预处理后的 npz
RAW_DIR = ROOT / "raw"            # MIT-BIH 原始记录（可选，离线时使用）
CKPT_DIR = ROOT / "ckpt"
FIG_DIR = ROOT / "figs"

for d in (DATA_DIR, CKPT_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ---------- 数据 ----------
FS = 360                 # MIT-BIH 采样率
PRE_SEC = 0.30           # R 峰之前
POST_SEC = 0.40          # R 峰之后
SEG_LEN = int(round((PRE_SEC + POST_SEC) * FS))   # 252（勿用 int()，浮点会得到 251）

# AAMI EC57 四分类映射（Q 类与起搏心搏按惯例剔除）
AAMI_MAP = {
    "N": ["N", "L", "R", "e", "j"],
    "S": ["A", "a", "J", "S"],
    "V": ["V", "E"],
    "F": ["F"],
}
CLASSES = ["N", "S", "V", "F"]
CLS2ID = {c: i for i, c in enumerate(CLASSES)}

# de Chazal 的 inter-patient 划分（写论文前请对照原文核对记录号）
DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124,
       201, 203, 205, 207, 208, 209, 215, 220, 223, 230]
DS2 = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212,
       213, 214, 219, 221, 222, 228, 231, 232, 233, 234]

# ---------- 训练 ----------
BATCH_SIZE = 128
EPOCHS = 40
LR = 1e-3
WEIGHT_DECAY = 1e-4
SEED = 42
FOCAL_GAMMA = 2.0        # 焦点损失 γ；消融实验时可设为 0 等价于加权交叉熵
NUM_WORKERS = 0
KFOLD = 5                # DS1 内部按记录交叉验证
