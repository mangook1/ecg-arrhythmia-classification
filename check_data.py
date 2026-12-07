"""数据集完整性核对：记录数、样本量、类别分布、是否有患者重叠。"""
import numpy as np

from config import CLASSES, CLS2ID, DS1, DS2

if __name__ == "__main__":
    d1 = np.load("data/ds1.npz")
    d2 = np.load("data/ds2.npz")

    for tag, d, expect in (("DS1", d1, DS1), ("DS2", d2, DS2)):
        x, y, rec = d["x"], d["y"], d["record"]
        uniq = sorted(set(rec.tolist()))
        dist = {c: int((y == i).sum()) for c, i in CLS2ID.items()}
        pct = {c: f"{v / len(y) * 100:.1f}%" for c, v in dist.items()}
        print(f"[{tag}] 样本={len(y)} 形状={x.shape} 记录数={len(uniq)}/{len(expect)}")
        print(f"      类别分布={dist}")
        print(f"      占比={pct}")
        missing = sorted(set(expect) - set(uniq))
        if missing:
            print(f"      !! 缺少记录: {missing}")
        if x.shape[0] != y.shape[0] or x.shape[1] != 252:
            print("      !! 形状异常")
        if np.isnan(x).any():
            print("      !! 含 NaN")

    overlap = set(d1["record"].tolist()) & set(d2["record"].tolist())
    print(f"\n患者重叠检查: {'无重叠（正确）' if not overlap else f'!! 重叠 {sorted(overlap)}'}")
    print(f"DS1 记录号: {sorted(set(d1['record'].tolist()))}")
    print(f"DS2 记录号: {sorted(set(d2['record'].tolist()))}")
