"""读取 MIT-BIH 原始记录，按 AAMI 标准映射标注并切分为心搏样本。

输出：
    data/ds1.npz  训练 + 验证（DS1 的 22 条记录）
    data/ds2.npz  最终测试（DS2 的 22 条记录）

用法：
    python prep_data.py              # 在线拉取（需联网，首次会缓存）
    python prep_data.py --local      # 从 raw/ 目录离线读取
"""
import argparse

import numpy as np
import wfdb
from scipy.signal import butter, filtfilt

from config import (AAMI_MAP, CLS2ID, DATA_DIR, DS1, DS2, FS, POST_SEC,
                    PRE_SEC, RAW_DIR, SEG_LEN)

SYM2CLS = {s: c for c, syms in AAMI_MAP.items() for s in syms}


def bandpass(sig: np.ndarray) -> np.ndarray:
    """0.5-40 Hz 带通，抑制基线漂移与高频噪声。"""
    b, a = butter(3, [0.5 / (FS / 2), 40 / (FS / 2)], btype="band")
    return filtfilt(b, a, sig)


def pick_lead(record) -> np.ndarray:
    """优先取 MLII 导联，其次取第一个通道。"""
    names = [s.upper() for s in record.sig_name]
    idx = names.index("MLII") if "MLII" in names else 0
    return record.p_signal[:, idx]


def load_record(rec_num: int, local: bool):
    """wfdb>=5 的用法：在线传 pn_dir='mitdb'；离线直接把记录路径传给 rdrecord。"""
    name = f"{rec_num:03d}"
    if local:
        base = str(RAW_DIR / name)
        sig = wfdb.rdrecord(base)
        ann = wfdb.rdann(base, "atr")
    else:
        sig = wfdb.rdrecord(name, pn_dir="mitdb")
        ann = wfdb.rdann(name, "atr", pn_dir="mitdb")
    return sig, ann


def beats_from_record(rec_num: int, local: bool):
    sig, ann = load_record(rec_num, local)
    x = bandpass(pick_lead(sig))
    xs, ys = [], []
    for peak, sym in zip(ann.sample, ann.symbol):
        cls = SYM2CLS.get(sym)
        if cls is None:          # 剔除 Q 类（未知/噪声）与起搏心搏
            continue
        beg = peak - int(PRE_SEC * FS)
        end = beg + SEG_LEN
        if beg < 0 or end > len(x):
            continue
        beat = x[beg:end].astype(np.float32)
        beat = (beat - beat.mean()) / (beat.std() + 1e-8)   # 逐拍归一化
        xs.append(beat)
        ys.append(CLS2ID[cls])
    return np.stack(xs) if xs else np.empty((0, SEG_LEN), np.float32), np.array(ys, np.int64)


def build(records, local: bool, tag: str):
    X, Y, R = [], [], []
    for r in records:
        try:
            x, y = beats_from_record(r, local)
        except Exception as e:                      # 单条记录失败不影响整体
            print(f"  ! record {r}: {e}")
            continue
        X.append(x)
        Y.append(y)
        R.append(np.full(len(y), r, np.int32))
        print(f"  record {r:03d}: {len(y)} beats")
    X = np.concatenate(X)
    Y = np.concatenate(Y)
    R = np.concatenate(R)
    out = DATA_DIR / f"{tag}.npz"
    np.savez_compressed(out, x=X, y=Y, record=R)
    counts = {c: int((Y == i).sum()) for c, i in CLS2ID.items()}
    print(f"[{tag}] 保存 {out}  样本 {len(Y)}  类别分布 {counts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--local", action="store_true", help="从 raw/ 目录离线读取")
    args = ap.parse_args()

    print("== DS1（训练/验证）==")
    build(DS1, args.local, "ds1")
    print("== DS2（测试）==")
    build(DS2, args.local, "ds2")


if __name__ == "__main__":
    main()
