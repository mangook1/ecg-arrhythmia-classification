"""试跑一条记录，验证 wfdb 下载 + 标注映射 + 心搏分段是否可用。"""
import time

from config import CLS2ID
from prep_data import beats_from_record

if __name__ == "__main__":
    t0 = time.time()
    for rec in (100, 101):
        try:
            x, y = beats_from_record(rec, local=False)
            dist = {c: int((y == i).sum()) for c, i in CLS2ID.items()}
            print(f"record {rec}: shape={x.shape} dtype={x.dtype} 类别={dist}")
        except Exception as e:
            print(f"record {rec} 失败: {type(e).__name__}: {e}")
    print(f"耗时 {time.time() - t0:.1f}s")
