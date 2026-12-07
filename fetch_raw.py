"""并行 + 重试地下载 MIT-BIH 全部记录到 raw/（PhysioNet 偶发 502，单线程一次很难下全）。

用法：
    python fetch_raw.py              # 补齐缺失记录（已存在且非空的跳过）
    python fetch_raw.py --verify     # 只校验 raw/ 里 44 条记录是否齐全可读

下载完成后执行：
    python prep_data.py --local
"""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from config import DS1, DS2, RAW_DIR

BASE = "https://physionet.org/files/mitdb/1.0.0/"
EXTS = ("hea", "dat", "atr")
RECORDS = sorted(set(DS1) | set(DS2))
RETRIES = 5
WORKERS = 4
TIMEOUT = 90


def target(name: str, ext: str) -> Path:
    return RAW_DIR / f"{name}.{ext}"


def ok(p: Path) -> bool:
    return p.exists() and p.stat().st_size > 0


def fetch_file(name: str, ext: str) -> tuple:
    """下载单个文件；成功返回 (name, ext, 'ok')，否则 ('fail', 原因)。"""
    dst = target(name, ext)
    if ok(dst):
        return name, ext, "skip"
    url = f"{BASE}{name}.{ext}"
    for attempt in range(1, RETRIES + 1):
        try:
            with requests.get(url, stream=True, timeout=TIMEOUT) as r:
                if r.status_code != 200:
                    raise RuntimeError(f"HTTP {r.status_code}")
                tmp = dst.with_suffix(dst.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            f.write(chunk)
                if tmp.stat().st_size == 0:
                    raise RuntimeError("空文件")
                tmp.replace(dst)
            return name, ext, "ok"
        except Exception as e:
            if attempt == RETRIES:
                return name, ext, f"失败: {type(e).__name__} {e}"
            time.sleep(min(2 ** attempt + random.random(), 20))
    return name, ext, "失败"


def download():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(n, e) for n in (f"{r:03d}" for r in RECORDS) for e in EXTS]
    todo = [(n, e) for n, e in jobs if not ok(target(n, e))]
    print(f"共 {len(RECORDS)} 条记录 / {len(jobs)} 个文件，待补 {len(todo)} 个")
    if not todo:
        print("全部已存在，无需下载")
        return
    done = 0
    fails = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch_file, n, e): (n, e) for n, e in todo}
        for fu in as_completed(futs):
            n, e, st = fu.result()
            done += 1
            if st.startswith("失败"):
                fails.append((n, e, st))
                print(f"[{done}/{len(todo)}] {n}.{e} {st}")
            elif done % 10 == 0 or st == "ok":
                print(f"[{done}/{len(todo)}] {n}.{e} {st}")
    print(f"\n完成：成功 {len(todo) - len(fails)}，失败 {len(fails)}")
    for f in fails:
        print("  ", f)


def verify():
    miss = []
    for r in RECORDS:
        name = f"{r:03d}"
        for e in EXTS:
            if not ok(target(name, e)):
                miss.append(f"{name}.{e}")
    if miss:
        print(f"缺失 {len(miss)} 个文件：", ", ".join(miss[:20]), "..." if len(miss) > 20 else "")
    else:
        print(f"raw/ 中 {len(RECORDS)} 条记录的 hea/dat/atr 全部就绪")
    return not miss


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    if a.verify:
        verify()
    else:
        download()
        verify()
