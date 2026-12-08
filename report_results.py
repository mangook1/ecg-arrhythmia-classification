"""汇总实验结果为论文可用的表格（读取 ckpt/*_cv.json 与 *_ds2.json）。

用法：
    python report_results.py            # 生成 实验结果.md 并打印到控制台
"""
import json
import sys
from pathlib import Path

from config import CKPT_DIR, CLASSES

try:                       # Windows 控制台默认 GBK，避免中文乱码
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

OUT = Path("实验结果.md")

# 5 折实验的 tag（顺序即表格顺序）
MAIN = ["msresnet"]
BASELINES = ["cnn1d", "resnet1d", "blstm"]
ABLATIONS = {
    "msresnet": "A 完整模型",
    "ablate_nomulti": "B 去掉多尺度（单尺度核长 5）",
    "ablate_nose": "C 去掉 SE 注意力",
    "ablate_ce": "D 焦点损失 → 加权交叉熵",
}


def load_cv(tag):
    p = CKPT_DIR / f"{tag}_cv.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def load_ds2(tag):
    p = CKPT_DIR / f"{tag}_ds2.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def fmt(v, n=4):
    return f"{v:.{n}f}" if isinstance(v, (int, float)) else "—"


def row(tag, label):
    cv, ds2 = load_cv(tag), load_ds2(tag)
    if not cv and not ds2:
        return None
    folds = cv.get("folds", []) if cv else []
    if folds:
        accs = [f["acc"] for f in folds]
        f1s = [f["f1"] for f in folds]
        m = lambda xs: sum(xs) / len(xs)
        d = lambda xs: (sum((x - m(xs)) ** 2 for x in xs) / len(xs)) ** 0.5
        acc_cv = f"{m(accs):.4f} ± {d(accs):.4f}"
        f1_cv = f"{m(f1s):.4f} ± {d(f1s):.4f}"
    elif cv:
        acc_cv = fmt(cv.get("mean_acc"))
        f1_cv = f"{cv.get('mean_f1', 0):.4f} ± {cv.get('std_f1', 0):.4f}"
    else:
        acc_cv = f1_cv = "—"
    if ds2:
        se = ds2["sensitivity"]
        return [label, acc_cv, f1_cv, fmt(ds2["acc"]), fmt(ds2["macro_f1"])] + [fmt(v) for v in se]
    return [label, acc_cv, f1_cv, "—", "—"] + ["—"] * 4


def main():
    lines = []
    head = ["方法", "5折 val Acc", "5折 val macroF1", "DS2 Acc", "DS2 macroF1"] + [f"Se({c})" for c in CLASSES]

    # ---- 对比实验 ----
    rows = []
    for tag in MAIN + BASELINES:
        r = row(tag, tag)
        if r:
            rows.append(r)
    if rows:
        lines.append("## 表 1 对比实验（按患者划分，DS2 仅测试一次）\n")
        lines.append("| " + " | ".join(head) + " |")
        lines.append("|" + "---|" * len(head))
        for r in rows:
            lines.append("| " + " | ".join(r) + " |")
        lines.append("")

    # ---- 消融实验 ----
    ab = []
    for tag, label in ABLATIONS.items():
        r = row(tag, label)
        if r:
            ab.append(r)
    if len(ab) > 1:
        lines.append("## 表 2 消融实验\n")
        lines.append("| 配置 | 5折 val Acc | 5折 val macroF1 | DS2 Acc | DS2 macroF1 | Se(N) | Se(S) | Se(V) | Se(F) |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for r in ab:
            lines.append("| " + " | ".join(r) + " |")
        lines.append("")

    # ---- 目标对照 ----
    main_ds2 = load_ds2("msresnet")
    base_ds2 = load_ds2("cnn1d")
    if main_ds2:
        checks = []
        if base_ds2:
            gain = (main_ds2["macro_f1"] - base_ds2["macro_f1"]) * 100
            checks.append(("宏平均 F1 较 1D-CNN 提升 ≥ 5 个百分点", f"实际 {gain:+.1f} 个百分点", gain >= 5))
        checks.append(("V 类敏感度 ≥ 0.90", f"实际 {main_ds2['sensitivity'][2]:.3f}", main_ds2["sensitivity"][2] >= 0.90))
        checks.append(("S 类敏感度 ≥ 0.80", f"实际 {main_ds2['sensitivity'][1]:.3f}", main_ds2["sensitivity"][1] >= 0.80))
        checks.append(("总体准确率 ≥ 95%", f"实际 {main_ds2['acc']:.3f}", main_ds2["acc"] >= 0.95))
        lines.append("## 表 3 开题目标对照\n")
        lines.append("| 指标目标 | 实测 | 是否达到 |")
        lines.append("|---|---|---|")
        for name, actual, ok in checks:
            lines.append(f"| {name} | {actual} | {'✅' if ok else '❌'} |")
        lines.append("")

    # ---- 混淆矩阵 ----
    if main_ds2:
        cm = main_ds2["confusion"]
        lines.append("## 表 4 混淆矩阵（DS2，行=真实，列=预测）\n")
        lines.append("| 真实\\预测 | " + " | ".join(CLASSES) + " |")
        lines.append("|---|" + "---|" * len(CLASSES))
        for i, c in enumerate(CLASSES):
            lines.append(f"| **{c}** | " + " | ".join(str(v) for v in cm[i]) + " |")
        lines.append("")

    text = "\n".join(lines) if lines else "尚未找到可用结果文件（ckpt/*_cv.json、*_ds2.json）。\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"\n已写入 {OUT}")


if __name__ == "__main__":
    main()
