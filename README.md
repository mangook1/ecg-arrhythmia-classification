# 基于多尺度残差网络的心电信号心律失常分类

**项目定位：离线心电心搏分类算法研究，不是实时心电监测系统。**

本仓库做的是"拿已经录好的心电数据做算法研究"：输入 MIT-BIH 心电记录，输出每一个心搏的类别（N 正常 / S 室上性 / V 室性 / F 融合），研究目标是在**按患者划分**的严格评估下，解决类别不平衡与跨患者泛化问题。

不包含：实时采集（串口/蓝牙/设备）、实时波形显示与报警、数据库与用户管理——这些属于"心电监测系统"，与本课题（算法设计）无关。

## 当前进度

| 模块 | 状态 |
|---|---|
| 数据管线（下载、标注映射、心搏分段） | ✅ 已完成，44 条记录全部切分，DS1 50 993 拍 / DS2 49 684 拍 |
| 模型（多尺度残差 + SE）与 3 个 baseline | ✅ 已实现，前向验证通过 |
| 训练与评估（5 折交叉验证、DS2 测试） | ✅ 脚本跑通 |
| 全量训练（40 epoch × 5 折，约 3 小时 CPU） | ⏳ 待运行 |
| 对比实验 / 消融 / Grad-CAM | ⏳ 待全量训练后产出 |

> 注意：`ckpt/` 目录（未纳入仓库）里若有权重，多为 1～2 epoch 的冒烟测试产物，**精度不可用**，不作为结果汇报。

## 1 环境

```bash
pip install torch numpy scipy wfdb matplotlib
```

CPU 即可训练。**实测**：单折单 epoch 约 55 秒（CPU，4 万样本），一折 40 epoch 约 37 分钟，5 折全跑约 3 小时；有显卡会快数倍。

## 2 获取数据

MIT-BIH Arrhythmia Database（PhysioNet，公开免费）。**PhysioNet 经常返回 502，建议直接用带重试的下载器**：

```bash
python fetch_raw.py          # 并行 4 线程 + 5 次重试，把 44 条记录下到 raw/（132 个文件，约 45MB）
python fetch_raw.py --verify # 校验 hea/dat/atr 是否齐全
python prep_data.py --local  # 从 raw/ 离线切分，生成 data/ds1.npz、data/ds2.npz
```

也可以在线模式 `python prep_data.py`（wfdb 直接拉取），但网络不稳时容易半途失败。

脚本会按 AAMI 标准把标注映射为 N/S/V/F 四类（剔除 Q 类与起搏心搏），切出 252 点心搏（R 峰前 0.3s、后 0.4s），逐拍归一化，并**按患者记录**划分：

| 文件 | 内容 |
|---|---|
| `data/ds1.npz` | DS1 的 22 条记录，50 993 个心搏（训练 + 5 折交叉验证） |
| `data/ds2.npz` | DS2 的 22 条记录，49 684 个心搏（**只在最终评估用一次**） |

> 记录号写在 `config.py` 的 `DS1` / `DS2` 里，**请对照 de Chazal 原论文核对一遍**再写进论文。`python check_data.py` 可核对记录数、类别分布与患者是否重叠。

## 3 运行

```bash
# 复现 baseline
python train.py --model cnn1d --tag cnn1d
python train.py --model resnet1d --tag resnet1d
python train.py --model blstm --tag blstm

# 主模型
python train.py --model msresnet --tag msresnet

# 消融实验（对应论文 5.5 节 A~D）
python train.py --model msresnet --no-multiscale --tag ablate_nomulti
python train.py --model msresnet --no-se        --tag ablate_nose
python train.py --model msresnet --gamma 0      --tag ablate_ce

# 在 DS2 上评估（输出 Acc / 宏F1 / 各类 Se、Sp / 混淆矩阵）
python evaluate.py --tag msresnet
python evaluate.py --tag cnn1d
```

## 4 文件说明

| 文件 | 作用 |
|---|---|
| `config.py` | 路径、超参、AAMI 映射、DS1/DS2 划分 |
| `prep_data.py` | 读原始记录 → 标注映射 → 心搏分段 → 存 npz |
| `dataset.py` | Dataset、类别权重、焦点损失 |
| `models.py` | 主模型（多尺度 + 残差 + SE）与 3 个 baseline |
| `train.py` | 5 折交叉验证训练，保存每折最优权重与 `*_cv.json` |
| `evaluate.py` | DS2 测试、指标计算、混淆矩阵图 |

## 5 论文实验表格模板（跑完直接填）

**对比实验（表 5-1）**

| 方法 | Acc | 宏平均 F1 | Se(N) | Se(S) | Se(V) | Se(F) |
|---|---|---|---|---|---|---|
| 1D-CNN | | | | | | |
| ResNet-1D | | | | | | |
| BLSTM | | | | | | |
| 本文方法 | | | | | | |

**消融实验（表 5-2）**

| 配置 | Acc | 宏平均 F1 | 说明 |
|---|---|---|---|
| A 完整模型 | | | — |
| B 去掉多尺度 | | | 验证多尺度作用 |
| C 去掉 SE | | | 验证注意力作用 |
| D 焦点损失→加权交叉熵 | | | 验证不平衡处理作用 |

## 6 已知限制（写进论文"不足"一节，别回避）

1. 仅使用 MLII 单导联，多导联融合未做。
2. 只做心搏级四分类，未做节律级（如房颤整段判定）。
3. DS1/DS2 划分沿用 de Chazal 方案，记录号需自行核对。
4. 未做模型压缩与边缘部署，落地时需另行量化。

## 7 常见问题

- **wfdb 下载慢/失败**：换用离线模式，或先用浏览器手动下载记录文件放入 `raw/`。
- **显存不足**：把 `config.py` 的 `BATCH_SIZE` 调到 64。
- **少数类指标低**：先确认是否按患者划分；再调 `FOCAL_GAMMA`（1.0 / 2.0 / 3.0 各试一次）。
- **结果波动大**：固定 `SEED`，并报告 5 折的均值 ± 标准差，不要只报最好的一次。
