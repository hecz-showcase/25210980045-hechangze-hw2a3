# HW2 语义分割（U-Net）

本项目使用 `src/` 下的脚本完成 Stanford Background Dataset 的语义分割训练、测试与可视化。  

## 1. 项目结构

```text
hw2/
├── src/
│   ├── dataset.py      # 划分 train/val/test，构建 DataLoader
│   ├── model_unet.py   # U-Net 模型
│   ├── losses.py       # CE / Dice / CE+Dice 损失
│   ├── metrics.py      # Pixel Acc / mIoU 等指标
│   ├── train.py        # 训练脚本
│   ├── evaluate.py     # 测试脚本
│   └── visualize.py    # 训练曲线可视化
├── iccv09Data/         # 数据集目录（images/ 与 labels/）
├── splits/             # 数据划分文件（自动生成）
├── checkpoints/        # 模型权重输出目录
├── outputs/            # 训练日志、测试指标、可视化图片
└── requirements.txt
```

## 2. 环境配置

在项目根目录执行：

```bash
cd /path/to/hw2
conda activate env
python -m pip install -U pip
pip install -r requirements.txt
```

## 3. 数据准备

脚本默认数据根目录是 `iccv09Data`（在 `src/train.py` 和 `src/evaluate.py` 中由 `DATA_ROOT` 指定）。  
请确保目录结构如下：

```text
iccv09Data/
├── images/*.jpg
└── labels/*.regions.txt
```

## 4. 训练

### 4.1 先配置训练参数

在 `src/train.py` 顶部配置区按需修改：

- `DATA_ROOT`, `SPLITS_DIR`
- `EPOCHS`, `BATCH_SIZE`, `LEARNING_RATE`
- `LOSS_NAME`（`ce` / `dice` / `ce_dice`）
- `USE_AMP`, `AMP_DTYPE`

### 4.2 启动训练

```bash
python src/train.py
```

训练产物（默认）：

- 最优权重：`checkpoints/best_miou_*.pth`
- 训练历史：`outputs/train_history_*.json`

## 5. 测试（评估）

在 `src/evaluate.py` 顶部配置区检查并修改以下项：

- `CHECKPOINT_PATH`：建议改为训练实际输出文件，例如  
  `Path("checkpoints/best_miou_*.pth")`
- `SPLIT_FILE`：默认 `Path("splits/test.txt")`
- `DATA_ROOT`：默认 `Path("iccv09Data")`

运行测试：

```bash
python src/evaluate.py
```

默认会输出并保存：

- 控制台打印 JSON 指标
- `outputs/test_metrics_*.json`

## 6. 训练曲线可视化

在 `src/visualize.py` 顶部配置区将 `HISTORY_PATH` 与训练输出保持一致，建议设置为：

```python
HISTORY_PATH = "outputs/train_history_*.json"
```

运行：

```bash
python src/visualize.py
```

默认生成：

- `outputs/figures_ce/loss_curves.png`
- `outputs/figures_ce/val_metrics_curves.png`
- `outputs/figures_ce/training_summary.png`

## 7. 一套完整流程（推荐顺序）

```bash
conda activate env
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
python src/visualize.py
```

## 8. 常见问题

1. **测试报找不到 checkpoint**  
   将 `src/evaluate.py` 的 `CHECKPOINT_PATH` 改成训练实际输出路径（默认是 `best_miou_ce1.pth`）。

2. **可视化报找不到 history 文件**  
   将 `src/visualize.py` 的 `HISTORY_PATH` 改成训练实际输出路径（默认是 `train_history_ce1.json`）。

3. **CUDA 不可用**  
   `train.py` 会自动回退到 CPU；如需 GPU，请确认当前环境下 `torch.cuda.is_available()` 为 `True`。
