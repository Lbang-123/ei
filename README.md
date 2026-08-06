# Drowning Detection System

基于改进 YOLO 的**婴幼儿泳池溺水前兆检测系统**。

## 项目结构

```
drowning-detection/
├── train.py              # YOLOv5 训练脚本
├── val.py                # YOLOv5 验证脚本
├── detect.py             # YOLOv5 推理脚本（图片/视频/摄像头）
├── models/
│   ├── BATNet.yaml       # BATNet 模型结构（BiFPN + CAM 注意力）
│   ├── common.py         # 包含 CAM 注意力模块源码
│   └── yolo.py           # 模型解析器（支持 CAM、C3_Res2Net）
├── utils/
│   ├── loss.py           # ComputeLossOTA（OTA + EIoU Loss）
│   ├── dataloaders.py    # 数据加载
│   ├── augmentations.py  # 数据增强
│   └── ...
├── data/
│   └── drowning.yaml     # 溺水检测数据集配置
├── scripts/
│   ├── download_datasets.py  # 数据集下载脚本
│   ├── convert_datasets.py   # 数据集格式转换脚本
│   └── train_baseline.py     # Baseline 训练脚本
├── datasets/
│   └── drowning/
│       ├── images/  (train/ val/ test/)
│       └── labels/  (train/ val/ test/)
└── weights/
    ├── BATNet.pt          # BATNet 预训练权重
    └── BATNet.onnx        # ONNX 导出（嵌入式部署）
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据集

```bash
# 方式A: 自动下载（需要 Kaggle/Roboflow API key）
python scripts/download_datasets.py --all

# 方式B: 手动下载
# Kaggle Infant Swimming: https://www.kaggle.com/datasets/meizhiqiang/dataset-of-infants-swimming
# Roboflow Drowning: https://universe.roboflow.com/yolo-dataset-tu46h/drowning-and-slip-detection-4rizk
# CSDN 泳池溺水: https://blog.csdn.net/FL1623863129/article/details/156486909

# 转换为统一格式
python scripts/convert_datasets.py --source <下载目录> --format yolo
```

训练论文实验前，先运行只读数据审计。该命令不会移动或删除现有数据：

```bash
python scripts/audit_dataset.py \
  --dataset datasets/drowning \
  --output-dir reports/data_audit \
  --seed 42
```

重点检查 `reports/data_audit/REPORT.md` 和
`reports/data_audit/proposed_group_split.csv`。建议划分会将同一视频帧和近重复图片
放入同一个集合，并排除离线增强图片；确认清单后再生成正式训练集。

### 3. 训练 Baseline

```bash
# YOLOv5s baseline
python scripts/train_baseline.py --model yolov5s

# BATNet baseline
python scripts/train_baseline.py --model batnet

# 全部 baseline
python scripts/train_baseline.py --all
```

### 4. 验证模型

```bash
python val.py --weights runs/train/baseline_batnet/weights/best.pt \
              --data data/drowning.yaml \
              --imgsz 960
```

### 5. 推理

```bash
# 单张图片
python detect.py --weights runs/train/baseline_batnet/weights/best.pt \
                 --source test_image.jpg --data data/drowning.yaml

# 视频
python detect.py --weights runs/train/baseline_batnet/weights/best.pt \
                 --source pool_video.mp4 --data data/drowning.yaml

# 摄像头（实时）
python detect.py --weights runs/train/baseline_batnet/weights/best.pt \
                 --source 0 --data data/drowning.yaml
```

## 类别定义

| ID | 类别 | 说明 |
|----|------|------|
| 0 | active_drowning | 主动溺水（挣扎、扑腾） |
| 1 | passive_drowning | 被动溺水（静止、漂浮） |
| 2 | swimming | 正常游泳 |

## BATNet 架构创新点

1. **CAM 注意力模块** — 多路膨胀卷积(1/3/5) + 加权融合，捕获多尺度上下文
2. **BiFPN 特征融合** — P3/P4/P5 同时跨尺度融合
3. **OTA + EIoU Loss** — 最优传输标签分配 + Efficient IoU

## 硬件要求

- GPU: NVIDIA GPU with ≥4GB VRAM (推荐 8GB+)
- RAM: ≥16GB
- 训练时间: ~4-8 hours (单卡)
