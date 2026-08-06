#!/usr/bin/env python3
"""
Baseline 训练脚本
一键运行 YOLOv5s baseline 和 BATNet baseline 训练

用法:
  # 训练 YOLOv5s baseline
  python scripts/train_baseline.py --model yolov5s

  # 训练 BATNet baseline
  python scripts/train_baseline.py --model batnet

  # 训练所有 baseline
  python scripts/train_baseline.py --all
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

# 项目根目录
ROOT = Path(__file__).parent.parent
os.chdir(str(ROOT))

# ============================================================
# 训练配置
# ============================================================
CONFIG = {
    # 数据集
    'data': 'data/drowning.yaml',

    # 默认训练参数
    'epochs': 100,
    'imgsz': 960,         # 高分辨率（婴幼儿体型小，需要大图）
    'batch_size': 16,     # 根据GPU显存调整
    'workers': 4,
    'device': '0',        # GPU 设备，CPU 用 'cpu'
    'patience': 20,       # 早停轮数

    # 模型配置
    'yolov5s': {
        'weights': 'yolov5s.pt',            # COCO 预训练权重
        'cfg': 'models/yolov5s.yaml',       # 需要从官方下载或生成
        'name': 'baseline_yolov5s',
    },
    'batnet': {
        'weights': 'weights/BATNet.pt',     # BATNet 预训练权重
        'cfg': 'models/BATNet.yaml',
        'name': 'baseline_batnet',
    },
    'yolov5n': {
        'weights': 'yolov5n.pt',
        'cfg': 'models/yolov5n.yaml',
        'name': 'baseline_yolov5n',
    },
}


def check_dataset():
    """检查数据集是否就绪"""
    data_yaml = ROOT / CONFIG['data']
    if not data_yaml.exists():
        print(f"[ERROR] 数据集配置文件不存在: {data_yaml}")
        return False

    dataset_dir = ROOT / 'datasets' / 'drowning'
    train_imgs = list((dataset_dir / 'images' / 'train').glob('*'))
    val_imgs = list((dataset_dir / 'images' / 'val').glob('*'))

    if not train_imgs:
        print(f"[ERROR] 训练集为空！请先下载并转换数据集:")
        print(f"  python scripts/download_datasets.py --all")
        print(f"  python scripts/convert_datasets.py --source <下载目录> --format yolo")
        return False

    print(f"[OK] 数据集就绪: {len(train_imgs)} 训练图片, {len(val_imgs)} 验证图片")
    return True


def download_pretrained_weights(model_name):
    """下载 YOLOv5 预训练权重"""
    weights_dir = ROOT / 'weights'
    weights_dir.mkdir(exist_ok=True)

    weight_file = CONFIG[model_name]['weights']
    weight_path = weights_dir / weight_file if '/' not in weight_file else ROOT / weight_file

    if weight_path.exists():
        print(f"[OK] 权重文件已存在: {weight_path}")
        return True

    # 从 Ultralytics 下载 YOLOv5 预训练权重
    if model_name in ('yolov5s', 'yolov5n'):
        import urllib.request
        url = f"https://github.com/ultralytics/yolov5/releases/download/v6.0/{weight_file}"
        print(f"下载 {url} ...")
        try:
            urllib.request.urlretrieve(url, weight_path)
            print(f"[OK] 下载完成: {weight_path}")
            return True
        except Exception as e:
            print(f"[ERROR] 下载失败: {e}")
            print(f"请手动下载到: {weight_path}")
            return False
    return True


def generate_yolov5_config(model_name):
    """生成标准 YOLOv5 的 yaml 配置文件"""
    cfg_path = ROOT / CONFIG[model_name]['cfg']

    if cfg_path.exists():
        print(f"[OK] 配置文件已存在: {cfg_path}")
        return True

    # 检查 models 目录下的 yaml
    models_dir = ROOT / 'models'
    existing_yamls = list(models_dir.glob('yolov5*.yaml'))
    if existing_yamls:
        # 如果有其他 yolov5 yaml，可能需要从 hubconf 动态生成
        pass

    # YOLOv5s 标准配置
    nc = 3  # active_drowning, passive_drowning, swimming
    if model_name == 'yolov5s':
        depth_multiple = 0.33
        width_multiple = 0.50
    elif model_name == 'yolov5n':
        depth_multiple = 0.33
        width_multiple = 0.25
    else:
        depth_multiple = 0.33
        width_multiple = 0.50

    # YOLOv5 v6.0 标准 backbone + head
    content = f"""# YOLOv5 v6.0 {model_name} config for Drowning Detection
# Parameters
nc: {nc}  # number of classes
depth_multiple: {depth_multiple}  # model depth multiple
width_multiple: {width_multiple}  # layer channel multiple
anchors:
  - [10,13, 16,30, 33,23]  # P3/8
  - [30,61, 62,45, 59,119]  # P4/16
  - [116,90, 156,198, 373,326]  # P5/32

# YOLOv5 v6.0 backbone
backbone:
  # [from, number, module, args]
  [[-1, 1, Conv, [64, 6, 2, 2]],  # 0-P1/2
   [-1, 1, Conv, [128, 3, 2]],  # 1-P2/4
   [-1, 3, C3, [128]],
   [-1, 1, Conv, [256, 3, 2]],  # 3-P3/8
   [-1, 6, C3, [256]],
   [-1, 1, Conv, [512, 3, 2]],  # 5-P4/16
   [-1, 9, C3, [512]],
   [-1, 1, Conv, [1024, 3, 2]],  # 7-P5/32
   [-1, 3, C3, [1024]],
   [-1, 1, SPPF, [1024, 5]],  # 9
  ]

# YOLOv5 v6.0 head
head:
  [[-1, 1, Conv, [512, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],
   [[-1, 6], 1, Concat, [1]],  # cat backbone P4
   [-1, 3, C3, [512, False]],  # 13

   [-1, 1, Conv, [256, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],
   [[-1, 4], 1, Concat, [1]],  # cat backbone P3
   [-1, 3, C3, [256, False]],  # 17 (P3/8-small)

   [-1, 1, Conv, [256, 3, 2]],
   [[-1, 14], 1, Concat, [1]],  # cat head P4
   [-1, 3, C3, [512, False]],  # 20 (P4/16-medium)

   [-1, 1, Conv, [512, 3, 2]],
   [[-1, 10], 1, Concat, [1]],  # cat head P5
   [-1, 3, C3, [1024, False]],  # 23 (P5/32-large)

   [[17, 20, 23], 1, Detect, [nc, anchors]],  # Detect(P3, P4, P5)
  ]
"""
    # 使用默认锚框而不是自定义值的替代方案：不指定anchors让YOLOv5自动计算
    content_v2 = f"""# YOLOv5 v6.0 {model_name} config for Drowning Detection
# Parameters
nc: {nc}
depth_multiple: {depth_multiple}
width_multiple: {width_multiple}

# YOLOv5 v6.0 backbone
backbone:
  [[-1, 1, Conv, [64, 6, 2, 2]],
   [-1, 1, Conv, [128, 3, 2]],
   [-1, 3, C3, [128]],
   [-1, 1, Conv, [256, 3, 2]],
   [-1, 6, C3, [256]],
   [-1, 1, Conv, [512, 3, 2]],
   [-1, 9, C3, [512]],
   [-1, 1, Conv, [1024, 3, 2]],
   [-1, 3, C3, [1024]],
   [-1, 1, SPPF, [1024, 5]],
  ]

# YOLOv5 v6.0 head
head:
  [[-1, 1, Conv, [512, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],
   [[-1, 6], 1, Concat, [1]],
   [-1, 3, C3, [512, False]],

   [-1, 1, Conv, [256, 1, 1]],
   [-1, 1, nn.Upsample, [None, 2, 'nearest']],
   [[-1, 4], 1, Concat, [1]],
   [-1, 3, C3, [256, False]],

   [-1, 1, Conv, [256, 3, 2]],
   [[-1, 14], 1, Concat, [1]],
   [-1, 3, C3, [512, False]],

   [-1, 1, Conv, [512, 3, 2]],
   [[-1, 10], 1, Concat, [1]],
   [-1, 3, C3, [1024, False]],

   [[17, 20, 23], 1, Detect, [nc]],
  ]
"""

    with open(cfg_path, 'w') as f:
        f.write(content_v2)
    print(f"[OK] 生成配置文件: {cfg_path}")
    return True


def run_training(model_name):
    """运行训练"""
    cfg = CONFIG[model_name]
    weights_path = ROOT / 'weights' / cfg['weights'] if '/' not in cfg['weights'] else ROOT / cfg['weights']
    cfg_path = ROOT / cfg['cfg']
    data_path = ROOT / CONFIG['data']

    if not data_path.exists():
        print(f"[ERROR] 数据集配置不存在: {data_path}")
        return False

    # 构建训练命令
    cmd = [
        sys.executable, str(ROOT / 'train.py'),
        '--weights', str(weights_path),
        '--cfg', str(cfg_path),
        '--data', str(data_path),
        '--epochs', str(CONFIG['epochs']),
        '--imgsz', str(CONFIG['imgsz']),
        '--batch-size', str(CONFIG['batch_size']),
        '--workers', str(CONFIG['workers']),
        '--device', CONFIG['device'],
        '--patience', str(CONFIG['patience']),
        '--name', cfg['name'],
        '--exist-ok',  # 覆盖已存在的输出目录
        '--save-period', '10',  # 每10轮保存一次
    ]

    print("\n" + "=" * 60)
    print(f"开始训练: {model_name}")
    print("=" * 60)
    print(f"  权重: {weights_path}")
    print(f"  配置: {cfg_path}")
    print(f"  数据: {data_path}")
    print(f"  轮数: {CONFIG['epochs']}")
    print(f"  图片尺寸: {CONFIG['imgsz']}")
    print(f"  Batch Size: {CONFIG['batch_size']}")
    print()
    print(f"  完整命令:")
    print(f"  {' '.join(cmd)}")
    print()

    try:
        subprocess.run(cmd, check=True)
        print(f"\n[OK] {model_name} 训练完成！")
        print(f"  结果保存在: runs/train/{cfg['name']}/")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n[ERROR] 训练失败 (exit code {e.returncode})")
        return False
    except KeyboardInterrupt:
        print(f"\n[INFO] 训练被用户中断")
        return False


def main():
    parser = argparse.ArgumentParser(description='溺水检测 Baseline 训练')
    parser.add_argument('--model', type=str, default='yolov5s',
                        choices=['yolov5s', 'yolov5n', 'batnet'],
                        help='要训练的模型 (default: yolov5s)')
    parser.add_argument('--all', action='store_true',
                        help='训练所有 baseline 模型')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数 (default: 100)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (default: 16)')
    parser.add_argument('--imgsz', type=int, default=None,
                        help='图片尺寸 (default: 960)')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (default: 0, CPU用cpu)')
    parser.add_argument('--check-only', action='store_true',
                        help='仅检查环境和数据集，不训练')

    args = parser.parse_args()

    # 更新配置
    if args.epochs:
        CONFIG['epochs'] = args.epochs
    if args.batch_size:
        CONFIG['batch_size'] = args.batch_size
    if args.imgsz:
        CONFIG['imgsz'] = args.imgsz
    if args.device:
        CONFIG['device'] = args.device

    print("=" * 60)
    print("溺水检测 Baseline 训练")
    print("=" * 60)
    print(f"  项目目录: {ROOT}")
    print(f"  Python: {sys.executable}")
    print(f"  GPU: {CONFIG['device']}")
    print()

    # 检查数据集
    if not check_dataset():
        print()
        print("[INFO] 请先下载并准备数据集:")
        print("  Step 1: python scripts/download_datasets.py --all")
        print("  Step 2: 将下载的数据集解压到 datasets/drowning/_downloads/")
        print("  Step 3: python scripts/convert_datasets.py --source <目录>")
        return

    if args.check_only:
        print("\n[OK] 环境检查通过！")
        return

    # 训练模型
    models_to_train = []
    if args.all:
        models_to_train = ['yolov5s', 'batnet']
    else:
        models_to_train = [args.model]

    results = {}
    for model in models_to_train:
        # 准备模型文件
        if model in ('yolov5s', 'yolov5n'):
            if not download_pretrained_weights(model):
                print(f"[WARNING] 跳过 {model}（权重下载失败）")
                continue
            generate_yolov5_config(model)
        elif model == 'batnet':
            # BATNet 权重和配置应该已经存在
            weights_path = ROOT / CONFIG['batnet']['weights']
            cfg_path = ROOT / CONFIG['batnet']['cfg']
            if not weights_path.exists():
                print(f"[WARNING] BATNet 权重不存在: {weights_path}")
                print(f"  将继续训练（从头开始）")
            if not cfg_path.exists():
                print(f"[ERROR] BATNet 配置文件不存在: {cfg_path}")
                continue

        # 运行训练
        success = run_training(model)
        results[model] = success

    # 总结
    print("\n" + "=" * 60)
    print("训练总结")
    print("=" * 60)
    for model, success in results.items():
        status = "✓ 完成" if success else "✗ 失败"
        print(f"  {model}: {status}")
    print()
    print("查看训练结果:")
    for model in models_to_train:
        if results.get(model):
            name = CONFIG[model]['name']
            print(f"  {model}: runs/train/{name}/")


if __name__ == '__main__':
    main()
