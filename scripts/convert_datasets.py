#!/usr/bin/env python3
"""
数据集格式统一转换脚本
将不同来源的数据集统一转换为 YOLO 格式，合并到目标目录

支持的输入格式:
- YOLO 格式 (class x_center y_center width height) -> 直接拷贝
- VOC XML 格式 -> 转换为 YOLO 格式
- Roboflow YOLOv5 格式 -> 重新映射类别ID

统一的类别映射 (4类):
  0: normal_swimming      正常游泳
  1: struggling           挣扎（溺水前兆）
  2: drowning             溺水
  3: drowning_head_down   头朝下溺水
"""

import os
import sys
import shutil
import argparse
from pathlib import Path
from collections import defaultdict
import xml.etree.ElementTree as ET

# 项目根目录
ROOT = Path(__file__).parent.parent
DATASET_DIR = ROOT / 'datasets' / 'drowning'
DOWNLOAD_DIR = DATASET_DIR / '_downloads'

# ============================================================
# 类别映射表
# 将各数据集的原始类别映射到统一类别ID
# ============================================================

# Kaggle Infant Swimming Dataset 的标注有 2 类: normal, drowning
KAGGLE_CLASS_MAP = {
    'normal': 0,      # -> normal_swimming
    'drowning': 1,    # -> struggling (婴幼儿溺水前兆表现)
    'swimming': 0,    # -> normal_swimming
}

# Roboflow Drowning Detection 的标注有 5 类
ROBOFLOW_CLASS_MAP = {
    'drowning': 2,        # -> drowning
    'slipping': 1,        # -> struggling
    'floundering': 1,     # -> struggling
    'swimming': 0,        # -> normal_swimming
    'normal': 0,          # -> normal_swimming
    'normal behavior': 0,  # -> normal_swimming
}

# CSDN 泳池溺水数据集 (3523张) 的标注有 4 类
CSDN_3523_CLASS_MAP = {
    'drowning': 2,          # -> drowning
    'floundering': 1,       # -> struggling
    'normal': 0,            # -> normal_swimming
    'swimming': 0,          # -> normal_swimming
}

# CSDN 泳池溺水数据集 (8275张) 的标注有 4 类
CSDN_8275_CLASS_MAP = {
    'Drowning': 2,              # -> drowning
    'Drowning-headdown': 3,     # -> drowning_head_down
    'Person out of water': 0,   # -> normal_swimming (在水外的人，非溺水)
    'Swimming': 0,              # -> normal_swimming
}

# CSDN 泳池溺水数据集 (4599张) 的标注有 2 类
CSDN_4599_CLASS_MAP = {
    'drowning': 2,      # -> drowning
    'swimming': 0,      # -> normal_swimming
}


def voc_to_yolo(xml_path, img_w, img_h):
    """
    将 VOC XML 格式标注转为 YOLO 格式

    VOC XML:
    <annotation>
        <size><width>W</width><height>H</height></size>
        <object>
            <name>class_name</name>
            <bndbox>
                <xmin>x1</xmin><ymin>y1</ymin>
                <xmax>x2</xmax><ymax>y2</ymax>
            </bndbox>
        </object>
    </annotation>

    YOLO: class x_center y_center width height (归一化)
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    yolo_lines = []
    for obj in root.findall('object'):
        cls_name = obj.find('name').text
        bbox = obj.find('bndbox')
        xmin = float(bbox.find('xmin').text)
        ymin = float(bbox.find('ymin').text)
        xmax = float(bbox.find('xmax').text)
        ymax = float(bbox.find('ymax').text)

        # 转换为 YOLO 格式（归一化）
        x_center = ((xmin + xmax) / 2) / img_w
        y_center = ((ymin + ymax) / 2) / img_h
        width = (xmax - xmin) / img_w
        height = (ymax - ymin) / img_h

        yolo_lines.append(f"{cls_name} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")

    return yolo_lines


def convert_dataset(src_dir, dest_img_dir, dest_label_dir, class_map,
                    src_format='yolo', is_train=True):
    """
    通用数据集转换函数

    Args:
        src_dir: 源数据目录
        dest_img_dir: 目标图片目录
        dest_label_dir: 目标标注目录
        class_map: 类别名称到ID的映射
        src_format: 源格式 ('yolo' | 'voc')
        is_train: 是否为训练集
    """
    src_dir = Path(src_dir)
    dest_img_dir = Path(dest_img_dir)
    dest_label_dir = Path(dest_label_dir)

    dest_img_dir.mkdir(parents=True, exist_ok=True)
    dest_label_dir.mkdir(parents=True, exist_ok=True)

    stats = defaultdict(int)
    converted = 0
    skipped = 0

    if src_format == 'yolo':
        # 查找图片文件和对应的txt标注文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}

        # 遍历源目录
        for img_file in sorted(src_dir.rglob('*')):
            if img_file.suffix.lower() not in image_extensions:
                continue

            # 查找对应的标注文件
            label_file = img_file.with_suffix('.txt')
            # 尝试在 labels 子目录中查找
            if not label_file.exists():
                alt_label = src_dir.parent / 'labels' / img_file.relative_to(src_dir).with_suffix('.txt')
                if alt_label.exists():
                    label_file = alt_label

            if not label_file.exists():
                skipped += 1
                continue

            # 读取标注，重新映射类别
            new_lines = []
            try:
                with open(label_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        parts = line.split()
                        if len(parts) < 5:
                            continue

                        cls_id = int(parts[0])
                        # 这里直接保留原始class_id（假设已经是数字）
                        # 如果需要按类别名映射，调整此行
                        new_lines.append(' '.join(parts))
            except Exception as e:
                skipped += 1
                continue

            # 生成唯一文件名（避免重名冲突）
            rel_path = img_file.relative_to(src_dir)
            new_name = f"{src_dir.name}_{rel_path.stem}"
            new_name = new_name.replace('/', '_').replace('\\', '_')

            # 复制图片
            new_img_path = dest_img_dir / f"{new_name}{img_file.suffix.lower()}"
            shutil.copy2(img_file, new_img_path)

            # 写入标注（保持原class_id，后续统一映射）
            new_label_path = dest_label_dir / f"{new_name}.txt"
            with open(new_label_path, 'w') as f:
                f.write('\n'.join(new_lines))

            stats[f'class_distribution'] += len(new_lines)
            converted += 1

    elif src_format == 'voc':
        # VOC 格式：图片和XML标注
        for xml_file in sorted(src_dir.rglob('*.xml')):
            tree = ET.parse(xml_file)
            root = tree.getroot()

            # 获取图片尺寸
            size = root.find('size')
            if size is not None:
                img_w = float(size.find('width').text)
                img_h = float(size.find('height').text)
            else:
                img_w = img_h = 640  # 默认值

            # 查找对应的图片
            img_filename = root.find('filename').text
            img_path = xml_file.parent / img_filename
            if not img_path.exists():
                # 尝试在 images 子目录查找
                img_path = src_dir.parent / 'images' / img_filename
            if not img_path.exists():
                skipped += 1
                continue

            # 转换标注
            new_lines = []
            for obj in root.findall('object'):
                cls_name = obj.find('name').text
                cls_id = class_map.get(cls_name, -1)

                if cls_id == -1:
                    print(f"  [WARNING] 未知类别 '{cls_name}' in {xml_file.name}, 跳过")
                    continue

                bbox = obj.find('bndbox')
                xmin = float(bbox.find('xmin').text)
                ymin = float(bbox.find('ymin').text)
                xmax = float(bbox.find('xmax').text)
                ymax = float(bbox.find('ymax').text)

                x_center = ((xmin + xmax) / 2) / img_w
                y_center = ((ymin + ymax) / 2) / img_h
                width = (xmax - xmin) / img_w
                height = (ymax - ymin) / img_h

                new_lines.append(f"{cls_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
                stats[f'class_{cls_id}'] += 1

            # 生成唯一文件名
            new_name = f"{src_dir.name}_{xml_file.stem}"

            # 复制图片
            new_img_path = dest_img_dir / f"{new_name}{img_path.suffix.lower()}"
            shutil.copy2(img_path, new_img_path)

            # 写入新标注
            new_label_path = dest_label_dir / f"{new_name}.txt"
            with open(new_label_path, 'w') as f:
                f.write('\n'.join(new_lines))

            converted += 1

    print(f"  转换完成: {converted} 张, 跳过: {skipped} 张")
    if stats:
        print(f"  各类别标注数量: {dict(stats)}")
    return converted, skipped


def check_dataset():
    """检查现有数据集的状态"""
    print("\n" + "=" * 60)
    print("数据集状态检查")
    print("=" * 60)

    for split in ['train', 'val', 'test']:
        img_dir = DATASET_DIR / 'images' / split
        label_dir = DATASET_DIR / 'labels' / split

        img_count = len(list(img_dir.glob('*'))) if img_dir.exists() else 0
        label_count = len(list(label_dir.glob('*.*'))) if label_dir.exists() else 0

        print(f"  {split}: {img_count} 张图片, {label_count} 个标注文件")

    # 统计各类别分布
    total_labels = 0
    class_counts = defaultdict(int)
    for split in ['train', 'val', 'test']:
        label_dir = DATASET_DIR / 'labels' / split
        if label_dir.exists():
            for label_file in label_dir.glob('*.txt'):
                with open(label_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            cls_id = int(line.split()[0])
                            class_counts[cls_id] += 1
                            total_labels += 1

    if total_labels > 0:
        print(f"\n  总标注数: {total_labels}")
        class_names = ['normal_swimming', 'struggling', 'drowning', 'drowning_head_down']
        for cls_id in sorted(class_counts.keys()):
            name = class_names[cls_id] if cls_id < len(class_names) else f'class_{cls_id}'
            pct = class_counts[cls_id] / total_labels * 100
            print(f"  {name} (ID:{cls_id}): {class_counts[cls_id]} ({pct:.1f}%)")

    return total_labels > 0


def main():
    parser = argparse.ArgumentParser(description='统一转换溺水检测数据集为YOLO格式')
    parser.add_argument('--source', type=str, required=True,
                        help='源数据集目录路径')
    parser.add_argument('--format', type=str, default='yolo',
                        choices=['yolo', 'voc', 'auto'],
                        help='源数据标注格式 (default: yolo)')
    parser.add_argument('--class-mapping', type=str, default='kaggle',
                        choices=['kaggle', 'roboflow', 'csdn_3523', 'csdn_8275', 'csdn_4599'],
                        help='使用的类别映射表')
    parser.add_argument('--split', type=str, default='all',
                        choices=['train', 'val', 'test', 'all'],
                        help='放入哪个数据集划分 (default: all, 自动按 7:2:1)')
    parser.add_argument('--check', action='store_true',
                        help='仅检查当前数据集状态')

    args = parser.parse_args()

    if args.check:
        has_data = check_dataset()
        if not has_data:
            print("\n[INFO] 数据集为空，请先下载数据集:")
            print("  python scripts/download_datasets.py --all")
        return

    # 选择类别映射
    class_maps = {
        'kaggle': KAGGLE_CLASS_MAP,
        'roboflow': ROBOFLOW_CLASS_MAP,
        'csdn_3523': CSDN_3523_CLASS_MAP,
        'csdn_8275': CSDN_8275_CLASS_MAP,
        'csdn_4599': CSDN_4599_CLASS_MAP,
    }
    class_map = class_maps.get(args.class_mapping, KAGGLE_CLASS_MAP)

    print("=" * 60)
    print("数据集格式转换")
    print("=" * 60)
    print(f"  源目录: {args.source}")
    print(f"  源格式: {args.format}")
    print(f"  类别映射: {args.class_mapping}")
    print(f"  目标划分: {args.split}")
    print()

    src_dir = Path(args.source)
    if not src_dir.exists():
        print(f"[ERROR] 源目录不存在: {args.source}")
        return

    if args.split == 'all':
        # 获取所有图片文件
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        all_imgs = []

        for ext in image_extensions:
            all_imgs.extend(src_dir.rglob(f'*{ext}'))
            all_imgs.extend(src_dir.rglob(f'*{ext.upper()}'))

        if not all_imgs:
            print("[ERROR] 源目录中未找到图片文件")
            return

        all_imgs = sorted(set(all_imgs))
        n = len(all_imgs)
        n_train = int(n * 0.7)
        n_val = int(n * 0.1)

        print(f"  总图片数: {n}")
        print(f"  训练集 (70%): {n_train} 张")
        print(f"  验证集 (10%): {n_val} 张")
        print(f"  测试集 (20%): {n - n_train - n_val} 张")

        # TODO: 实现自动划分的数据集转换
        print("\n[INFO] 当前版本需要手动划分数据集")
        print("       请分别使用 --split train/val/test 参数指定")

    else:
        dest_img = DATASET_DIR / 'images' / args.split
        dest_label = DATASET_DIR / 'labels' / args.split
        convert_dataset(src_dir, dest_img, dest_label, class_map, args.format)

    # 转换完成后检查状态
    print()
    check_dataset()


if __name__ == '__main__':
    main()
