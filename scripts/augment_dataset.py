#!/usr/bin/env python3
"""
数据集增强脚本 — 将溺水检测数据集从 1309 扩充到 ~4000 张

增强策略（针对水域场景）:
  - 水平翻转 (50% 概率)
  - 亮度/对比度调整 (模拟不同光照)
  - 高斯模糊 (模拟水下模糊)
  - 旋转 ±15° (轻微视角变化)
  - HSV 色彩抖动 (模拟不同水质)
  - 随机裁剪 + 缩放

用法:
  python scripts/augment_dataset.py --factor 3   # 3倍扩充: 1309 -> 3927
  python scripts/augment_dataset.py --factor 2   # 2倍扩充: 1309 -> 2618
"""

import os
import sys
import random
import argparse
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent.parent
DATASET = ROOT / 'datasets' / 'drowning'


def read_yolo_labels(label_path, img_w, img_h):
    """读取 YOLO 格式标注，返回 [(cls_id, x_center, y_center, w, h), ...] (像素坐标)"""
    labels = []
    if not label_path.exists():
        return labels
    with open(label_path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 5:
                cls_id = int(parts[0])
                xc, yc, w, h = map(float, parts[1:5])
                # 转为像素坐标
                labels.append((cls_id, xc * img_w, yc * img_h, w * img_w, h * img_h))
    return labels


def labels_to_yolo(labels, img_w, img_h):
    """将像素坐标标注转回 YOLO 归一化格式"""
    lines = []
    for cls_id, xc, yc, w, h in labels:
        xc_n = max(0, min(1, xc / img_w))
        yc_n = max(0, min(1, yc / img_h))
        w_n = max(0, min(1, w / img_w))
        h_n = max(0, min(1, h / img_h))
        if w_n > 0.005 and h_n > 0.005:  # 过滤太小的框
            lines.append(f"{cls_id} {xc_n:.6f} {yc_n:.6f} {w_n:.6f} {h_n:.6f}")
    return lines


def clamp_bbox(xc, yc, w, h, img_w, img_h):
    """确保 bbox 在图像范围内"""
    x1 = max(0, xc - w/2)
    y1 = max(0, yc - h/2)
    x2 = min(img_w, xc + w/2)
    y2 = min(img_h, yc + h/2)
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1


def augment_image(img, labels, aug_type):
    """对图片和标注进行增强"""
    h, w = img.shape[:2]
    new_labels = []

    if aug_type == 'flip':  # 水平翻转
        img = cv2.flip(img, 1)
        for cls_id, xc, yc, bw, bh in labels:
            new_labels.append((cls_id, w - xc, yc, bw, bh))

    elif aug_type == 'brightness':  # 亮度调整
        factor = random.uniform(0.5, 1.5)
        img = np.clip(img * factor, 0, 255).astype(np.uint8)
        new_labels = labels[:]

    elif aug_type == 'blur':  # 高斯模糊
        ksize = random.choice([3, 5, 7])
        img = cv2.GaussianBlur(img, (ksize, ksize), 0)
        new_labels = labels[:]

    elif aug_type == 'rotate':  # 旋转 ±15°
        angle = random.uniform(-15, 15)
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        img = cv2.warpAffine(img, matrix, (w, h), borderMode=cv2.BORDER_REFLECT)

        # 转换标注坐标
        for cls_id, xc, yc, bw, bh in labels:
            # 旋转四个角点
            corners = np.array([
                [xc - bw/2, yc - bh/2],
                [xc + bw/2, yc - bh/2],
                [xc - bw/2, yc + bh/2],
                [xc + bw/2, yc + bh/2],
            ])
            ones = np.ones((4, 1))
            corners_h = np.hstack([corners, ones])
            rotated = matrix.dot(corners_h.T).T

            min_x, min_y = rotated.min(axis=0)
            max_x, max_y = rotated.max(axis=0)
            new_xc = (min_x + max_x) / 2
            new_yc = (min_y + max_y) / 2
            new_w = max_x - min_x
            new_h = max_y - min_y

            result = clamp_bbox(new_xc, new_yc, new_w, new_h, w, h)
            if result:
                new_labels.append((cls_id,) + result)

    elif aug_type == 'hsv':  # HSV 色彩抖动
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 0] = np.clip(hsv[:, :, 0] + random.uniform(-10, 10), 0, 179)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.7, 1.3), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.7, 1.3), 0, 255)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        new_labels = labels[:]

    elif aug_type == 'noise':  # 椒盐噪声
        noise = np.random.randint(0, 256, img.shape, dtype=np.uint8)
        mask = np.random.random(img.shape[:2]) < 0.02
        img[mask] = noise[mask]
        new_labels = labels[:]

    elif aug_type == 'combo':  # 组合增强
        # 随机选2-3种增强组合
        augs = random.sample(['brightness', 'hsv', 'blur', 'noise'], random.randint(2, 3))
        for a in augs:
            img, new_labels = augment_image(img, new_labels or labels, a)

    return img, new_labels


def augment_split(split_name, factor=3):
    """对一个数据划分进行增强"""
    img_dir = DATASET / 'images' / split_name
    label_dir = DATASET / 'labels' / split_name

    imgs = sorted(img_dir.glob('*'))
    print(f'\n{split_name}: {len(imgs)} original images')

    aug_types = ['flip', 'brightness', 'blur', 'rotate', 'hsv', 'noise', 'combo']
    total_added = 0

    for img_path in imgs:
        # 读取图片
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        # 读取标注
        label_path = label_dir / f"{img_path.stem}.txt"
        labels = read_yolo_labels(label_path, w, h)
        if not labels:
            continue

        # 对每张原图生成 factor-1 个增强版本
        for aug_idx in range(factor - 1):
            aug_type = random.choice(aug_types)
            try:
                aug_img, aug_labels = augment_image(img, labels, aug_type)
            except Exception:
                continue

            if not aug_labels:
                continue

            # 保存增强图片
            aug_name = f"{img_path.stem}_aug{aug_type}_{aug_idx}"
            aug_img_path = img_dir / f"{aug_name}.jpg"
            cv2.imwrite(str(aug_img_path), aug_img)

            # 保存增强标注
            aug_label_path = label_dir / f"{aug_name}.txt"
            yolo_lines = labels_to_yolo(aug_labels, w, h)
            with open(aug_label_path, 'w') as f:
                f.write('\n'.join(yolo_lines))

            total_added += 1

    new_count = len(list(img_dir.glob('*')))
    print(f'  -> {new_count} images ({total_added} added)')


def main():
    parser = argparse.ArgumentParser(description='数据集增强')
    parser.add_argument('--factor', type=int, default=3,
                        help='扩充倍数 (default: 3, 1309 -> ~3900)')
    args = parser.parse_args()

    print(f'数据增强: {args.factor}x 扩充')
    print(f'目标: ~{1309 * args.factor} 张图片')

    # 只增强训练集
    augment_split('train', factor=args.factor)

    # 统计
    print('\n=== 增强后数据集 ===')
    for split in ['train', 'val', 'test']:
        imgs = list((DATASET / 'images' / split).glob('*'))
        labels = list((DATASET / 'labels' / split).glob('*.txt'))
        print(f'{split}: {len(imgs)} images, {len(labels)} labels')


if __name__ == '__main__':
    main()
