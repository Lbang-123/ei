#!/usr/bin/env python3
"""
溺水检测 + 时序预警推理脚本

基于 BATNet/YOLOv5 检测 + 时序状态机告警
支持视频文件、摄像头实时流

用法:
  # 视频推理（带告警可视化）
  python scripts/detect_with_alert.py --weights runs/train/baseline_batnet/weights/best.pt --source test.mp4 --save

  # 摄像头实时监控
  python scripts/detect_with_alert.py --weights runs/train/baseline_batnet/weights/best.pt --source 0

  # 不保存视频，仅输出告警日志
  python scripts/detect_with_alert.py --weights runs/train/baseline_batnet/weights/best.pt --source test.mp4 --no-save
"""

import os
import sys
import argparse
import time
from pathlib import Path

import cv2
import torch
import numpy as np

# Fix for PyTorch 2.6+ weights_only default
import torch.serialization
_original_torch_load = torch.load
torch.load = lambda *a, **kw: _original_torch_load(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})

# 项目根目录
FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from models.common import DetectMultiBackend
from utils.augmentations import letterbox
from utils.general import (check_img_size, non_max_suppression, scale_boxes,
                           LOGGER, Profile)
from utils.torch_utils import select_device
from utils.temporal_alert import TemporalAlertSystem, AlertConfig, draw_alert_overlay


# ============================================================
# 类别名称和颜色
# ============================================================
CLASS_NAMES = {
    0: 'Active Drowning',
    1: 'Passive Drowning',
    2: 'Swimming',
}

CLASS_COLORS = {
    0: (0, 0, 255),      # 红色 - 主动溺水
    1: (0, 0, 180),      # 深红 - 被动溺水
    2: (0, 255, 0),      # 绿色 - 正常游泳
}


def load_model(weights, device, data='data/drowning.yaml', imgsz=640):
    """加载 YOLOv5 检测模型"""
    device = select_device(device)
    model = DetectMultiBackend(weights, device=device, data=data)
    stride, pt = model.stride, model.pt
    imgsz = check_img_size(imgsz, s=stride)
    model.warmup(imgsz=(1, 3, imgsz, imgsz))
    return model, device, imgsz, stride, pt


def draw_boxes(img, detections):
    """在画面上绘制检测框"""
    if detections is None or len(detections) == 0:
        return img

    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det[:6]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cls_id = int(cls_id)

        color = CLASS_COLORS.get(cls_id, (128, 128, 128))
        label = f"{CLASS_NAMES.get(cls_id, 'Unknown')} {conf:.2f}"

        # 画框
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        # 标签背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)

        # 标签文字
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)

    return img


def process_video(model, device, imgsz, stride, pt, source, output_path=None,
                  conf_thres=0.25, iou_thres=0.45, alert_config=None,
                  show_display=True, save_video=True):
    """
    处理视频流，运行检测 + 时序告警

    Args:
        model: YOLOv5 模型
        source: 视频路径或摄像头ID
        output_path: 输出视频路径（None = 不保存）
        conf_thres: 检测置信度阈值
        iou_thres: NMS IoU 阈值
        alert_config: 告警配置（None = 默认）
        show_display: 是否显示实时画面
        save_video: 是否保存输出视频
    """
    # 初始化告警系统
    alert_sys = TemporalAlertSystem(config=alert_config)

    # 打开视频源
    source = str(source)
    is_webcam = source.isdigit() or source == '0'
    cap = cv2.VideoCapture(int(source) if is_webcam else source)

    if not cap.isOpened():
        LOGGER.error(f"无法打开视频源: {source}")
        return

    # 获取视频属性
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    LOGGER.info(f"视频: {frame_w}x{frame_h}, {fps:.1f} FPS, {total_frames} 帧")
    LOGGER.info(f"告警窗口: {alert_sys.config.window_size} 帧")
    LOGGER.info(f"告警阈值: active_warn={alert_sys.config.active_warn_ratio}, "
                f"passive_warn={alert_sys.config.passive_warn_ratio}")

    # 输出视频
    out = None
    if save_video and output_path:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_w, frame_h))

    # 处理循环
    frame_idx = 0
    ptime = time.time()
    alert_log = []  # 告警日志

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        orig_frame = frame.copy()

        # ---- 检测 ----
        # 预处理
        img = letterbox(frame, new_shape=imgsz, stride=stride, auto=pt)[0]
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        img = np.ascontiguousarray(img)

        if pt:
            img = torch.from_numpy(img).to(device)
            img = img.float() / 255.0
            if len(img.shape) == 3:
                img = img.unsqueeze(0)
        else:
            img = img.astype(np.float32) / 255.0

        # 推理
        with Profile() as dt:
            pred = model(img)

        # NMS
        pred = non_max_suppression(pred, conf_thres, iou_thres,
                                   max_det=1000)

        # ---- 时序告警 ----
        detections = pred[0]  # 第一张图的检测结果
        prev_state = alert_sys.state
        state = alert_sys.update(detections, timestamp=(frame_idx - 1) / fps)

        # 状态变化时记录日志
        if state != prev_state:
            stats = alert_sys.get_stats()
            labels_cn = {'normal': '正常', 'warning': '预警', 'alert': '告警'}
            log_msg = (f"[Frame {frame_idx}] {labels_cn.get(prev_state, prev_state)} "
                       f"-> {labels_cn.get(state, state)} | "
                       f"Events: {stats['alert_events']} | "
                       f"Time: {frame_idx/fps:.1f}s")
            alert_log.append(log_msg)
            LOGGER.info(log_msg)

        # ---- 可视化 ----
        if detections is not None and len(detections):
            # 缩放回原图尺寸
            detections[:, :4] = scale_boxes(
                img.shape[2:], detections[:, :4], orig_frame.shape).round()
            frame = draw_boxes(frame, detections)

        # 绘制告警叠加层
        stats = alert_sys.get_stats()
        frame = draw_alert_overlay(frame, state, stats, alert_sys)

        # FPS 显示
        ctime = time.time()
        fps_display = 1.0 / (ctime - ptime) if (ctime - ptime) > 0 else 0
        ptime = ctime
        cv2.putText(frame, f"FPS: {fps_display:.1f}",
                    (frame_w - 120, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # ---- 输出 ----
        if show_display:
            cv2.imshow('Drowning Alert System', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):  # 按 R 重置告警
                alert_sys.reset()
                LOGGER.info("告警系统已重置")

        if out:
            out.write(frame)

        # 进度
        if total_frames > 0 and frame_idx % 100 == 0:
            LOGGER.info(f"进度: {frame_idx}/{total_frames} "
                        f"({frame_idx/total_frames*100:.1f}%)")

    # ---- 清理 ----
    cap.release()
    if out:
        out.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass  # headless mode

    # ---- 输出最终统计 ----
    stats = alert_sys.get_stats()
    LOGGER.info("=" * 60)
    LOGGER.info("时序告警统计")
    LOGGER.info("=" * 60)
    LOGGER.info(f"总帧数:        {stats['total_frames']}")
    LOGGER.info(f"预警帧数:      {stats['warning_frames']} "
                f"({stats['warning_rate']:.1%})")
    LOGGER.info(f"告警帧数:      {stats['alert_frames']} "
                f"({stats['alert_rate']:.1%})")
    LOGGER.info(f"告警事件数:    {stats['alert_events']}")
    LOGGER.info(f"Average completed alert duration: {alert_sys.get_average_alert_duration():.1f}s")
    LOGGER.info("=" * 60)

    if alert_log:
        LOGGER.info(f"\n告警状态变化日志 ({len(alert_log)} 条):")
        for log_entry in alert_log:
            LOGGER.info(f"  {log_entry}")

    return stats, alert_log


def main():
    parser = argparse.ArgumentParser(description='溺水检测 + 时序预警推理')
    parser.add_argument('--weights', type=str, required=True,
                        help='模型权重路径 (.pt)')
    parser.add_argument('--source', type=str, required=True,
                        help='视频文件路径 或 摄像头ID (0)')
    parser.add_argument('--data', type=str, default='data/drowning.yaml',
                        help='数据集配置文件')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='推理图片尺寸')
    parser.add_argument('--conf-thres', type=float, default=0.25,
                        help='置信度阈值')
    parser.add_argument('--iou-thres', type=float, default=0.45,
                        help='NMS IoU 阈值')
    parser.add_argument('--device', default='cpu',
                        help='推理设备 (cpu, 0, 1, ...)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出视频路径')
    parser.add_argument('--no-save', action='store_true',
                        help='不保存输出视频')
    parser.add_argument('--no-display', action='store_true',
                        help='不显示实时画面')

    # 告警参数
    parser.add_argument('--window-size', type=int, default=30,
                        help='滑动窗口大小（帧数）')
    parser.add_argument('--active-warn-ratio', type=float, default=0.5,
                        help='active_drowning 预警阈值')
    parser.add_argument('--passive-warn-ratio', type=float, default=0.15,
                        help='passive_drowning 预警阈值')

    args = parser.parse_args()

    # 输出路径
    output_path = args.output
    if not args.no_save and not output_path:
        source_name = Path(args.source).stem
        weights_name = Path(args.weights).stem
        output_path = str(ROOT / f'runs/detect/{weights_name}_{source_name}_alert.mp4')
        os.makedirs(str(ROOT / 'runs/detect'), exist_ok=True)

    # 加载模型
    LOGGER.info(f"加载模型: {args.weights}")
    model, device, imgsz, stride, pt = load_model(
        args.weights, args.device, args.data, args.imgsz)
    model.eval()

    # 告警配置
    alert_config = AlertConfig(
        window_size=args.window_size,
        active_warn_ratio=args.active_warn_ratio,
        passive_warn_ratio=args.passive_warn_ratio,
    )

    # 处理视频
    stats, alert_log = process_video(
        model=model,
        device=device,
        imgsz=imgsz,
        stride=stride,
        pt=pt,
        source=args.source,
        output_path=output_path,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        alert_config=alert_config,
        show_display=not args.no_display,
        save_video=not args.no_save,
    )

    if output_path and not args.no_save:
        LOGGER.info(f"\n输出视频: {output_path}")

    return stats


if __name__ == '__main__':
    main()
