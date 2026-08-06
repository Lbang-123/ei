#!/usr/bin/env python3
"""
溺水检测查看器 (OpenCV 版本)
直接在 OpenCV 窗口中显示检测效果，不依赖 tkinter

操作:
  - 鼠标点击按钮操作
  - 按 'o' 打开图片
  - 按 'v' 打开视频
  - 按 'r' 重置告警
  - 按 'q' 退出
"""

import sys
from pathlib import Path
import time

import cv2
import numpy as np
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
sys.path.insert(0, str(ROOT))

# Fix torch.load
_orig = torch.load
torch.load = lambda *a, **kw: _orig(*a, **{**kw, 'weights_only': kw.get('weights_only', False)})

from models.common import DetectMultiBackend
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.torch_utils import select_device
from utils.temporal_alert import TemporalAlertSystem, AlertConfig, draw_alert_overlay

CLASS_NAMES = {0: 'Active Drowning', 1: 'Passive Drowning', 2: 'Swimming'}
CLASS_COLORS = {0: (0, 0, 255), 1: (0, 0, 200), 2: (0, 200, 0)}


class Button:
    """OpenCV 按钮"""
    def __init__(self, x, y, w, h, text, color=(80, 80, 120)):
        self.x, self.y, self.w, self.h = x, y, w, h
        self.text = text
        self.color = color
        self.hover = False

    def draw(self, img):
        c = tuple(min(255, v + 40) for v in self.color) if self.hover else self.color
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), c, -1)
        cv2.rectangle(img, (self.x, self.y), (self.x + self.w, self.y + self.h), (200, 200, 200), 1)
        tw, th = cv2.getTextSize(self.text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
        cv2.putText(img, self.text, (self.x + (self.w - tw) // 2, self.y + (self.h + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    def contains(self, mx, my):
        return self.x <= mx <= self.x + self.w and self.y <= my <= self.y + self.h


def load_model(path):
    device = select_device('cpu')
    model = DetectMultiBackend(str(path), device=device, data=str(ROOT / 'data/drowning.yaml'))
    stride, pt = model.stride, model.pt
    imgsz = check_img_size(640, s=stride)
    model.warmup(imgsz=(1, 3, imgsz, imgsz))
    return model, device, imgsz, pt


def detect(model, device, imgsz, pt, img, conf_thres=0.2):
    h, w = img.shape[:2]
    img_r = cv2.resize(img, (imgsz, imgsz))
    t = img_r.transpose(2, 0, 1)
    t = np.ascontiguousarray(t)

    if pt:
        t = torch.from_numpy(t).to(device).float() / 255.0
        t = t.unsqueeze(0)

    with torch.no_grad():
        pred = model(t)
    pred = non_max_suppression(pred, conf_thres, 0.45, max_det=100)
    return pred[0]


def draw_detections(img, detections, imgsz):
    if detections is None or len(detections) == 0:
        return
    detections[:, :4] = scale_boxes((imgsz, imgsz), detections[:, :4], img.shape).round()
    for det in detections:
        x1, y1, x2, y2, conf, cls_id = det[:6]
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        cls_id = int(cls_id)
        color = CLASS_COLORS.get(cls_id, (128, 128, 128))
        name = CLASS_NAMES.get(cls_id, 'Unknown')
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{name} {conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)


def main():
    print("Loading model...")
    model_path = ROOT / 'runs/train/baseline_batnet_100ep/weights/best.pt'
    if not model_path.exists():
        model_path = ROOT / 'runs/train/baseline_batnet/weights/best.pt'
    print(f"  Model: {model_path}")
    model, device, imgsz, pt = load_model(model_path)
    alert_sys = TemporalAlertSystem(config=AlertConfig(window_size=30))

    # Buttons
    btn_open_img = Button(10, 10, 120, 30, "Open Image (O)", (60, 100, 60))
    btn_open_vid = Button(140, 10, 120, 30, "Open Video (V)", (100, 60, 60))
    btn_reset = Button(270, 10, 120, 30, "Reset Alert (R)", (60, 60, 100))

    cv2.namedWindow('Drowning Detection Viewer', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Drowning Detection Viewer', 1000, 650)

    # Display canvas
    canvas = np.zeros((600, 1000, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 40)
    info_text = "Click 'Open Image' or 'Open Video' to start | Press Q to quit"
    cv2.putText(canvas, info_text, (100, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (150, 150, 150), 1)
    cv2.putText(canvas, "Drowning Detection System", (250, 250),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 2)

    cap = None
    playing = False

    def on_mouse(event, x, y, flags, param):
        nonlocal canvas, cap, playing
        if event == cv2.EVENT_LBUTTONDOWN:
            if btn_open_img.contains(x, y):
                from tkinter import filedialog
                import tkinter as tk
                root = tk.Tk()
                root.withdraw()
                path = filedialog.askopenfilename(
                    title="Select image",
                    filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp")])
                root.destroy()
                if path:
                    img = cv2.imread(path)
                    if img is not None:
                        dets = detect(model, device, imgsz, pt, img, 0.15)
                        alert_sys.update(dets)
                        h, w = img.shape[:2]
                        scale = min(960 / w, 560 / h)
                        nw, nh = int(w * scale), int(h * scale)
                        img = cv2.resize(img, (nw, nh))
                        draw_detections(img, dets, imgsz)
                        stats = alert_sys.get_stats()
                        img = draw_alert_overlay(img, alert_sys.state, stats, alert_sys)
                        canvas[:] = (20, 20, 40)
                        canvas[(600 - nh) // 2:(600 - nh) // 2 + nh,
                               (1000 - nw) // 2:(1000 - nw) // 2 + nw] = img
                    cv2.imshow('Drowning Detection Viewer', canvas)
            elif btn_open_vid.contains(x, y):
                from tkinter import filedialog
                import tkinter as tk
                root = tk.Tk()
                root.withdraw()
                path = filedialog.askopenfilename(
                    title="Select video",
                    filetypes=[("Videos", "*.mp4 *.avi *.mov")],
                    initialdir=str(ROOT / 'data/video'))
                root.destroy()
                if path:
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(path)
                    playing = True
                    alert_sys.reset()
                    cv2.setMouseCallback('Drowning Detection Viewer', lambda *a: None)
            elif btn_reset.contains(x, y):
                alert_sys.reset()
                canvas[:] = (20, 20, 40)
                cv2.putText(canvas, "Alert system RESET", (350, 300),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 1)
                cv2.imshow('Drowning Detection Viewer', canvas)
        elif event == cv2.EVENT_MOUSEMOVE:
            btn_open_img.hover = btn_open_img.contains(x, y)
            btn_open_vid.hover = btn_open_vid.contains(x, y)
            btn_reset.hover = btn_reset.contains(x, y)

    cv2.setMouseCallback('Drowning Detection Viewer', on_mouse)

    print("Ready! Click buttons or press O/V/R/Q")
    print("  O = Open Image")
    print("  V = Open Video")
    print("  R = Reset Alert")
    print("  Q = Quit")

    running = True
    while running:
        # Draw buttons
        canvas[:55, :] = (30, 30, 50)
        btn_open_img.draw(canvas)
        btn_open_vid.draw(canvas)
        btn_reset.draw(canvas)

        # Status text
        state_colors = {'normal': (0, 255, 0), 'warning': (0, 255, 255), 'alert': (0, 0, 255)}
        sc = state_colors.get(alert_sys.state, (128, 128, 128))
        cv2.putText(canvas, f"Status: {alert_sys.state.upper()}", (420, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, sc, 1)

        cv2.imshow('Drowning Detection Viewer', canvas)

        # Play video frames
        if playing and cap and cap.isOpened():
            ret, frame = cap.read()
            if ret:
                dets = detect(model, device, imgsz, pt, frame, 0.15)
                alert_sys.update(dets)
                h, w = frame.shape[:2]
                scale = min(960 / w, 560 / h)
                nw, nh = int(w * scale), int(h * scale)
                frame = cv2.resize(frame, (nw, nh))
                draw_detections(frame, dets, imgsz)
                stats = alert_sys.get_stats()
                frame = draw_alert_overlay(frame, alert_sys.state, stats, alert_sys)
                canvas[55:55+nh, (1000-nw)//2:(1000-nw)//2+nw] = frame
            else:
                playing = False
                cap.release()
                cap = None
                print("Video finished")

        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            running = False
        elif key == ord('o'):
            on_mouse(cv2.EVENT_LBUTTONDOWN, btn_open_img.x + 10, btn_open_img.y + 10, 0, None)
        elif key == ord('v'):
            on_mouse(cv2.EVENT_LBUTTONDOWN, btn_open_vid.x + 10, btn_open_vid.y + 10, 0, None)
        elif key == ord('r'):
            alert_sys.reset()

    if cap:
        cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == '__main__':
    main()
