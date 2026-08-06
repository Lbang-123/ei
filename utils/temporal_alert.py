"""
溺水时序预警系统 (Drowning Temporal Alert System)

基于滑动窗口状态机，将单帧检测结果转化为时序告警：
  正常 → 预警 → 告警

核心逻辑:
  - active_drowning (主动溺水/挣扎): 连续出现 N 帧 → 预警
  - passive_drowning (被动溺水/静止): 出现少量帧 → 告警（最危险）
  - 告警一旦触发，持续保持直到检测恢复正常

用法:
  from utils.temporal_alert import TemporalAlertSystem

  alert_sys = TemporalAlertSystem(window_size=30)
  for frame in video:
      detections = model(frame)  # YOLO 检测
      status = alert_sys.update(detections)
      if status == 'alert':
          trigger_alarm()
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import List, Dict, Tuple


@dataclass
class AlertConfig:
    """告警配置"""
    # 滑动窗口大小（帧数）
    window_size: int = 30

    # active_drowning: 窗口内出现超过此比例 → 预警
    active_warn_ratio: float = 0.5   # 30帧中出现15帧

    # active_drowning: 窗口内出现超过此比例 → 告警
    active_alert_ratio: float = 0.7  # 30帧中出现21帧

    # passive_drowning: 最危险，少量出现就告警
    passive_warn_ratio: float = 0.15  # 30帧中出现5帧
    passive_alert_ratio: float = 0.25  # 30帧中出现8帧

    # 告警持续时间（秒），即使检测不到也保持告警
    alert_hold_time: float = 3.0

    # 高置信度阈值
    high_conf: float = 0.5


@dataclass
class FrameDetection:
    """单帧检测结果"""
    timestamp: float
    active_count: int = 0       # active_drowning 框数
    passive_count: int = 0      # passive_drowning 框数
    swimming_count: int = 0     # swimming 框数
    active_max_conf: float = 0.0
    passive_max_conf: float = 0.0

    @property
    def has_drowning(self) -> bool:
        return self.active_count > 0 or self.passive_count > 0

    @property
    def total_people(self) -> int:
        return self.active_count + self.passive_count + self.swimming_count


class TemporalAlertSystem:
    """
    溺水时序预警系统

    状态机:
        NORMAL ──> WARNING ──> ALERT
          ^           |           |
          └───────────┴───────────┘ (恢复正常)

    Example:
        >>> alert_sys = TemporalAlertSystem(window_size=30)
        >>> for detections in video_stream:
        ...     status = alert_sys.update(detections)
        ...     print(status)  # 'normal', 'warning', or 'alert'
    """

    # YOLO 类别 ID 映射
    CLASS_ACTIVE_DROWNING = 0
    CLASS_PASSIVE_DROWNING = 1
    CLASS_SWIMMING = 2

    def __init__(self, config: AlertConfig = None):
        self.config = config or AlertConfig()
        self.window: deque = deque(maxlen=self.config.window_size)
        self.state = 'normal'
        self.state_start_time = None
        self.last_alert_signal_time = None

        # 统计
        self.total_frames = 0
        self.warning_frames = 0
        self.alert_frames = 0
        self.alert_events = []  # 记录每次告警事件 (start_time, end_time, reason)
        self.current_alert_start = None

    def reset(self):
        """重置状态"""
        self.window.clear()
        self.state = 'normal'
        self.state_start_time = None
        self.last_alert_signal_time = None
        self.total_frames = 0
        self.warning_frames = 0
        self.alert_frames = 0
        self.alert_events = []
        self.current_alert_start = None

    def update(self, detections, timestamp: float = None) -> str:
        """
        处理一帧检测结果，返回当前告警状态

        Args:
            detections: YOLOv5 检测结果 (tensor, shape [N, 6])
                        每行: [x1, y1, x2, y2, confidence, class_id]
                        or list of Detection objects from detect.py

        Returns:
            'normal' | 'warning' | 'alert'
        """
        now = time.monotonic() if timestamp is None else float(timestamp)
        if self.state_start_time is None:
            self.state_start_time = now
        self.total_frames += 1

        # 解析检测结果
        fd = self._parse_detections(detections)
        fd.timestamp = now
        self.window.append(fd)

        # 计算窗口内的溺水帧比例
        window_list = list(self.window)
        n = len(window_list)

        active_frames = sum(1 for f in window_list if f.active_count > 0)
        passive_frames = sum(1 for f in window_list if f.passive_count > 0)
        swimming_frames = sum(1 for f in window_list if f.swimming_count > 0)

        active_ratio = active_frames / n if n > 0 else 0
        passive_ratio = passive_frames / n if n > 0 else 0

        # 高置信度溺水帧比例
        active_high_conf = sum(
            1 for f in window_list
            if f.active_max_conf >= self.config.high_conf
        )
        passive_high_conf = sum(
            1 for f in window_list
            if f.passive_max_conf >= self.config.high_conf
        )

        # ---- 状态判断 ----
        # Use supplied video time when evaluating recorded footage.
        new_state = self.state

        # Alert 条件（优先级最高）
        alert_condition = (passive_ratio >= self.config.passive_alert_ratio or
                           passive_high_conf >= 3 or
                           active_ratio >= self.config.active_alert_ratio)
        if alert_condition:
            new_state = 'alert'
            self.last_alert_signal_time = now

        # Warning 条件
        elif (active_ratio >= self.config.active_warn_ratio or
              passive_ratio >= self.config.passive_warn_ratio):
            new_state = 'warning'

        # Normal（恢复）
        else:
            # 如果之前是 alert，检查是否过了 hold time
            if self.state == 'alert':
                time_since_alert = now - self.state_start_time
                if passive_ratio < self.config.passive_warn_ratio and \
                   active_ratio < self.config.active_warn_ratio:
                    new_state = 'warning'  # 先降到 warning
            elif self.state == 'warning':
                if (active_ratio < self.config.active_warn_ratio and
                        passive_ratio < self.config.passive_warn_ratio):
                    new_state = 'normal'
            else:
                new_state = 'normal'

        # 状态变化处理
        if (self.state == 'alert' and new_state != 'alert'
                and self.last_alert_signal_time is not None
                and now - self.last_alert_signal_time < self.config.alert_hold_time):
            new_state = 'alert'

        if new_state != self.state:
            # 离开 alert 时记录事件
            if self.state == 'alert' and self.current_alert_start is not None:
                self.alert_events.append((
                    self.current_alert_start,
                    now,
                    f"active={active_ratio:.1%}, passive={passive_ratio:.1%}"
                ))
                self.current_alert_start = None

            if new_state == 'alert' and self.current_alert_start is None:
                self.current_alert_start = now

            self.state = new_state
            self.state_start_time = now

        # 统计
        if self.state == 'warning':
            self.warning_frames += 1
        elif self.state == 'alert':
            self.alert_frames += 1

        return self.state

    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'total_frames': self.total_frames,
            'warning_frames': self.warning_frames,
            'alert_frames': self.alert_frames,
            'alert_events': len(self.alert_events) + int(self.current_alert_start is not None),
            'alert_events_detail': self.alert_events,
            'warning_rate': self.warning_frames / max(self.total_frames, 1),
            'alert_rate': self.alert_frames / max(self.total_frames, 1),
            'current_state': self.state,
        }

    def get_average_alert_duration(self) -> float:
        """Return the mean duration of completed alert states in seconds."""
        if not self.alert_events:
            return 0.0
        durations = []
        for start, end, _ in self.alert_events:
            durations.append(end - start)
        return sum(durations) / len(durations) if durations else 0.0

    def get_alert_lead_time(self):
        """Lead time is unknown without ground-truth event onset timestamps."""
        return float('nan')

    def _parse_detections(self, detections) -> FrameDetection:
        """解析 YOLOv5 检测结果为 FrameDetection"""
        fd = FrameDetection(timestamp=time.time())

        if detections is None or len(detections) == 0:
            return fd

        # 处理 YOLOv5 tensor 输出 [N, 6]
        if hasattr(detections, 'shape') and len(detections.shape) == 2:
            for det in detections:
                cls_id = int(det[5])
                conf = float(det[4])
                self._count_detection(fd, cls_id, conf)

        # 处理 list of Detection objects or plain lists
        elif isinstance(detections, list):
            for det in detections:
                if hasattr(det, 'cls'):
                    # YOLOv5 Detection object
                    cls_id = int(det.cls)
                    conf = float(det.conf)
                    self._count_detection(fd, cls_id, conf)
                elif isinstance(det, dict):
                    # dict format: {'class': 0, 'confidence': 0.8}
                    cls_id = int(det.get('class', -1))
                    conf = float(det.get('confidence', 0))
                    if cls_id >= 0:
                        self._count_detection(fd, cls_id, conf)
                elif isinstance(det, (list, tuple)) and len(det) >= 6:
                    # Plain list format: [x1, y1, x2, y2, conf, cls_id]
                    cls_id = int(det[5])
                    conf = float(det[4])
                    self._count_detection(fd, cls_id, conf)

        return fd

    def _count_detection(self, fd: FrameDetection, cls_id: int, conf: float):
        """统计单个检测框"""
        if cls_id == self.CLASS_ACTIVE_DROWNING:
            fd.active_count += 1
            fd.active_max_conf = max(fd.active_max_conf, conf)
        elif cls_id == self.CLASS_PASSIVE_DROWNING:
            fd.passive_count += 1
            fd.passive_max_conf = max(fd.passive_max_conf, conf)
        elif cls_id == self.CLASS_SWIMMING:
            fd.swimming_count += 1


# ============================================================
# 可视化工具
# ============================================================

def draw_alert_overlay(img, state: str, stats: Dict, alert_sys: TemporalAlertSystem = None):
    """
    在画面上绘制告警状态叠加层

    Args:
        img: numpy array (H, W, 3) BGR image
        state: 'normal' | 'warning' | 'alert'
        stats: get_stats() 返回的统计信息
        alert_sys: AlertSystem instance for lead time info
    """
    import cv2

    h, w = img.shape[:2]

    # 状态颜色
    colors = {
        'normal': (0, 255, 0),     # 绿色
        'warning': (0, 255, 255),  # 黄色
        'alert': (0, 0, 255),      # 红色
    }
    color = colors.get(state, (128, 128, 128))

    # 状态栏
    labels_cn = {'normal': '正常', 'warning': '预警!', 'alert': '告警!!'}
    label = labels_cn.get(state, state)

    # 顶部状态条
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, 60), color, -1)
    cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)

    # 状态文字
    font_scale = 1.2
    thickness = 3
    cv2.putText(img, label, (20, 45),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), thickness)

    # 统计信息
    font_scale_small = 0.5
    y_start = 80
    info_lines = [
        f"Frames: {stats['total_frames']}",
        f"Alert events: {stats['alert_events']}",
        f"Warning rate: {stats['warning_rate']:.1%}",
        f"Alert rate: {stats['alert_rate']:.1%}",
    ]
    if alert_sys:
        duration = alert_sys.get_average_alert_duration()
        if duration > 0:
            info_lines.append(f"Avg alert duration: {duration:.1f}s")

    for i, line in enumerate(info_lines):
        cv2.putText(img, line, (10, y_start + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale_small,
                    (255, 255, 255), 1, cv2.LINE_AA)

    # Alert 闪烁效果
    if state == 'alert':
        import math
        alpha = abs(math.sin(time.time() * 4)) * 0.3
        flash = img.copy()
        cv2.rectangle(flash, (0, 0), (w, h), (0, 0, 255), -1)
        cv2.addWeighted(flash, alpha, img, 1 - alpha, 0, img)

    return img
