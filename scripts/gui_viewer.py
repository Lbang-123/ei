import sys, time, queue
import tkinter as tk
from tkinter import filedialog, ttk
from pathlib import Path
from threading import Thread

import cv2, numpy as np, torch
from PIL import Image, ImageTk

_orig = torch.load
torch.load = lambda *a, **kw: _orig(*a, **{**kw, "weights_only": kw.get("weights_only", False)})

FILE = Path(__file__).resolve()
ROOT = FILE.parents[1]
sys.path.insert(0, str(ROOT))

from models.common import DetectMultiBackend
from utils.general import check_img_size, non_max_suppression, scale_boxes
from utils.torch_utils import select_device
from utils.temporal_alert import TemporalAlertSystem, AlertConfig, draw_alert_overlay

CLS_NAMES  = {0: "Active Drowning", 1: "Passive Drowning", 2: "Swimming"}
CLS_COLORS = {0: (0, 0, 255), 1: (0, 140, 255), 2: (0, 200, 0)}
ST_COLOR   = {"normal": "#00e676", "warning": "#ffea00", "alert": "#ff1744"}
ST_LABEL   = {"normal": "NORMAL",  "warning": "WARNING",  "alert": "ALERT!!"}
BG, BG2, FG, FG2, ACC = "#0d1117", "#161b22", "#e6edf3", "#8b949e", "#58a6ff"


def scan_weights():
    pts = sorted(ROOT.glob("runs/**/best.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
    pts += list(ROOT.glob("weights/*.pt"))
    seen, labels, paths = set(), [], []
    for p in pts:
        s = str(p)
        if s in seen:
            continue
        seen.add(s)
        try:
            labels.append(str(p.relative_to(ROOT)))
        except ValueError:
            labels.append(s)
        paths.append(s)
    return labels, paths


class StatPanel(tk.Frame):
    def __init__(self, master, conf_var, **kw):
        super().__init__(master, bg=BG2, width=230, **kw)
        self.conf_var = conf_var
        self._build()

    def _sec(self, txt):
        tk.Label(self, text=txt, bg=BG2, fg=ACC,
                 font=("Consolas", 9, "bold")).pack(anchor="w", padx=8, pady=(10, 2))
        tk.Frame(self, bg="#30363d", height=1).pack(fill="x", padx=8)

    def _build(self):
        self._sec("ALERT STATE")
        self.st_lbl = tk.Label(self, text="NORMAL", bg=BG2,
                               fg=ST_COLOR["normal"], font=("Arial", 14, "bold"))
        self.st_lbl.pack(pady=6)

        self._sec("CURRENT FRAME")
        self.cls_vars = {}
        for cid, name in CLS_NAMES.items():
            row = tk.Frame(self, bg=BG2)
            row.pack(fill="x", padx=8, pady=2)
            rgb = CLS_COLORS[cid]
            hex_c = "#{:02x}{:02x}{:02x}".format(rgb[2], rgb[1], rgb[0])
            tk.Label(row, text=name, bg=BG2, fg=hex_c,
                     font=("Consolas", 9), width=16, anchor="w").pack(side="left")
            v = tk.StringVar(value="0")
            self.cls_vars[cid] = v
            tk.Label(row, textvariable=v, bg=BG2, fg=FG,
                     font=("Consolas", 9, "bold"), width=4).pack(side="right")

        self._sec("WINDOW RATIO")
        self.av = tk.StringVar(value="Active:  0.0%")
        self.pv = tk.StringVar(value="Passive: 0.0%")
        for v in (self.av, self.pv):
            tk.Label(self, textvariable=v, bg=BG2, fg=FG,
                     font=("Consolas", 9)).pack(anchor="w", padx=8)

        self._sec("SESSION STATS")
        self.fv = tk.StringVar(value="Frames:  0")
        self.wv = tk.StringVar(value="Warning: 0")
        self.ev = tk.StringVar(value="Alerts:  0")
        self.lv = tk.StringVar(value="Lead:    -")
        for v in (self.fv, self.wv, self.ev, self.lv):
            tk.Label(self, textvariable=v, bg=BG2, fg=FG2,
                     font=("Consolas", 9)).pack(anchor="w", padx=8)

        self._sec("CONF THRESHOLD")
        tk.Scale(self, variable=self.conf_var, from_=0.05, to=0.90,
                 resolution=0.05, orient="horizontal", bg=BG2, fg=FG,
                 troughcolor="#21262d", highlightthickness=0,
                 sliderlength=12).pack(fill="x", padx=8)
        self.clbl = tk.Label(self, text="0.30", bg=BG2, fg=FG2, font=("Consolas", 9))
        self.clbl.pack(anchor="e", padx=12)
        self.conf_var.trace_add("write",
                                lambda *_: self.clbl.config(text=f"{self.conf_var.get():.2f}"))

    def refresh(self, counts, alert_sys):
        for cid, v in self.cls_vars.items():
            v.set(str(counts.get(cid, 0)))
        if not alert_sys:
            return
        win = list(alert_sys.window)
        n = max(len(win), 1)
        ar = sum(1 for f in win if f.active_count  > 0) / n
        pr = sum(1 for f in win if f.passive_count > 0) / n
        self.av.set(f"Active:  {ar:.1%}")
        self.pv.set(f"Passive: {pr:.1%}")
        st = alert_sys.get_stats()
        self.fv.set("Frames:  " + str(st["total_frames"]))
        self.wv.set("Warning: " + str(st["warning_frames"]))
        self.ev.set("Alerts:  " + str(st["alert_events"]))
        lead = alert_sys.get_alert_lead_time()
        self.lv.set(f"Lead:    {lead:.1f}s" if lead > 0 else "Lead:    -")
        s = alert_sys.state
        self.st_lbl.config(text="● " + ST_LABEL[s], fg=ST_COLOR[s])


class App:
    def __init__(self, root):
        self.root = root
        self.root.title("BATNet Drowning Detection System")
        self.root.geometry("1300x760")
        self.root.configure(bg=BG)
        self.model = self.device = self.alert_sys = self.cap = None
        self.imgsz = 640
        self.stride = 32
        self.pt = True
        self.playing = False
        self.fq = queue.Queue(maxsize=4)
        self.frame_idx = self.total_frames = 0
        self.fps = 25
        self.conf_var = tk.DoubleVar(value=0.30)
        self._build()
        self._autoload()

    def _btn(self, parent, txt, cmd, bg="#1f6feb"):
        return tk.Button(parent, text=txt, command=cmd, bg=bg, fg="white",
                         font=("Arial", 9, "bold"), padx=10, pady=3,
                         relief="flat", cursor="hand2",
                         activebackground=bg, activeforeground="white")

    def _build(self):
        tb = tk.Frame(self.root, bg=BG2, pady=8)
        tb.pack(fill="x")
        tk.Label(tb, text="BATNet", bg=BG2, fg=ACC,
                 font=("Arial", 13, "bold")).pack(side="left", padx=12)

        labels, self._wpaths = scan_weights()
        self.wvar = tk.StringVar(value=labels[0] if labels else "")
        cb = ttk.Combobox(tb, textvariable=self.wvar, values=labels,
                          width=50, state="readonly")
        cb.pack(side="left", padx=6)
        cb.bind("<<ComboboxSelected>>", lambda _: self._load_sel())

        self._btn(tb, "Load",   self._load_sel,  "#238636").pack(side="left", padx=4)
        tk.Frame(tb, bg="#30363d", width=1).pack(side="left", fill="y", padx=6, pady=4)
        self._btn(tb, "Image",  self.open_img).pack(side="left", padx=4)
        self._btn(tb, "Video",  self.open_vid).pack(side="left", padx=4)
        self._btn(tb, "Camera", self.open_cam).pack(side="left", padx=4)
        tk.Frame(tb, bg="#30363d", width=1).pack(side="left", fill="y", padx=6, pady=4)
        self._btn(tb, "Stop",   self.stop,        "#da3633").pack(side="left", padx=4)
        self._btn(tb, "Reset",  self.reset,       "#6e40c9").pack(side="left", padx=4)
        self.sv = tk.StringVar(value="Load a model to start")
        tk.Label(tb, textvariable=self.sv, bg=BG2, fg=FG2,
                 font=("Consolas", 9)).pack(side="right", padx=12)

        main = tk.Frame(self.root, bg=BG)
        main.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(main, bg="#010409", highlightthickness=0)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.sp = StatPanel(main, self.conf_var)
        self.sp.pack(side="right", fill="y")
        self.sp.pack_propagate(False)

        bot = tk.Frame(self.root, bg=BG2, pady=3)
        bot.pack(fill="x", side="bottom")
        self.bv = tk.StringVar(value="Ready")
        tk.Label(bot, textvariable=self.bv, bg=BG2, fg=FG2,
                 font=("Consolas", 8)).pack(side="left", padx=10)

    def _autoload(self):
        _, paths = scan_weights()
        for p in paths:
            if "runs" in p:
                self._load(p)
                return
        if paths:
            self._load(paths[0])

    def _load_sel(self):
        labels, paths = scan_weights()
        try:
            self._load(paths[labels.index(self.wvar.get())])
        except (ValueError, IndexError):
            pass

    def _load(self, path):
        self.sv.set("Loading...")
        self.root.update()
        try:
            self.device = select_device("0")
            self.model  = DetectMultiBackend(
                path, device=self.device, data=str(ROOT / "data" / "drowning.yaml"))
            self.stride, self.pt = self.model.stride, self.model.pt
            self.imgsz  = check_img_size(640, s=self.stride)
            self.model.warmup(imgsz=(1, 3, self.imgsz, self.imgsz))
            self.alert_sys = TemporalAlertSystem(config=AlertConfig(window_size=30))
            name = Path(path).parent.parent.name + "/" + Path(path).name
            self.sv.set("Model: " + name)
            self.bv.set(path)
        except Exception as exc:
            self.sv.set("Error: " + str(exc)[:70])

    def open_img(self):
        if not self.model:
            self.sv.set("Load model first!")
            return
        p = filedialog.askopenfilename(
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All", "*.*")])
        if not p:
            return
        img = cv2.imread(p)
        if img is None:
            return
        counts = self._draw(img, self._infer(img))
        self.sp.refresh(counts, self.alert_sys)
        self._show(img)

    def open_vid(self):
        if not self.model:
            self.sv.set("Load model first!")
            return
        p = filedialog.askopenfilename(
            filetypes=[("Videos", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")],
            initialdir=str(ROOT / "data" / "video"))
        if p:
            self._stream(cv2.VideoCapture(p))

    def open_cam(self):
        if not self.model:
            self.sv.set("Load model first!")
            return
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.sv.set("Camera not found")
            return
        self._stream(cap)

    def stop(self):
        self.playing = False

    def reset(self):
        if self.alert_sys:
            self.alert_sys.reset()
            self.bv.set("Alert reset")

    def _stream(self, cap):
        self.stop()
        time.sleep(0.12)
        while not self.fq.empty():
            try:
                self.fq.get_nowait()
            except queue.Empty:
                break
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25
        self.total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_idx = 0
        if self.alert_sys:
            self.alert_sys.reset()
        self.playing = True
        Thread(target=self._decode, daemon=True).start()
        self._gui()

    def _decode(self):
        delay = 1.0 / max(self.fps, 20)
        while self.playing:
            ok, fr = self.cap.read()
            if not ok:
                self.playing = False
                break
            self.frame_idx += 1
            h, w = fr.shape[:2]
            if max(h, w) > 960:
                s = 960 / max(h, w)
                fr = cv2.resize(fr, (int(w * s), int(h * s)))
            dets   = self._infer(fr)
            counts = self._draw(fr, dets)
            if self.fq.full():
                try:
                    self.fq.get_nowait()
                except queue.Empty:
                    pass
            self.fq.put((fr, counts))
            time.sleep(delay)
        if self.cap:
            self.cap.release()
            self.cap = None

    def _gui(self):
        if not self.fq.empty():
            try:
                fr, counts = self.fq.get_nowait()
                self._show(fr)
                self.sp.refresh(counts, self.alert_sys)
                prog = (f"{self.frame_idx}/{self.total_frames}"
                        if self.total_frames else str(self.frame_idx))
                st = self.alert_sys.state if self.alert_sys else "-"
                self.bv.set(f"Frame {prog}  state={st}")
            except queue.Empty:
                pass
        if self.playing or not self.fq.empty():
            self.root.after(30, self._gui)

    def _infer(self, img):
        conf = self.conf_var.get()
        rs   = cv2.resize(img, (self.imgsz, self.imgsz))
        t    = torch.from_numpy(
            np.ascontiguousarray(rs.transpose(2, 0, 1))
        ).to(self.device).float() / 255.0
        with torch.no_grad():
            pred = self.model(t.unsqueeze(0))
        return non_max_suppression(pred, conf, 0.45, max_det=100)[0]

    def _draw(self, img, dets):
        counts = {0: 0, 1: 0, 2: 0}
        if dets is not None and len(dets):
            dets[:, :4] = scale_boxes(
                (self.imgsz, self.imgsz), dets[:, :4], img.shape).round()
            for *box, conf, cls in dets:
                cid = int(cls)
                counts[cid] = counts.get(cid, 0) + 1
                x1, y1, x2, y2 = map(int, box)
                col  = CLS_COLORS.get(cid, (128, 128, 128))
                name = CLS_NAMES.get(cid, "?")
                lbl  = name + " " + f"{float(conf):.2f}"
                cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), col, -1)
                cv2.putText(img, lbl, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        if self.alert_sys:
            self.alert_sys.update(dets)
            img[:] = draw_alert_overlay(img, self.alert_sys.state,
                                        self.alert_sys.get_stats(), self.alert_sys)
        return counts

    def _show(self, img):
        cw = self.canvas.winfo_width()  or 1040
        ch = self.canvas.winfo_height() or 680
        h, w = img.shape[:2]
        s  = min(cw / w, ch / h) * 0.98
        nw, nh = max(int(w * s), 1), max(int(h * s), 1)
        d  = cv2.cvtColor(cv2.resize(img, (nw, nh)), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(d))
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._photo, anchor="center")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
