import sys
import os
import json
import math
import time
import serial
from dataclasses import dataclass
from typing import Optional, Tuple, List

import numpy as np
from PIL import Image

from PyQt5.QtCore import Qt, QPointF, QRectF, QTimer
from PyQt5.QtGui import QPixmap, QPainterPath, QPen, QBrush, QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QAction, QToolBar, QLabel,
    QGraphicsView, QGraphicsScene, QGraphicsPixmapItem, QGraphicsPathItem,
    QGraphicsEllipseItem, QGraphicsLineItem, QDockWidget, QWidget, QFormLayout,
    QDoubleSpinBox, QPushButton, QMessageBox
)

try:
    from PyQt5.QtTextToSpeech import QTextToSpeech
except Exception:
    QTextToSpeech = None


@dataclass
class MapMeta:
    img_path: str
    resolution_m_per_px: float
    origin_xy_m: Tuple[float, float]
    origin_yaw_rad: float = 0.0

@dataclass
class Pose:
    x: float
    y: float
    yaw: float


def load_config(default_json_path: Optional[str]) -> Optional[MapMeta]:
    if not default_json_path or not os.path.exists(default_json_path):
        return None
    with open(default_json_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)

    img_name = cfg.get('map_image')
    img_path = img_name if os.path.isabs(img_name) else os.path.join(os.path.dirname(default_json_path), img_name)
    info = cfg.get('map_info', {})
    res = float(info.get('resolution_m_per_px', 0.002))

    yaml_path = cfg.get('map_yaml', None)
    origin_xy_m = (0.0, 0.0)
    origin_yaw = 0.0
    if yaml_path:
        yaml_path = os.path.join(os.path.dirname(default_json_path), yaml_path)
        if os.path.exists(yaml_path):
            import re
            with open(yaml_path, 'r', encoding='utf-8') as y:
                text = y.read()

            m = re.search(r'origin:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]', text)
            if m:
                ox, oy, ot = float(m.group(1)), float(m.group(2)), float(m.group(3))
                origin_xy_m = (ox, oy)
                origin_yaw = ot
            else:

                m2 = re.search(r'origin:\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)', text)
                if m2:
                    ox, oy = float(m2.group(1)), float(m2.group(2))
                    origin_xy_m = (ox, oy)

    return MapMeta(img_path=img_path, resolution_m_per_px=res,
                   origin_xy_m=origin_xy_m, origin_yaw_rad=origin_yaw)


def image_to_occupancy(img: Image.Image, thresh: int = 120, inflate_px: int = 1) -> np.ndarray:
    g = np.array(img.convert('L'))
    occ = (g < thresh).astype(np.uint8)
    if inflate_px > 0:
        k = np.ones((2 * inflate_px + 1, 2 * inflate_px + 1), dtype=np.uint8)
        from numpy.lib.stride_tricks import sliding_window_view
        pad = np.pad(occ, inflate_px, mode='edge')
        win = sliding_window_view(pad, k.shape)
        occ = (np.any(win & k, axis=(2, 3))).astype(np.uint8)
    return occ

def a_star(grid: np.ndarray, s: Tuple[int, int], g: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    import heapq
    H, W = grid.shape
    if not (0 <= s[0] < H and 0 <= s[1] < W and 0 <= g[0] < H and 0 <= g[1] < W):
        return None
    if grid[s] or grid[g]:
        return None
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2))]
    def h(rc): return math.hypot(rc[0] - g[0], rc[1] - g[1])
    openq = []
    heapq.heappush(openq, (h(s), 0.0, s))
    came = {s: None}; gscore = {s: 0.0}
    while openq:
        _, gc, u = heapq.heappop(openq)
        if u == g:
            path = [u]
            while came[u] is not None:
                u = came[u]; path.append(u)
            return path[::-1]
        ur, uc = u
        for dr, dc, w in nbrs:
            vr, vc = ur + dr, uc + dc
            if not (0 <= vr < H and 0 <= vc < W) or grid[vr, vc]:
                continue
            ng = gc + w
            v = (vr, vc)
            if v not in gscore or ng < gscore[v]:
                gscore[v] = ng; came[v] = u
                heapq.heappush(openq, (ng + h(v), ng, v))
    return None

class ZoomableView(QGraphicsView):
    def wheelEvent(self, e):
        factor = 1.15 if e.angleDelta().y() > 0 else 1/1.15
        self.scale(factor, factor)


class PlannerGUI(QMainWindow):
    def __init__(self, default_cfg: Optional[str] = None):
        super().__init__()
        self.setWindowTitle("ROBOT")

        self.scene = QGraphicsScene(self)
        self.view = ZoomableView(self.scene)
        self.setCentralWidget(self.view)

        self.map_meta: Optional[MapMeta] = None
        self.pixmap_item: Optional[QGraphicsPixmapItem] = None
        self.occ = None
        self.start_pose = None
        self.goal_pose = None
        self.arrow_items = []
        self.path_item = None

        try:
            self.serial = serial.Serial("COM6", 115200, timeout=0.05)
            print("[INFO] Serial connected to COM6]")
        except Exception as e:
            print("[WARN] Serial not available:", e)
            self.serial = None


        self.x_pos = 0.0
        self.y_pos = 0.0
        self.theta = 0.0
        self.wheel_base = 0.18
        self.last_time = None
        self.cmd_lin = 0.0
        self.cmd_ang = 0.0

        self._dragging_target = None
        self._drag_anchor_img = None
        self.path_world: List[Tuple[float, float]] = []
        self.path_index = 0
        self.lookahead_dist = 0.15
        self.max_v = 2.0
        self.max_w = 3.0
        self.goal_tol_xy = 0.015
        self.goal_tol_yaw = math.radians(30)


        self.robot_width_m = 0.14
        self.robot_length_m = 0.14
        self.wheel_length_m = 0.06
        self.wheel_width_m = 0.03
        self.rear_axle_offset_m = -0.040


        self.avoid_margin_x = self.robot_length_m / 2.0
        self.avoid_margin_y = self.robot_width_m / 2.0


        self.linear_scale_positive = 1.00
        self.linear_scale_negative = 1.00
        self.angular_scale_positive = 1.3
        self.angular_scale_negative = 1.3


        self.turn_min_deg = 5.0
        self.turn_bucket = 10.0
        self.turn_cooldown = 2.0
        self._last_turn_ts = 0.0
        self.curve_deg_thr = 15.0
        self.curve_deadband = 10.0
        self._last_seg_heading = None
        self._last_curve_spoken = None
        self._last_curve_ts = 0.0
        self._last_turn_key = None
        self.turn_min_rad = math.radians(self.turn_min_deg)
        self.lin_thr = 0.05
        self.ang_thr = 0.2

        self.USE_QT_TTS = False
        self._qt_tts = None
        if self.USE_QT_TTS and QTextToSpeech is not None:
            try:
                self._qt_tts = QTextToSpeech()
                for v in self._qt_tts.availableVoices():
                    name = v.name().lower()
                    locale = v.locale().name().lower()
                    if 'vi' in locale or 'viet' in name:
                        self._qt_tts.setVoice(v)
                        break
                self._qt_tts.stateChanged.connect(self._on_qt_tts_state)
            except Exception:
                self._qt_tts = None

        self._tts_busy = False
        self._tts_on_done = None
        self._last_utter_cat = None
        self._ps_proc = None
        self._tts_poll = QTimer()
        self._tts_poll.setInterval(100)
        self._tts_poll.timeout.connect(self._poll_ps_tts)

        self.robot_body_item = None
        self.robot_left_wheel_item = None
        self.robot_right_wheel_item = None
        self.robot_front_line = None

        self.auto_timer = QTimer()
        self.auto_timer.timeout.connect(self._pure_pursuit_follow)
        self.auto_active = False


        tb = QToolBar()
        self.addToolBar(tb)
        act_open = QAction("Add Map", self)
        act_open.triggered.connect(self.on_open_map)
        tb.addAction(act_open)
        act_plan = QAction("Plan", self)
        act_plan.triggered.connect(self.do_plan)
        tb.addAction(act_plan)
        act_clear = QAction("Clear", self)
        act_clear.triggered.connect(self.clear_path)
        tb.addAction(act_clear)
        tb.addSeparator()
        for label, func in [("↑", self.on_forward), ("↓", self.on_backward),
                            ("⟲", self.on_left), ("⟳", self.on_right),
                            ("⏹", self.on_stop)]:
            btn = QPushButton(label); btn.setFixedWidth(40); tb.addWidget(btn); btn.pressed.connect(func)


        dock = QDockWidget("Params")
        panel = QWidget()
        form = QFormLayout(panel)

        self.spin_inflate = QDoubleSpinBox(); self.spin_inflate.setRange(0, 50); self.spin_inflate.setValue(2)
        form.addRow("Inflate px", self.spin_inflate)

        self.spin_thresh = QDoubleSpinBox(); self.spin_thresh.setRange(1, 255); self.spin_thresh.setValue(110)
        form.addRow("Obstacle threshold", self.spin_thresh)

        self.spin_tol_xy = QDoubleSpinBox(); self.spin_tol_xy.setRange(0.01, 1.0); self.spin_tol_xy.setValue(self.goal_tol_xy)
        form.addRow("Goal tol (m)", self.spin_tol_xy)

        self.spin_tol_yaw = QDoubleSpinBox(); self.spin_tol_yaw.setRange(1, 90); self.spin_tol_yaw.setValue(math.degrees(self.goal_tol_yaw))
        form.addRow("Yaw tol (°)", self.spin_tol_yaw)

        btn_reload = QPushButton("Rebuild grid"); btn_reload.clicked.connect(self.rebuild_grid)
        form.addRow(btn_reload)

        dock.setWidget(panel)
        self.addDockWidget(Qt.RightDockWidgetArea, dock)


        self.read_timer = QTimer(); self.read_timer.timeout.connect(self._read_serial); self.read_timer.start(100)
        self.publish_timer = QTimer(); self.publish_timer.timeout.connect(self._publish_cmd); self.publish_timer.start(150)


        if default_cfg:
            meta = load_config(default_cfg)
            if meta and os.path.exists(meta.img_path):
                self.load_map(meta)

        self.view.viewport().installEventFilter(self)
        self.USE_QT_TTS = False


    def _on_qt_tts_state(self, state):
        if state == 1:
            self._tts_busy = True
        elif state == 0:
            was_busy = self._tts_busy
            self._tts_busy = False
            cb = self._tts_on_done; self._tts_on_done = None
            if was_busy and cb: cb()

    def _poll_ps_tts(self):
        if self._ps_proc and self._ps_proc.poll() is not None:
            self._ps_proc = None; self._tts_poll.stop(); self._tts_busy = False
            cb = self._tts_on_done; self._tts_on_done = None
            if cb: cb()

    def speak_type(self, text: str, category: str, on_done=None) -> bool:
        if not text or self._tts_busy: return False
        self._tts_busy = True
        def done_wrap():
            self._last_utter_cat = category; self._tts_busy = False
            if on_done: on_done()
        self._tts_on_done = done_wrap

        if self._qt_tts is not None and getattr(self, "USE_QT_TTS", False):
            try:
                self._qt_tts.say(text); print(f"[TTS Qt] {category}: {text}"); return True
            except Exception as e:
                print("[TTS Qt error]", e)

        try:
            import subprocess, base64, shutil
            ps_text = text.replace("'", "''")
            ps = ("Add-Type -AssemblyName System.Speech;"
                  "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
                  "$s.Rate=0;$s.Volume=100;"
                  f"$s.Speak('{ps_text}');")
            b64 = base64.b64encode(ps.encode("utf-16le")).decode("ascii")
            exe = "powershell.exe" if shutil.which("powershell.exe") else ("pwsh" if shutil.which("pwsh") else "powershell")
            self._ps_proc = subprocess.Popen([exe, "-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", b64],
                                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[TTS PS] {category}: {text}"); self._tts_poll.start(); return True
        except Exception as e:
            print("[TTS PS error]", e); self._tts_busy = False; self._tts_on_done = None; return False


    def closeEvent(self, e):
        return super().closeEvent(e)

    def load_map(self, meta: MapMeta):
        self.map_meta = meta
        pix = QPixmap(meta.img_path)
        if self.pixmap_item:
            self.scene.removeItem(self.pixmap_item)
        self.pixmap_item = QGraphicsPixmapItem(pix)
        self.pixmap_item.setZValue(-10)
        self.scene.addItem(self.pixmap_item)
        self.scene.setSceneRect(QRectF(pix.rect()))
        self.rebuild_grid()
        self.clear_path()


        W = pix.width();
        H = pix.height()
        res = self.map_meta.resolution_m_per_px
        yaw = getattr(self.map_meta, "origin_yaw_rad", 0.0)
        c, s = math.cos(yaw), math.sin(yaw)
        half_w_m = W * res * 0.5
        half_h_m = H * res * 0.5
        cx = self.map_meta.origin_xy_m[0] + c * half_w_m - s * half_h_m
        cy = self.map_meta.origin_xy_m[1] + s * half_w_m + c * half_h_m

        self.x_pos, self.y_pos = cx, cy

        self.theta = 0.0
        self.start_pose = Pose(self.x_pos, self.y_pos, self.theta)
        self.draw_pose_markers()

    def rebuild_grid(self):
        if not self.map_meta:
            return
        img = Image.open(self.map_meta.img_path)
        thr = int(self.spin_thresh.value())
        inflate_px = int(self.spin_inflate.value())
        occ0 = image_to_occupancy(img, thresh=thr, inflate_px=inflate_px)

        robot_w_m = self.robot_width_m
        safety_margin_m = 0.02
        px_per_m = 1.0 / self.map_meta.resolution_m_per_px
        extra = int(round(((robot_w_m / 2.0) + safety_margin_m) * px_per_m))
        occ = image_to_occupancy(img, thresh=thr, inflate_px=inflate_px + max(0, extra))
        self.occ = occ.astype(np.uint8)

        print(f"[INFO] Inflate map with robot width={robot_w_m:.2f}m, margin={safety_margin_m:.2f}m → extra={extra}px")


    def eventFilter(self, obj, ev):
        if obj is self.view.viewport():
            if ev.type() == ev.MouseButtonPress and ev.button() == Qt.RightButton:
                pos = self.view.mapToScene(ev.pos())
                gx, gy = self.scene_to_world(pos)
                self.goal_pose = Pose(gx, gy, 0.0)
                self._dragging_target = 'goal'
                self._drag_anchor_img = np.array([pos.x(), pos.y()])
                self.draw_pose_markers()
                return True
            elif ev.type() == ev.MouseMove and self._dragging_target == 'goal':
                pos = self.view.mapToScene(ev.pos())
                v = np.array([pos.x(), pos.y()]) - self._drag_anchor_img
                if np.linalg.norm(v) > 1e-6:
                    yaw = math.atan2(v[1], v[0])
                    self.goal_pose.yaw = yaw
                    self.draw_pose_markers()
                return True
            elif ev.type() == ev.MouseButtonRelease:
                self._dragging_target = None
                self._drag_anchor_img = None
                return True
        return super().eventFilter(obj, ev)

    def draw_pose_markers(self):
        for it in self.arrow_items:
            self.scene.removeItem(it)
        self.arrow_items.clear()

        def draw(pose, color):
            if not pose or not self.map_meta:
                return
            x_px, y_px = self.world_to_scene(pose.x, pose.y)
            dot = QGraphicsEllipseItem(x_px - 4, y_px - 4, 8, 8)
            dot.setBrush(QBrush(color)); dot.setPen(QPen(color))
            self.scene.addItem(dot); self.arrow_items.append(dot)

            L = 25
            x2 = x_px + L * math.cos(pose.yaw)
            y2 = y_px - L * math.sin(pose.yaw)
            line = QGraphicsLineItem(x_px, y_px, x2, y2)
            line.setPen(QPen(color, 2))
            self.scene.addItem(line); self.arrow_items.append(line)

        draw(self.start_pose, QColor(0, 140, 255))
        draw(self.goal_pose, QColor(255, 80, 0))
        self.draw_robot_pose()

    def draw_robot_pose(self):
        if not self.map_meta or not self.pixmap_item:
            return
        x_px, y_px = self.world_to_scene(self.x_pos, self.y_pos)
        for attr in ("robot_body_item", "robot_left_wheel_item", "robot_right_wheel_item", "robot_front_line"):
            it = getattr(self, attr, None)
            if it:
                try: self.scene.removeItem(it)
                except Exception: pass
                setattr(self, attr, None)

        res = self.map_meta.resolution_m_per_px
        if res == 0: return

        half_w_px = (self.robot_width_m * 0.5) / res
        half_l_px = (self.robot_length_m * 0.5) / res
        wheel_L_px = self.wheel_length_m / res
        wheel_W_px = self.wheel_width_m / res
        axle_offset_px = self.rear_axle_offset_m / res

        from PyQt5.QtGui import QPolygonF, QTransform
        body_pts = [
            QPointF(half_l_px, -half_w_px),
            QPointF(half_l_px,  half_w_px),
            QPointF(-half_l_px, half_w_px),
            QPointF(-half_l_px,-half_w_px),
        ]
        body_poly = QPolygonF(body_pts)
        self.robot_body_item = self.scene.addPolygon(body_poly,
                                                     QPen(QColor(60, 120, 60), 1.5),
                                                     QBrush(QColor(120, 230, 140, 140)))
        self.robot_body_item.setPos(x_px, y_px)
        self.robot_body_item.setRotation(-math.degrees(self.theta))

        def make_wheel_poly(axle_x_px, lateral_y_px):
            hl = wheel_L_px / 2.0; hw = wheel_W_px / 2.0
            pts = [
                QPointF(axle_x_px + hl, lateral_y_px + hw),
                QPointF(axle_x_px + hl, lateral_y_px - hw),
                QPointF(axle_x_px - hl, lateral_y_px - hw),
                QPointF(axle_x_px - hl, lateral_y_px + hw),
            ]
            return QPolygonF(pts)

        lateral_offset_px = half_w_px + (wheel_W_px / 2.0) - 1.0
        left_wheel_poly = make_wheel_poly(axle_offset_px,  lateral_offset_px)
        right_wheel_poly= make_wheel_poly(axle_offset_px, -lateral_offset_px)

        self.robot_left_wheel_item  = self.scene.addPolygon(left_wheel_poly,
                                                            QPen(QColor(40, 40, 40), 1.0),
                                                            QBrush(QColor(80, 80, 80)))
        self.robot_right_wheel_item = self.scene.addPolygon(right_wheel_poly,
                                                            QPen(QColor(40, 40, 40), 1.0),
                                                            QBrush(QColor(80, 80, 80)))
        for item in (self.robot_left_wheel_item, self.robot_right_wheel_item):
            item.setPos(x_px, y_px)
            item.setRotation(-math.degrees(self.theta))

        L_px = max(6.0, half_l_px * 0.7)
        x2 = x_px + L_px * math.cos(self.theta)
        y2 = y_px - L_px * math.sin(self.theta)
        self.robot_front_line = QGraphicsLineItem(x_px, y_px, x2, y2)
        self.robot_front_line.setPen(QPen(QColor(220, 40, 40), 2))
        self.scene.addItem(self.robot_front_line)


    def clear_path(self):
        if self.path_item:
            self.scene.removeItem(self.path_item)
            self.path_item = None

    def do_plan(self):
        if self.occ is None:
            self.speak_type("Chưa có bản đồ. Vui lòng tải bản đồ trước khi lập kế hoạch.", "warn")
            print("[WARN] Map not loaded."); return
        if not (self.start_pose and self.goal_pose):
            self.speak_type("Chưa chọn điểm bắt đầu hoặc điểm đích.", "warn")
            print("[WARN] Start or goal pose missing."); return

        s = self.world_to_grid(self.start_pose.x, self.start_pose.y)
        g = self.world_to_grid(self.goal_pose.x, self.goal_pose.y)
        print(f"[INFO] Planning path from {s} → {g} ...")
        path = a_star(self.occ, s, g)
        if not path:
            self.speak_type("Không tìm thấy đường đi đến mục tiêu.", "warn")
            print("[WARN] Path planning failed."); return

        self.clear_path()
        qpath = QPainterPath()
        pts = [self.grid_to_scene(r, c) for r, c in path]
        qpath.moveTo(*pts[0]); [qpath.lineTo(x, y) for x, y in pts[1:]]
        self.path_item = QGraphicsPathItem(qpath); self.path_item.setPen(QPen(QColor(0, 180, 0), 2))
        self.scene.addItem(self.path_item)
        self.path_world = [self.scene_to_world(QPointF(x, y)) for x, y in pts]

        self.path_with_yaw = []
        for i in range(len(self.path_world) - 1):
            x1, y1 = self.path_world[i]; x2, y2 = self.path_world[i + 1]
            self.path_with_yaw.append((x1, y1, math.atan2(y2 - y1, x2 - x1)))
        gx, gy = self.path_world[-1]; self.path_with_yaw.append((gx, gy, self.goal_pose.yaw))

        if hasattr(self, "spin_tol_xy") and hasattr(self, "spin_tol_yaw"):
            self.goal_tol_xy = self.spin_tol_xy.value()
            self.goal_tol_yaw = math.radians(self.spin_tol_yaw.value())

        def _after_start():
            self.auto_active = True; self.auto_timer.start(100)
            print(f"[INFO] Path ready, Pure Pursuit started (tol={self.goal_tol_xy:.2f} m, "
                  f"{math.degrees(self.goal_tol_yaw):.1f}°)")
        self._last_utter_cat = None
        started = self.speak_type("Bắt đầu hành trình", "start", on_done=_after_start)
        if not started: _after_start()

    def _publish_cmd(self):
        if not self.serial: return
        try:
            self.serial.write(f"v {self.cmd_lin:.3f} {self.cmd_ang:.3f}\n".encode())
        except: pass

    def _read_serial(self):
        if not self.serial: return
        try:
            while self.serial.in_waiting:
                line = self.serial.readline().decode(errors="ignore").strip()
                if not line: continue
                if line.startswith("s "):
                    parts = line.split()
                    if len(parts) >= 3:
                        try: lf = float(parts[1]); rf = float(parts[2])
                        except ValueError:
                            print(f"[WARN] Invalid number format in: {line}"); continue
                    else:
                        print(f"[WARN] Incomplete speed line: {line}"); continue

                    now = time.time()
                    if self.last_time is None:
                        self.last_time = now; continue

                    dt = now - self.last_time; self.last_time = now
                    if dt <= 0: continue

                    v = (lf + rf) / 2.0
                    omega = (rf - lf) / self.wheel_base
                    v *= self.linear_scale_positive if v >= 0 else self.linear_scale_negative
                    omega *= self.angular_scale_positive if omega >= 0 else self.angular_scale_negative

                    self.x_pos += v * dt * math.cos(self.theta)
                    self.y_pos += v * dt * math.sin(self.theta)
                    self.theta += omega * dt
                    self.draw_robot_pose()
        except Exception as e:
            print("Serial read error:", e)


    def on_forward(self): self.cmd_lin, self.cmd_ang = 0.4, 0
    def on_backward(self): self.cmd_lin, self.cmd_ang = -0.4, 0
    def on_left(self): self.cmd_lin, self.cmd_ang = 0, 4.0
    def on_right(self): self.cmd_lin, self.cmd_ang = 0, -4.0
    def on_stop(self): self.cmd_lin, self.cmd_ang = 0, 0


    def scene_to_world(self, p: QPointF) -> Tuple[float, float]:

        res = self.map_meta.resolution_m_per_px
        h = self.pixmap_item.pixmap().height()

        lx = p.x() * res
        ly = (h - p.y()) * res

        c = math.cos(self.map_meta.origin_yaw_rad)
        s = math.sin(self.map_meta.origin_yaw_rad)
        wx = self.map_meta.origin_xy_m[0] + c * lx - s * ly
        wy = self.map_meta.origin_xy_m[1] + s * lx + c * ly
        return (wx, wy)

    def world_to_scene(self, x: float, y: float) -> Tuple[float, float]:

        res = self.map_meta.resolution_m_per_px
        h = self.pixmap_item.pixmap().height()
        dx = x - self.map_meta.origin_xy_m[0]
        dy = y - self.map_meta.origin_xy_m[1]
        c = math.cos(self.map_meta.origin_yaw_rad)
        s = math.sin(self.map_meta.origin_yaw_rad)

        lx = c * dx + s * dy
        ly = -s * dx + c * dy
        u = lx / res
        v = h - (ly / res)
        return (u, v)

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        x_px, y_px = self.world_to_scene(x, y)
        return int(round(y_px)), int(round(x_px))

    def grid_to_scene(self, r: int, c: int) -> Tuple[float, float]:
        return float(c), float(r)


    def on_open_map(self):
        json_path, _ = QFileDialog.getOpenFileName(self, "Open map config JSON", os.getcwd(), "JSON (*.json)")
        if not json_path: return
        meta = load_config(json_path)
        if not meta:
            QMessageBox.warning(self, "Invalid config", "Bad JSON"); return
        self.load_map(meta)


    def _pure_pursuit_follow(self):
        # guards
        if not hasattr(self, "_pp_tick"): self._pp_tick = 0
        if not hasattr(self, "turn_min_deg"): self.turn_min_deg = 5.0
        if not hasattr(self, "turn_min_rad"): self.turn_min_rad = math.radians(self.turn_min_deg)
        if not hasattr(self, "lin_thr"): self.lin_thr = 0.05
        if not hasattr(self, "ang_thr"): self.ang_thr = 0.2
        if not hasattr(self, "_aligning"): self._aligning = False
        if not hasattr(self, "curve_deg_thr"): self.curve_deg_thr = 25.0
        if not hasattr(self, "curve_deadband"): self.curve_deadband = 5.0
        if not hasattr(self, "_last_seg_heading"): self._last_seg_heading = None

        self._pp_tick += 1
        if self._pp_tick % 10 == 0:
            print(f"[PP] tick={self._pp_tick} auto_active={self.auto_active} path_len={len(self.path_world)}")
        if not self.auto_active or len(self.path_world) < 2:
            return


        lookahead = self.lookahead_dist
        dists = [math.hypot(px - self.x_pos, py - self.y_pos) for px, py in self.path_world]
        closest_idx = int(np.argmin(dists))
        target_idx = None
        for i in range(closest_idx, len(self.path_world)):
            dx = self.path_world[i][0] - self.x_pos
            dy = self.path_world[i][1] - self.y_pos
            if math.hypot(dx, dy) > lookahead:
                target_idx = i; break
        if target_idx is None:
            target_idx = len(self.path_world) - 1

        tx, ty = self.path_world[target_idx]
        dx = tx - self.x_pos; dy = ty - self.y_pos
        angle_to_target = math.atan2(dy, dx)
        yaw_err = (angle_to_target - self.theta + math.pi) % (2 * math.pi) - math.pi
        dist = math.hypot(dx, dy)

        goal_dx = self.goal_pose.x - self.x_pos
        goal_dy = self.goal_pose.y - self.y_pos
        goal_dist = math.hypot(goal_dx, goal_dy)
        goal_yaw_err = (self.goal_pose.yaw - self.theta + math.pi) % (2 * math.pi) - math.pi

        if not self._aligning:
            if goal_dist < self.goal_tol_xy:
                print("[INFO] Position reached ✅ Starting orientation alignment...")
                self._aligning = True; self.cmd_lin = 0.0; self.cmd_ang = 0.0
                if not self._tts_busy and self._last_utter_cat != 'align':
                    self.speak_type("Chỉnh hướng.", "align")
                self._fixed_x = self.x_pos; self._fixed_y = self.y_pos
                self._last_utter_cat = 'align'; return

            j0 = max(0, target_idx - 2); j1 = min(len(self.path_world) - 1, target_idx + 2)
            hx0, hy0 = self.path_world[j0]; hx1, hy1 = self.path_world[j1]
            seg_heading = math.atan2(hy1 - hy0, hx1 - hx0)

            def wrap(a): return (a + math.pi) % (2 * math.pi) - math.pi
            turn_spoken_now = False
            if self._last_seg_heading is not None and not self._tts_busy:
                dhead = wrap(seg_heading - self._last_seg_heading)
                ddeg = abs(math.degrees(dhead))
                if ddeg >= (self.curve_deg_thr + self.curve_deadband):
                    cat = 'turn_left' if dhead > 0 else 'turn_right'
                    if self._last_utter_cat != cat:
                        self.speak_type("Rẽ trái" if cat == 'turn_left' else "Rẽ phải", cat)
                        turn_spoken_now = True
            self._last_seg_heading = seg_heading

            yaw_err_deg_abs = abs(math.degrees(yaw_err))
            if yaw_err_deg_abs > 90:
                self.cmd_lin = 0.0
                self.cmd_ang = max(-self.max_w, min(self.max_w, 5.0 * yaw_err))
                ctrl_now = 'turn_left' if yaw_err > 0 else 'turn_right'
                print(f"[TURN-IN-PLACE] | yaw_err={yaw_err_deg_abs:.1f}°")
            elif yaw_err_deg_abs > 20:
                self.cmd_lin = 0.0
                self.cmd_ang = max(-self.max_w, min(self.max_w, 4.0 * yaw_err))
                ctrl_now = 'turn_left' if yaw_err > 0 else 'turn_right'
            else:
                k = 8.0
                v = min(self.max_v, 0.25 + 0.5 * dist)
                w = k * yaw_err
                self.cmd_lin = v
                self.cmd_ang = max(-self.max_w, min(self.max_w, w))
                ctrl_now = 'forward' if v >= self.lin_thr else None

            if (not turn_spoken_now) and ctrl_now and not self._tts_busy and ctrl_now != self._last_utter_cat:
                if ctrl_now == 'forward': self.speak_type("Tiến tới", 'forward')
                elif ctrl_now == 'turn_left': self.speak_type("Rẽ trái", 'turn_left')
                elif ctrl_now == 'turn_right': self.speak_type("Rẽ phải", 'turn_right')
            return

        # Align orientation
        yaw_deg = math.degrees(goal_yaw_err)
        self.x_pos = self._fixed_x; self.y_pos = self._fixed_y
        if abs(goal_yaw_err) < math.radians(3):
            print("[INFO] Goal reached ✅ (position & orientation)")
            if not self._tts_busy and self._last_utter_cat != 'done':
                self.speak_type("Đã đến nơi.", "done")
            self.cmd_lin = 0.0; self.cmd_ang = 0.0; self.auto_active = False; self._aligning = False
            self.start_pose = Pose(self.x_pos, self.y_pos, self.theta)
            self.draw_pose_markers(); return

        w_gain = 5.0
        self.cmd_lin = 0.0
        self.cmd_ang = max(-self.max_w, min(self.max_w, w_gain * goal_yaw_err))
        if goal_yaw_err > 0:
            print(f"[INFO] Rotating left ↺ ({abs(yaw_deg):.1f}° left to go)")
        else:
            print(f"[INFO] Rotating right ↻ ({abs(yaw_deg):.1f}° right to go)")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = PlannerGUI()
    gui.resize(1100, 800)
    gui.show()
    sys.exit(app.exec_())
