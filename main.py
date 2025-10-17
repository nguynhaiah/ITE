import sys
import os
import json
import math
import time
from datetime import datetime
import serial
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QVBoxLayout, QLabel, QHBoxLayout, QSlider,
    QDialog, QDialogButtonBox
)
from PyQt5.QtCore import QTimer, Qt
from PyQt5.QtGui import QPixmap, QPainter, QColor, QPen, QBrush


class TeleopROSLike(QWidget):
    def __init__(self, port="COM6", baud=115200, repeat_hz=10):
        super().__init__()
        self.setWindowTitle("Mapping")


        try:
            self.serial = serial.Serial(port, baud, timeout=0.1)
        except Exception as e:
            print("Serial open error:", e)
            self.serial = None


        self.wheel_base = 0.2
        self.axle_to_center_x = 0.04
        self.axle_to_center_y = 0.0
        self.center_to_sensor_x = 0.045
        self.center_to_sensor_y = 0.0

        self.theta = 0.0
        self.x_pos = -self.axle_to_center_x * math.cos(self.theta) + self.axle_to_center_y * math.sin(self.theta)
        self.y_pos = -self.axle_to_center_x * math.sin(self.theta) - self.axle_to_center_y * math.cos(self.theta)
        self.last_time = None
        self.apply_offsets_for_map = True


        self.body_L = 0.115
        self.body_W = 0.140
        self.wheel_L = 0.060
        self.wheel_W = 0.020


        self.linear_scale_positive = 1.00
        self.linear_scale_negative = 1.00
        self.angular_scale_positive = 1.15
        self.angular_scale_negative = 1.20
        self._load_offsets()


        self.base_speed = 0.5
        self.base_turn = 1.0
        self.cmd_x = 0
        self.cmd_th = 0


        self.map_size = 500
        self.map_scale = self.map_size / 2.0
        self.background_pixmap = QPixmap(self.map_size, self.map_size)
        self.obstacles = []


        self.map_origin_set = False
        self.map_origin_pose = (0.0, 0.0, 0.0)


        self._load_map_config_if_any()


        self.layout = QVBoxLayout()
        self.status_label = QLabel(self._vels())
        self.odom_label = QLabel("Axle(?, ?, ?) / Center(0,0)")
        self.offset_label = QLabel(self._offset_text())
        self.map_origin_label = QLabel(self._map_origin_text())

        for w in [self.status_label, self.odom_label, self.offset_label, self.map_origin_label]:
            self.layout.addWidget(w)

        self.map_label = QLabel()
        self.preview_label = QLabel()
        self.preview_size = 150
        self.preview_pixmap = QPixmap(self.preview_size, self.preview_size)

        map_hbox = QHBoxLayout()
        map_hbox.addWidget(self.map_label)
        map_hbox.addWidget(self.preview_label)
        self.layout.addLayout(map_hbox)

        if not self.map_origin_set:
            self._capture_map_origin(initial=True)

        self._render_background()
        self._update_map()
        self._draw_robot()


        self._add_control_buttons()
        self._add_sliders()

        self.repeat_hz = repeat_hz
        self.publish_timer = QTimer(); self.publish_timer.timeout.connect(self._publish_cmd)
        self.publish_timer.start(int(1000.0 / self.repeat_hz))
        self.read_timer = QTimer(); self.read_timer.timeout.connect(self._read_serial)
        self.read_timer.start(100)

        self.setLayout(self.layout)

    def _add_control_buttons(self):
        grid = QHBoxLayout()
        col_move = QVBoxLayout()
        btn_forward = QPushButton("↑ Tiến")
        btn_backward = QPushButton("↓ Lùi")
        col_move.addWidget(btn_forward)
        col_move.addWidget(btn_backward)
        col_turn = QVBoxLayout()
        btn_left = QPushButton("⟲ Trái")
        btn_right = QPushButton("⟳ Phải")
        col_turn.addWidget(btn_left)
        col_turn.addWidget(btn_right)
        grid.addLayout(col_move)
        grid.addLayout(col_turn)
        self.layout.addLayout(grid)

        btn_stop = QPushButton("Dừng")
        btn_clear = QPushButton("Clear map")
        btn_scan = QPushButton("Scan Map")
        btn_set_origin = QPushButton("Set Pose Origin")
        btn_save_map = QPushButton("Save Map + Config")
        self.layout.addWidget(btn_stop)
        self.layout.addWidget(btn_clear)
        self.layout.addWidget(btn_scan)
        self.layout.addWidget(btn_set_origin)
        self.layout.addWidget(btn_save_map)

        btn_forward.pressed.connect(lambda: self._set_cmd(1, 0))
        btn_forward.released.connect(self._clear_cmd)
        btn_backward.pressed.connect(lambda: self._set_cmd(-1, 0))
        btn_backward.released.connect(self._clear_cmd)
        btn_left.pressed.connect(lambda: self._set_cmd(0, 1))
        btn_left.released.connect(self._clear_cmd)
        btn_right.pressed.connect(lambda: self._set_cmd(0, -1))
        btn_right.released.connect(self._clear_cmd)

        btn_stop.clicked.connect(self._emergency_stop)
        btn_clear.clicked.connect(self._clear_map)
        btn_scan.clicked.connect(self._scan_map_request)
        btn_set_origin.clicked.connect(lambda: self._capture_map_origin(initial=False))
        btn_save_map.clicked.connect(self._save_map_and_config)

    def _add_sliders(self):
        self.slider_lin = self._add_slider("Base linear (speed)", 0.0, 2.0, self.base_speed, 100)
        self.slider_ang = self._add_slider("Base angular (turn)", 0.0, 4.0, self.base_turn, 100)

    def _render_background(self):

        if self.background_pixmap.size().width() != self.map_size or self.background_pixmap.size().height() != self.map_size:
            self.background_pixmap = QPixmap(self.map_size, self.map_size)

        p = QPainter(self.background_pixmap)
        p.setRenderHint(QPainter.Antialiasing)

        if getattr(self, "use_loaded_map", False) and getattr(self, "loaded_map_pixmap", None) is not None:
            # vẽ loaded image, scale nếu cần
            img = self.loaded_map_pixmap
            if img.width() != self.map_size or img.height() != self.map_size:
                img = img.scaled(self.map_size, self.map_size, Qt.KeepAspectRatioByExpanding)
            p.drawPixmap(0, 0, img)
        else:

            p.fillRect(0, 0, self.map_size, self.map_size, QColor("white"))

        def mapframe_to_px(x_map, y_map):
            px = int(self.map_size / 2 + x_map * self.map_scale)
            py = int(self.map_size / 2 - y_map * self.map_scale)
            return px, py


        p.setPen(QPen(QColor(200, 200, 200), 2))
        x0, y0 = mapframe_to_px(-0.5, -0.5)
        x1, y1 = mapframe_to_px(0.5, 0.5)
        p.drawRect(min(x0, x1), min(y1, y0), abs(x1 - x0), abs(y1 - y0))


        p.setPen(QPen(QColor(150, 150, 150), 3))
        xa, ya = mapframe_to_px(-0.5, 0.0)
        xb, yb = mapframe_to_px(0.5, 0.0)
        p.drawLine(xa, ya, xb, yb)
        xc, yc = mapframe_to_px(0.0, -0.5)
        xd, yd = mapframe_to_px(0.0, 0.5)
        p.drawLine(xc, yc, xd, yd)


        for (xw, yw, color, width) in self.obstacles:

            if self.map_origin_set:
                xm, ym = self._world_to_map_frame(xw, yw)
            else:
                xm, ym = xw, yw
            px, py = mapframe_to_px(xm, ym)
            if 0 <= px < self.map_size and 0 <= py < self.map_size:
                pen = QPen(color)
                pen.setWidth(width)
                p.setPen(pen)
                p.drawPoint(px, py)

        p.end()

        self._update_preview()

    def _update_map(self):

        self.map_pixmap = self.background_pixmap.copy()
        self.map_label.setPixmap(self.map_pixmap)


    def _update_preview(self):

        try:
            preview_scaled = self.background_pixmap.scaled(self.preview_size, self.preview_size, Qt.KeepAspectRatio)
            painter = QPainter(preview_scaled)
            painter.setRenderHint(QPainter.Antialiasing)

            if self.map_origin_set:
                rx, ry = self._world_to_map_frame(self.x_pos, self.y_pos)
            else:
                rx, ry = self.x_pos, self.y_pos

            px = int(preview_scaled.width() / 2 + rx * (preview_scaled.width() / 1.0))
            py = int(preview_scaled.height() / 2 - ry * (preview_scaled.height() / 1.0))
            painter.setBrush(QBrush(QColor("red")))
            painter.setPen(QPen(QColor("red")))
            painter.drawEllipse(px - 4, py - 4, 8, 8)
            painter.end()
            self.preview_pixmap = preview_scaled
            self.preview_label.setPixmap(self.preview_pixmap)
        except Exception as e:
            print("Preview update error:", e)

    def _clear_map(self):

        self.obstacles.clear()
        self._render_background()
        self._update_map()
        self._draw_robot()

    def _to_pixel(self, x, y):

        if self.map_origin_set:
            xm, ym = self._world_to_map_frame(x, y)
        else:
            xm, ym = x, y
        px = int(self.map_size / 2 + xm * self.map_scale)
        py = int(self.map_size / 2 - ym * self.map_scale)
        return px, py

    def _world_from_center(self, x_center, y_center, theta, xr, yr):

        cw = math.cos(theta);
        sw = math.sin(theta)
        xw = x_center + xr * cw - yr * sw
        yw = y_center + xr * sw + yr * cw
        return xw, yw

    def _poly_to_qpolygon(self, pts_xy_world):
        from PyQt5.QtGui import QPolygon
        from PyQt5.QtCore import QPoint
        return QPolygon([QPoint(*self._to_pixel(x, y)) for (x, y) in pts_xy_world])

    def _draw_point(self, x, y, color, width=2):

        self.obstacles.append((x, y, color, width))

        self._render_background()
        self._update_map()
        self._draw_robot()


    def _draw_robot(self):

        x_center, y_center = self._transform_offset(self.x_pos, self.y_pos, self.theta,
                                                    self.axle_to_center_x, self.axle_to_center_y)
        x_sensor, y_sensor = self._transform_offset(x_center, y_center, self.theta,
                                                    self.center_to_sensor_x, self.center_to_sensor_y)


        painter = QPainter(self.map_pixmap)
        painter.setRenderHint(QPainter.Antialiasing)


        L = self.body_L;
        W = self.body_W
        halfL = L / 2.0;
        halfW = W / 2.0
        body_pts_r = [
            (+halfL, +halfW),
            (+halfL, -halfW),
            (-halfL, -halfW),
            (-halfL, +halfW),
        ]
        body_pts_w = [self._world_from_center(x_center, y_center, self.theta, xr, yr)
                      for (xr, yr) in body_pts_r]
        painter.setPen(QPen(QColor(60, 60, 60), 2))
        painter.setBrush(QBrush(QColor(220, 220, 220)))
        painter.drawPolygon(self._poly_to_qpolygon(body_pts_w))


        WL = self.wheel_L;
        WW = self.wheel_W
        halfWL = WL / 2.0;
        halfWW = WW / 2.0
        y_off = halfW + halfWW

        def wheel_poly(yc):
            pts_r = [
                (+halfWL, yc + halfWW),
                (+halfWL, yc - halfWW),
                (-halfWL, yc - halfWW),
                (-halfWL, yc + halfWW),
            ]
            return [self._world_from_center(x_center, y_center, self.theta, xr, yr) for (xr, yr) in pts_r]

        left_w = wheel_poly(+y_off)
        right_w = wheel_poly(-y_off)

        painter.setPen(QPen(QColor(30, 30, 30), 2))
        painter.setBrush(QBrush(QColor(120, 120, 120)))
        painter.drawPolygon(self._poly_to_qpolygon(left_w))
        painter.drawPolygon(self._poly_to_qpolygon(right_w))


        pcx, pcy = self._to_pixel(x_center, y_center)
        front_tip = self._world_from_center(x_center, y_center, self.theta, halfL, 0.0)
        pfx, pfy = self._to_pixel(*front_tip)
        painter.setPen(QPen(QColor("red"), 2))
        painter.drawLine(pcx, pcy, pfx, pfy)


        psx, psy = self._to_pixel(x_sensor, y_sensor)
        painter.setBrush(QBrush(QColor("blue")));
        painter.setPen(QPen(QColor("blue")))
        painter.drawEllipse(psx - 3, psy - 3, 6, 6)

        pax, pay = self._to_pixel(self.x_pos, self.y_pos)
        painter.setBrush(QBrush(QColor("black")));
        painter.setPen(QPen(QColor("black")))
        painter.drawEllipse(pax - 3, pay - 3, 6, 6)

        painter.end()
        self.map_label.setPixmap(self.map_pixmap)


        self.odom_label.setText(
            f"AxleX={self.x_pos:.2f}, AxleY={self.y_pos:.2f} | "
            f"CenterX={x_center:.2f}, CenterY={y_center:.2f}, θ={self.theta:.2f} rad"
        )
        self.map_origin_label.setText(self._map_origin_text())


        self._update_preview()

    def _transform_offset(self, x_base, y_base, theta, off_x, off_y):
        xw = x_base + off_x * math.cos(theta) - off_y * math.sin(theta)
        yw = y_base + off_x * math.sin(theta) + off_y * math.cos(theta)
        return xw, yw

    def _world_to_map_frame(self, xw, yw):

        ox, oy, ot = self.map_origin_pose
        dx = xw - ox
        dy = yw - oy
        cos_o = math.cos(ot)
        sin_o = math.sin(ot)
        xm = cos_o * dx + sin_o * dy
        ym = -sin_o * dx + cos_o * dy
        return xm, ym

    def _map_frame_lower_left_world(self):

        ox, oy, ot = self.map_origin_pose
        half = 0.5

        dx = -half * math.cos(ot) + half * math.sin(ot)
        dy = -half * math.sin(ot) - half * math.cos(ot)

        xw = ox + dx
        yw = oy + dy
        return xw, yw, ot

    def _scan_map_request(self):
        self._write_serial("u\n")

    def _draw_ultrasonic_point(self, angle_deg, dist_cm):

        if self.apply_offsets_for_map:
            x_center, y_center = self._transform_offset(
                self.x_pos, self.y_pos, self.theta,
                self.axle_to_center_x, self.axle_to_center_y)
            x_sensor, y_sensor = self._transform_offset(
                x_center, y_center, self.theta,
                self.center_to_sensor_x, self.center_to_sensor_y)
        else:
            x_sensor, y_sensor = self.x_pos, self.y_pos

        total_angle = self.theta + math.radians(angle_deg - 90)
        max_r = 0.20
        step = 0.01
        hit_r = min(dist_cm / 100.0, max_r)


        if dist_cm > 0:
            n = int(hit_r / step)
            for i in range(1, n + 1):
                r = i * step
                x = x_sensor + r * math.cos(total_angle)
                y = y_sensor + r * math.sin(total_angle)
                self._draw_free_sample(x, y)


        if dist_cm <= max_r * 100:
            x_hit = x_sensor + (dist_cm / 100.0) * math.cos(total_angle)
            y_hit = y_sensor + (dist_cm / 100.0) * math.sin(total_angle)
            self._draw_point(x_hit, y_hit, QColor("black"), width=3)

    def _draw_free_sample(self, x, y):

        painter = QPainter(self.map_pixmap)
        pen = QPen(QColor(200, 200, 200));
        pen.setWidth(1)
        painter.setPen(pen)
        px, py = self._to_pixel(x, y)
        painter.drawPoint(px, py)
        painter.end()
        self.map_label.setPixmap(self.map_pixmap)

    def _read_serial(self):
        if not self.serial:
            return
        try:
            while self.serial.in_waiting:
                line = self.serial.readline().decode(errors="ignore").strip()
                if not line:
                    continue
                if line.startswith("s "):
                    self._process_speed(line)
                elif line.startswith("u "):
                    self._process_ultrasonic(line)
        except Exception as e:
            print("Serial read error:", e)

    def _process_speed(self, line):
        parts = line.split()
        if len(parts) < 3:
            return
        try:
            lf, rf = float(parts[1]), float(parts[2])
        except ValueError:
            return

        now = time.time()
        if self.last_time is None:
            self.last_time = now
            return
        dt = now - self.last_time
        self.last_time = now
        if dt <= 0:
            return

        v = (lf + rf) / 2.0
        omega = (rf - lf) / self.wheel_base

        v *= self.linear_scale_positive if v >= 0 else self.linear_scale_negative
        omega *= self.angular_scale_positive if omega >= 0 else self.angular_scale_negative

        dtheta = omega * dt
        theta_mid = self.theta + dtheta / 2.0
        self.x_pos += v * dt * math.cos(theta_mid)
        self.y_pos += v * dt * math.sin(theta_mid)
        self.theta = (self.theta + dtheta + math.pi) % (2 * math.pi) - math.pi


        self._render_background()
        self._update_map()
        self._draw_robot()
        self.offset_label.setText(self._offset_text())

    def _load_offsets(self):
        try:
            with open("odom_offset.txt", "r") as f:
                vals = f.read().split()
                if len(vals) == 4:
                    self.linear_scale_positive, self.linear_scale_negative, \
                    self.angular_scale_positive, self.angular_scale_negative = map(float, vals)
                    print("[INFO] Loaded odom offsets:", vals)
        except FileNotFoundError:
            print("[INFO] No odom_offset.txt found, using defaults")

    def _save_offsets(self):
        try:
            with open("odom_offset.txt", "w") as f:
                f.write(f"{self.linear_scale_positive} {self.linear_scale_negative} "
                        f"{self.angular_scale_positive} {self.angular_scale_negative}\n")
            print("[INFO] Saved odom offsets")
        except Exception as e:
            print("Error saving offsets:", e)


    def _capture_map_origin(self, initial=False):

        self.map_origin_pose = (self.x_pos, self.y_pos, self.theta)
        self.map_origin_set = True

        self._render_background()
        self._update_map()
        self._draw_robot()
        if initial:
            print(f"[INFO] Map origin set at startup: {self.map_origin_pose}")
        else:
            print(f"[INFO] Map origin updated to current pose: {self.map_origin_pose}")

    def _map_origin_text(self):
        if not self.map_origin_set:
            return "Map origin: (not set)"
        ox, oy, ot = self.map_origin_pose
        return f"Map origin (world): x={ox:.3f}, y={oy:.3f}, θ={ot:.3f} rad"

    def _save_map_and_config(self):

        out_dir = "maps"
        os.makedirs(out_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        img_fn = f"map_{ts}.png"
        yaml_fn = f"map_{ts}.yaml"
        cfg_fn = f"map_{ts}_config.json"

        img_path = os.path.join(out_dir, img_fn)
        yaml_path = os.path.join(out_dir, yaml_fn)
        cfg_path = os.path.join(out_dir, cfg_fn)


        ok = self.background_pixmap.save(img_path)
        if not ok:
            print("[ERROR] Failed to save map image:", img_path)
            return
        print("[INFO] Saved map image:", img_path)


        resolution = 1.0 / self.map_scale


        origin_x, origin_y, origin_yaw = self._map_frame_lower_left_world()

        yaml_text = (
            f"image: {img_fn}\n"
            f"resolution: {resolution:.6f}\n"
            f"origin: [{origin_x:.6f}, {origin_y:.6f}, {origin_yaw:.6f}]\n"
            f"negate: 0\n"
            f"occupied_thresh: 0.65\n"
            f"free_thresh: 0.196\n"
        )
        try:
            with open(yaml_path, "w") as f:
                f.write(yaml_text)
            print("[INFO] Saved map YAML:", yaml_path)
        except Exception as e:
            print("Error saving yaml:", e)


        meta = {
            "map_image": img_fn,
            "map_yaml": yaml_fn,
            "map_origin_pose": {"ox": self.map_origin_pose[0], "oy": self.map_origin_pose[1], "ot": self.map_origin_pose[2]},
            "odom_offsets": {
                "lin_pos": self.linear_scale_positive,
                "lin_neg": self.linear_scale_negative,
                "ang_pos": self.angular_scale_positive,
                "ang_neg": self.angular_scale_negative
            },
            "map_info": {"map_size_px": self.map_size, "map_scale_px_per_m": self.map_scale, "resolution_m_per_px": resolution}
        }
        try:
            with open(cfg_path, "w") as f:
                json.dump(meta, f, indent=2)
            print("[INFO] Saved map config JSON:", cfg_path)
        except Exception as e:
            print("Error saving map config json:", e)

        self.status_label.setText(f"Saved map {img_fn} + {yaml_fn}")


        try:
            dialog = QDialog(self)
            dialog.setWindowTitle("Map Saved Preview")
            vbox = QVBoxLayout(dialog)

            info_label = QLabel(f"Bản đồ đã lưu: {img_path}")
            vbox.addWidget(info_label)


            preview_pix = QPixmap(img_path)
            if not preview_pix.isNull():
                scaled = preview_pix.scaled(400, 400, Qt.KeepAspectRatio)
                img_label = QLabel()
                img_label.setPixmap(scaled)
                vbox.addWidget(img_label)


            buttons = QDialogButtonBox()
            btn_open = buttons.addButton("Open Folder", QDialogButtonBox.ActionRole)
            btn_close = buttons.addButton(QDialogButtonBox.Close)
            btn_open.clicked.connect(lambda: os.startfile(os.path.abspath(out_dir)))
            btn_close.clicked.connect(dialog.accept)
            vbox.addWidget(buttons)

            dialog.exec_()
        except Exception as e:
            print("Error showing save preview dialog:", e)

    def _load_map_config_if_any(self):

        cfg_file = "map_config.json"
        if not os.path.exists(cfg_file):
            return
        try:
            with open(cfg_file, "r") as f:
                meta = json.load(f)

            mpose = meta.get("map_origin_pose", None)
            if mpose:
                self.map_origin_pose = (float(mpose.get("ox", 0.0)), float(mpose.get("oy", 0.0)), float(mpose.get("ot", 0.0)))
                self.map_origin_set = True
                print("[INFO] Loaded map origin from map_config.json:", self.map_origin_pose)

            od = meta.get("odom_offsets", None)
            if od:
                try:
                    self.linear_scale_positive = float(od.get("lin_pos", self.linear_scale_positive))
                    self.linear_scale_negative = float(od.get("lin_neg", self.linear_scale_negative))
                    self.angular_scale_positive = float(od.get("ang_pos", self.angular_scale_positive))
                    self.angular_scale_negative = float(od.get("ang_neg", self.angular_scale_negative))
                    print("[INFO] Loaded odom offsets from map_config.json")
                except:
                    pass
        except Exception as e:
            print("Error loading map_config.json:", e)


    def _add_slider(self, text, min_val, max_val, init_val, scale):
        lbl = QLabel(f"{text}: {init_val:.2f}")
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(int(min_val * scale))
        slider.setMaximum(int(max_val * scale))
        slider.setValue(int(init_val * scale))

        def update_label(value):
            real = value / scale
            lbl.setText(f"{text}: {real:.2f}")
            if "linear" in text:
                self.base_speed = real
            else:
                self.base_turn = real
            self.status_label.setText(self._vels())

        slider.valueChanged.connect(update_label)
        box = QVBoxLayout()
        box.addWidget(lbl)
        box.addWidget(slider)
        self.layout.addLayout(box)
        return slider

    def _vels(self):
        return f"speed={self.base_speed:.2f}, turn={self.base_turn:.2f}"

    def _offset_text(self):
        return (f"lin(+){self.linear_scale_positive:.2f} lin(-){self.linear_scale_negative:.2f} | "
                f"ang(+){self.angular_scale_positive:.2f} ang(-){self.angular_scale_negative:.2f}")

    def _set_cmd(self, x, th):
        self.cmd_x = x
        self.cmd_th = th

    def _clear_cmd(self):
        self.cmd_x = 0
        self.cmd_th = 0

    def _emergency_stop(self):
        self._publish_direct(0.0, 0.0)
        self._clear_cmd()

    def _publish_cmd(self):
        lin = self.cmd_x * self.base_speed
        ang = self.cmd_th * self.base_turn
        self._write_serial(f"v {lin:.3f} {ang:.3f}\n")

    def _publish_direct(self, lin, ang):
        self._write_serial(f"v {lin:.3f} {ang:.3f}\n")

    def _write_serial(self, s):
        if not self.serial:
            return
        try:
            self.serial.write(s.encode())
        except Exception as e:
            print("Serial write error:", e)

    def closeEvent(self, event):

        self._save_offsets()

        try:
            default_cfg = {
                "map_origin_pose": {"ox": self.map_origin_pose[0], "oy": self.map_origin_pose[1], "ot": self.map_origin_pose[2]},
                "odom_offsets": {
                    "lin_pos": self.linear_scale_positive,
                    "lin_neg": self.linear_scale_negative,
                    "ang_pos": self.angular_scale_positive,
                    "ang_neg": self.angular_scale_negative
                }
            }
            with open("map_config.json", "w") as f:
                json.dump(default_cfg, f, indent=2)
            print("[INFO] Saved default map_config.json")
        except Exception as e:
            print("Error saving default map_config.json:", e)

        if self.serial and self.serial.is_open:
            try:
                self.serial.close()
            except:
                pass
        event.accept()

    def _process_ultrasonic(self, line):
        parts = line.split()
        if len(parts) < 3:
            return
        try:
            angle = float(parts[1])
            dist = float(parts[2])
        except ValueError:
            return

        if 2 <= dist <= 400:
            self._draw_ultrasonic_point(angle, dist)
    def _add_control_buttons(self):
        grid = QHBoxLayout()
        col_move = QVBoxLayout()
        btn_forward = QPushButton("↑ Tiến")
        btn_backward = QPushButton("↓ Lùi")
        col_move.addWidget(btn_forward)
        col_move.addWidget(btn_backward)
        col_turn = QVBoxLayout()
        btn_left = QPushButton("⟲ Trái")
        btn_right = QPushButton("⟳ Phải")
        col_turn.addWidget(btn_left)
        col_turn.addWidget(btn_right)
        grid.addLayout(col_move)
        grid.addLayout(col_turn)
        self.layout.addLayout(grid)


        btn_stop = QPushButton("Dừng")
        btn_clear = QPushButton("Clear map")
        btn_scan = QPushButton("Scan Map")
        btn_set_origin = QPushButton("Set Pose Origin")
        btn_save_map = QPushButton("Save Map + Config")

        btn_load_map = QPushButton("Load Map")

        self.layout.addWidget(btn_stop)
        self.layout.addWidget(btn_clear)
        self.layout.addWidget(btn_scan)
        self.layout.addWidget(btn_set_origin)
        self.layout.addWidget(btn_save_map)
        self.layout.addWidget(btn_load_map)

        btn_forward.pressed.connect(lambda: self._set_cmd(1, 0))
        btn_forward.released.connect(self._clear_cmd)
        btn_backward.pressed.connect(lambda: self._set_cmd(-1, 0))
        btn_backward.released.connect(self._clear_cmd)
        btn_left.pressed.connect(lambda: self._set_cmd(0, 1))
        btn_left.released.connect(self._clear_cmd)
        btn_right.pressed.connect(lambda: self._set_cmd(0, -1))
        btn_right.released.connect(self._clear_cmd)

        btn_stop.clicked.connect(self._emergency_stop)
        btn_clear.clicked.connect(self._clear_map)
        btn_scan.clicked.connect(self._scan_map_request)
        btn_set_origin.clicked.connect(lambda: self._capture_map_origin(initial=False))
        btn_save_map.clicked.connect(self._save_map_and_config)
        btn_load_map.clicked.connect(self._load_map_from_file)  # 👉 gọi hàm load mới

    def _load_map_from_file(self):

        from PyQt5.QtWidgets import QFileDialog, QMessageBox
        try:
            map_dir = "maps"
            os.makedirs(map_dir, exist_ok=True)
            path, _ = QFileDialog.getOpenFileName(
                self, "Chọn file map config", map_dir, "Map Config (*.json)"
            )
            if not path:
                return

            with open(path, "r") as f:
                meta = json.load(f)

            img_fn = meta.get("map_image", None)
            if not img_fn:
                QMessageBox.warning(self, "Lỗi", "Không tìm thấy tên ảnh bản đồ trong file JSON!")
                return

            img_path = os.path.join(os.path.dirname(path), img_fn)
            if not os.path.exists(img_path):
                QMessageBox.warning(self, "Lỗi", f"Không tìm thấy ảnh: {img_path}")
                return


            mpose = meta.get("map_origin_pose", None)
            if mpose:
                self.map_origin_pose = (
                    float(mpose.get("ox", 0.0)),
                    float(mpose.get("oy", 0.0)),
                    float(mpose.get("ot", 0.0))
                )
                self.map_origin_set = True

            od = meta.get("odom_offsets", None)
            if od:
                self.linear_scale_positive = float(od.get("lin_pos", self.linear_scale_positive))
                self.linear_scale_negative = float(od.get("lin_neg", self.linear_scale_negative))
                self.angular_scale_positive = float(od.get("ang_pos", self.angular_scale_positive))
                self.angular_scale_negative = float(od.get("ang_neg", self.angular_scale_negative))

            info = meta.get("map_info", None)
            if info:
                self.map_size = int(info.get("map_size_px", self.map_size))
                self.map_scale = float(info.get("map_scale_px_per_m", self.map_scale))


            loaded_pixmap = QPixmap(img_path)
            if loaded_pixmap.isNull():
                QMessageBox.warning(self, "Lỗi", f"Không thể đọc ảnh bản đồ: {img_path}")
                return


            self.loaded_map_pixmap = loaded_pixmap.copy()
            self.use_loaded_map = True


            self.background_pixmap = QPixmap(self.map_size, self.map_size)
            self._render_background()
            self._update_map()
            self._draw_robot()
            self.update()

            self.status_label.setText(f"Loaded map from {os.path.basename(path)}")
            print(f"[INFO] Loaded map from {path}")

            QMessageBox.information(self, "Thành công", f"Đã load bản đồ: {os.path.basename(path)}")

        except Exception as e:
            QMessageBox.critical(self, "Lỗi", f"Lỗi khi load bản đồ:\n{e}")
            print("Error loading map file:", e)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    gui = TeleopROSLike(port="COM6", baud=115200, repeat_hz=10)
    gui.resize(900, 700)
    gui.show()
    sys.exit(app.exec_())
