"""
ui.py - PyQt5 Masaüstü Arayüzü
Endüstriyel Anomali Tespit Sistemi
"""

import sys
import cv2
import numpy as np
from datetime import datetime
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QSlider, QComboBox, QGroupBox, QTextEdit,
    QSplitter, QStatusBar, QProgressBar, QFrame, QSpinBox, QCheckBox,
    QFileDialog, QMessageBox
)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap, QFont

from camera import CameraStream, ImagePreprocessor
from detector import StatisticalDetector, EdgeAnomalyDetector, AnomalyLogger


# ─────────────────────────────────────────────
# Renkler & Stil
# ─────────────────────────────────────────────
DARK_BG       = "#0d0f14"
PANEL_BG      = "#13161e"
CARD_BG       = "#1a1d27"
BORDER        = "#252836"
ACCENT_CYAN   = "#00e5ff"
ACCENT_GREEN  = "#00ff88"
ACCENT_RED    = "#ff3355"
ACCENT_YELLOW = "#ffcc00"
TEXT_PRIMARY  = "#e8eaf0"
TEXT_MUTED    = "#6b7280"

STYLESHEET = f"""
QMainWindow, QWidget {{
    background-color: {DARK_BG};
    color: {TEXT_PRIMARY};
    font-family: 'Consolas', 'Courier New', monospace;
}}
QGroupBox {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 8px;
    margin-top: 12px;
    padding: 8px;
    font-size: 11px;
    font-weight: bold;
    color: {ACCENT_CYAN};
    letter-spacing: 1px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 0 6px;
    left: 12px;
}}
QPushButton {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {TEXT_PRIMARY};
    padding: 8px 16px;
    font-family: 'Consolas', monospace;
    font-size: 11px;
    font-weight: bold;
}}
QPushButton:hover {{
    background-color: #222536;
    border-color: {ACCENT_CYAN};
    color: {ACCENT_CYAN};
}}
QPushButton#btnStart {{
    background-color: #003d2b;
    border-color: {ACCENT_GREEN};
    color: {ACCENT_GREEN};
}}
QPushButton#btnStop {{
    background-color: #3d0015;
    border-color: {ACCENT_RED};
    color: {ACCENT_RED};
}}
QPushButton#btnCalibrate {{
    background-color: #1a1500;
    border-color: {ACCENT_YELLOW};
    color: {ACCENT_YELLOW};
}}
QSlider::groove:horizontal {{
    background: {BORDER};
    height: 4px;
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {ACCENT_CYAN};
    width: 14px;
    height: 14px;
    margin: -5px 0;
    border-radius: 7px;
}}
QSlider::sub-page:horizontal {{
    background: {ACCENT_CYAN};
    border-radius: 2px;
}}
QComboBox {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    padding: 6px 10px;
    color: {TEXT_PRIMARY};
    font-family: 'Consolas', monospace;
    font-size: 11px;
}}
QComboBox QAbstractItemView {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    selection-background-color: #222536;
    color: {TEXT_PRIMARY};
}}
QTextEdit {{
    background-color: {DARK_BG};
    border: 1px solid {BORDER};
    border-radius: 6px;
    color: {ACCENT_GREEN};
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 11px;
    padding: 6px;
}}
QProgressBar {{
    background-color: {CARD_BG};
    border: 1px solid {BORDER};
    border-radius: 4px;
    height: 8px;
    text-align: center;
    color: transparent;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background-color: {ACCENT_RED};
}}
QStatusBar {{
    background-color: {PANEL_BG};
    border-top: 1px solid {BORDER};
    color: {TEXT_MUTED};
    font-family: 'Consolas', monospace;
    font-size: 10px;
}}
QCheckBox {{
    color: {TEXT_PRIMARY};
    font-family: 'Consolas', monospace;
    font-size: 11px;
    spacing: 8px;
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {BORDER};
    border-radius: 3px;
    background: {CARD_BG};
}}
QCheckBox::indicator:checked {{
    background-color: {ACCENT_CYAN};
    border-color: {ACCENT_CYAN};
}}
"""


class VideoThread(QThread):
    frame_ready    = pyqtSignal(np.ndarray, np.ndarray, object)
    error_occurred = pyqtSignal(str)
    fps_updated    = pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.camera = None
        self.preprocessor = ImagePreprocessor(target_size=(320, 320))
        self.stat_detector = StatisticalDetector(threshold=0.4)
        self.edge_detector = EdgeAnomalyDetector(threshold=0.25)
        self.logger = AnomalyLogger("logs")

        self.running = False
        self.paused = False
        self.camera_index = 0
        self.detection_method = "statistical"
        self.save_anomalies = True
        self.calibrating = False
        self.calib_frames = []
        self.calib_target = 30
        self.roi_rect = None

    def start_camera(self, index=0):
        self.camera_index = index
        self.running = True
        self.paused = False
        self.start()

    def run(self):
        try:
            self.camera = CameraStream(self.camera_index).start()
        except RuntimeError as e:
            self.error_occurred.emit(str(e))
            return

        while self.running:
            if self.paused:
                self.msleep(50)
                continue

            frame = self.camera.read()
            if frame is None:
                self.msleep(10)
                continue

            self.fps_updated.emit(self.camera.fps)

            working = frame.copy()
            if self.roi_rect:
                x, y, w, h = self.roi_rect
                working = working[y:y+h, x:x+w]

            if self.calibrating:
                self.calib_frames.append(working)
                if len(self.calib_frames) >= self.calib_target:
                    self.stat_detector.calibrate(self.calib_frames)
                    self.edge_detector.set_reference(self.calib_frames[-1])
                    self.calib_frames = []
                    self.calibrating = False
                self.frame_ready.emit(frame, frame, None)
                self.msleep(30)
                continue

            if self.detection_method == "statistical":
                result = self.stat_detector.detect(working)
            elif self.detection_method == "edge":
                result = self.edge_detector.detect(working)
            else:
                r1 = self.stat_detector.detect(working)
                r2 = self.edge_detector.detect(working)
                combined_score = (r1.score + r2.score) / 2
                r1.score = combined_score
                r1.is_anomaly = combined_score > self.stat_detector.threshold
                r1.method = "combined"
                result = r1

            if result.is_anomaly and self.save_anomalies:
                self.logger.log(result, working)

            output_frame = self._draw_result(frame, result, working)
            self.frame_ready.emit(frame, output_frame, result)
            self.msleep(25)

        if self.camera:
            self.camera.stop()

    def _draw_result(self, frame, result, working):
        if result is None:
            return frame

        out = frame.copy()

        if result.anomaly_map is not None:
            h, w = out.shape[:2]
            heatmap_resized = cv2.resize(result.anomaly_map, (w, h))
            out = cv2.addWeighted(out, 0.65, heatmap_resized, 0.35, 0)

        roi_offset = (self.roi_rect[0], self.roi_rect[1]) if self.roi_rect else (0, 0)
        for (x, y, bw, bh) in result.bounding_boxes:
            rx, ry = x + roi_offset[0], y + roi_offset[1]
            color = (0, 50, 255) if result.is_anomaly else (0, 220, 130)
            cv2.rectangle(out, (rx, ry), (rx+bw, ry+bh), color, 2)
            cv2.putText(out, f"HATA {result.score:.2f}", (rx, ry - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        status_color = (0, 50, 255) if result.is_anomaly else (0, 180, 80)
        status_text  = "! ANOMALi TESPiT EDiLDi" if result.is_anomaly else "NORMAL"
        cv2.rectangle(out, (0, 0), (out.shape[1], 32), (10, 10, 18), -1)
        cv2.putText(out, status_text, (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2)

        info = f"SKOR: {result.score:.3f}  |  {result.method.upper()}  |  KARE: {result.frame_id}"
        cv2.putText(out, info, (10, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 100, 130), 1)
        return out

    def stop_camera(self):
        self.running = False
        self.wait(3000)

    def set_threshold(self, value):
        t = value / 100.0
        self.stat_detector.threshold = t
        self.edge_detector.threshold = t * 0.6

    def start_calibration(self):
        self.calib_frames = []
        self.calibrating = True

    def reset_detectors(self):
        self.stat_detector.reset_calibration()
        self.calib_frames = []
        self.calibrating = False


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        self.video_thread = VideoThread()
        self.video_thread.frame_ready.connect(self.update_frame)
        self.video_thread.error_occurred.connect(self.show_error)
        self.video_thread.fps_updated.connect(self.update_fps)

        self._anomaly_history = []
        self._total_frames = 0
        self._anomaly_frames = 0
        self._is_running = False
        self._session_start = None

        self.setWindowTitle("Endustriyel Anomali Tespit Sistemi")
        self.setMinimumSize(1280, 820)
        self.setStyleSheet(STYLESHEET)

        self._build_ui()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(12)

        splitter = QSplitter(Qt.Horizontal)

        # Sol: Video
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setSpacing(8)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.video_label = QLabel("KAMERA BEKLENIYOR...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet(f"""
            background: #080a0f;
            border: 1px solid {BORDER};
            border-radius: 8px;
            color: {TEXT_MUTED};
            font-size: 13px;
            letter-spacing: 2px;
        """)
        left_layout.addWidget(self.video_label, 1)

        self.heatmap_label = QLabel("ANOMALI ISI HARITASI")
        self.heatmap_label.setAlignment(Qt.AlignCenter)
        self.heatmap_label.setMinimumHeight(160)
        self.heatmap_label.setStyleSheet(f"""
            background: #080a0f;
            border: 1px solid {BORDER};
            border-radius: 6px;
            color: {TEXT_MUTED};
            font-size: 10px;
        """)
        left_layout.addWidget(self.heatmap_label)

        splitter.addWidget(left)

        # Sağ: Kontrol
        right = QWidget()
        right.setFixedWidth(320)
        right_layout = QVBoxLayout(right)
        right_layout.setSpacing(10)
        right_layout.setContentsMargins(0, 0, 0, 0)

        right_layout.addWidget(self._build_score_card())
        right_layout.addWidget(self._build_controls())
        right_layout.addWidget(self._build_stats())
        right_layout.addWidget(self._build_log())

        splitter.addWidget(right)
        splitter.setStretchFactor(0, 1)
        root.addWidget(splitter)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Hazir  |  Kamera secin ve baslatın")

        self.fps_label = QLabel("FPS: --")
        self.fps_label.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 10px;")
        self.status_bar.addPermanentWidget(self.fps_label)

    def _build_score_card(self):
        group = QGroupBox("Anlik Anomali Skoru")
        layout = QVBoxLayout(group)

        self.score_label = QLabel("0.000")
        self.score_label.setAlignment(Qt.AlignCenter)
        self.score_label.setStyleSheet(f"color: {ACCENT_GREEN}; font-size: 42px; font-weight: bold;")
        layout.addWidget(self.score_label)

        self.status_indicator = QLabel("● NORMAL")
        self.status_indicator.setAlignment(Qt.AlignCenter)
        self.status_indicator.setStyleSheet(f"color: {ACCENT_GREEN}; font-size: 13px; font-weight: bold; letter-spacing: 2px;")
        layout.addWidget(self.status_indicator)

        self.score_bar = QProgressBar()
        self.score_bar.setRange(0, 100)
        self.score_bar.setValue(0)
        self.score_bar.setFixedHeight(10)
        layout.addWidget(self.score_bar)

        return group

    def _build_controls(self):
        group = QGroupBox("Kontroller")
        layout = QVBoxLayout(group)
        layout.setSpacing(8)

        cam_row = QHBoxLayout()
        cam_row.addWidget(QLabel("Kamera:"))
        self.cam_combo = QComboBox()
        self.cam_combo.addItems(["Kamera 0", "Kamera 1", "Kamera 2"])
        cam_row.addWidget(self.cam_combo)
        layout.addLayout(cam_row)

        method_row = QHBoxLayout()
        method_row.addWidget(QLabel("Yontem:"))
        self.method_combo = QComboBox()
        self.method_combo.addItems(["Istatistiksel", "Kenar Tabanli", "Kombine"])
        self.method_combo.currentIndexChanged.connect(self._on_method_change)
        method_row.addWidget(self.method_combo)
        layout.addLayout(method_row)

        self.threshold_label = QLabel("Esik Degeri: 0.40")
        layout.addWidget(self.threshold_label)

        self.threshold_slider = QSlider(Qt.Horizontal)
        self.threshold_slider.setRange(5, 80)
        self.threshold_slider.setValue(40)
        self.threshold_slider.valueChanged.connect(self._on_threshold_change)
        layout.addWidget(self.threshold_slider)

        self.save_check = QCheckBox("Anomalileri kaydet")
        self.save_check.setChecked(True)
        self.save_check.toggled.connect(lambda v: setattr(self.video_thread, 'save_anomalies', v))
        layout.addWidget(self.save_check)

        btn_row1 = QHBoxLayout()
        self.btn_start = QPushButton("▶ BASLAT")
        self.btn_start.setObjectName("btnStart")
        self.btn_start.clicked.connect(self.start_detection)

        self.btn_stop = QPushButton("■ DURDUR")
        self.btn_stop.setObjectName("btnStop")
        self.btn_stop.clicked.connect(self.stop_detection)
        self.btn_stop.setEnabled(False)

        btn_row1.addWidget(self.btn_start)
        btn_row1.addWidget(self.btn_stop)
        layout.addLayout(btn_row1)

        btn_row2 = QHBoxLayout()
        self.btn_calibrate = QPushButton("KALIBRASYON")
        self.btn_calibrate.setObjectName("btnCalibrate")
        self.btn_calibrate.clicked.connect(self.start_calibration)
        self.btn_calibrate.setEnabled(False)

        btn_reset = QPushButton("SIFIRLA")
        btn_reset.clicked.connect(self.reset_detectors)

        btn_row2.addWidget(self.btn_calibrate)
        btn_row2.addWidget(btn_reset)
        layout.addLayout(btn_row2)

        return group

    def _build_stats(self):
        group = QGroupBox("Istatistikler")
        layout = QVBoxLayout(group)
        layout.setSpacing(4)

        self.stat_labels = {}
        stats = [
            ("total_frames",  "Toplam Kare",    "--"),
            ("anomaly_count", "Anomali Sayisi",  "--"),
            ("anomaly_rate",  "Anomali Orani",   "--"),
            ("session_time",  "Oturum Suresi",   "--"),
        ]
        for key, label, val in stats:
            row = QHBoxLayout()
            lbl = QLabel(label + ":")
            lbl.setStyleSheet(f"color: {TEXT_MUTED}; font-size: 11px;")
            val_lbl = QLabel(val)
            val_lbl.setStyleSheet(f"color: {TEXT_PRIMARY}; font-size: 11px; font-weight: bold;")
            val_lbl.setAlignment(Qt.AlignRight)
            row.addWidget(lbl)
            row.addWidget(val_lbl)
            self.stat_labels[key] = val_lbl
            layout.addLayout(row)

        return group

    def _build_log(self):
        group = QGroupBox("Olay Gunlugu")
        layout = QVBoxLayout(group)

        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setMaximumHeight(180)
        layout.addWidget(self.log_text)

        btn_clear = QPushButton("Gunlugu Temizle")
        btn_clear.clicked.connect(self.log_text.clear)
        layout.addWidget(btn_clear)

        return group

    # ── Slotlar ──────────────────────────────
    def start_detection(self):
        idx = self.cam_combo.currentIndex()
        self.video_thread.start_camera(idx)
        self._is_running = True
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_calibrate.setEnabled(True)
        self.status_bar.showMessage("Calisiyor  |  Tespit aktif")
        self._session_start = datetime.now()
        self._log(f"Kamera {idx} baslatildi")

        self.stat_timer = QTimer()
        self.stat_timer.timeout.connect(self._update_stats)
        self.stat_timer.start(1000)

    def stop_detection(self):
        self.video_thread.stop_camera()
        self._is_running = False
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_calibrate.setEnabled(False)
        self.status_bar.showMessage("Durduruldu")
        self._log("Tespit durduruldu")
        if hasattr(self, 'stat_timer'):
            self.stat_timer.stop()

    def start_calibration(self):
        self.video_thread.start_calibration()
        self.status_bar.showMessage("Kalibrasyon... 30 kare toplanıyor")
        self._log("Kalibrasyon basladi (30 normal kare alinıyor)")
        QTimer.singleShot(2500, lambda: self._log("Kalibrasyon tamamlandi"))

    def reset_detectors(self):
        self.video_thread.reset_detectors()
        self._anomaly_history.clear()
        self._total_frames = 0
        self._anomaly_frames = 0
        self._log("Dedektorler sifirlandı")

    def update_frame(self, raw_frame, processed_frame, result):
        self._total_frames += 1

        h, w = processed_frame.shape[:2]
        rgb = cv2.cvtColor(processed_frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        pix = QPixmap.fromImage(qimg).scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(pix)

        if result is None:
            return

        score = result.score
        self._anomaly_history.append(score)
        if len(self._anomaly_history) > 100:
            self._anomaly_history.pop(0)

        score_color = ACCENT_RED if result.is_anomaly else ACCENT_GREEN
        self.score_label.setText(f"{score:.3f}")
        self.score_label.setStyleSheet(f"color: {score_color}; font-size: 42px; font-weight: bold;")

        if result.is_anomaly:
            self._anomaly_frames += 1
            self.status_indicator.setText("⚠ ANOMALİ!")
            self.status_indicator.setStyleSheet(f"color: {ACCENT_RED}; font-size: 13px; font-weight: bold;")
            self._log(f"HATA [{result.timestamp}] skor={score:.3f} bbox={len(result.bounding_boxes)}")
        else:
            self.status_indicator.setText("● NORMAL")
            self.status_indicator.setStyleSheet(f"color: {ACCENT_GREEN}; font-size: 13px; font-weight: bold;")

        self.score_bar.setValue(int(min(score * 200, 100)))

        if result.anomaly_map is not None:
            hm = result.anomaly_map
            hm_rgb = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
            hh, hw = hm_rgb.shape[:2]
            hm_img = QImage(hm_rgb.data, hw, hh, hw * 3, QImage.Format_RGB888)
            hm_pix = QPixmap.fromImage(hm_img).scaled(
                self.heatmap_label.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
            self.heatmap_label.setPixmap(hm_pix)

    def update_fps(self, fps):
        self.fps_label.setText(f"FPS: {fps:.1f}")

    def _update_stats(self):
        if not self._is_running or self._session_start is None:
            return
        rate = (self._anomaly_frames / max(self._total_frames, 1)) * 100
        elapsed = int((datetime.now() - self._session_start).total_seconds())
        h, m, s = elapsed // 3600, (elapsed % 3600) // 60, elapsed % 60

        self.stat_labels["total_frames"].setText(str(self._total_frames))
        self.stat_labels["anomaly_count"].setText(str(self._anomaly_frames))
        self.stat_labels["anomaly_rate"].setText(f"{rate:.1f}%")
        self.stat_labels["session_time"].setText(f"{h:02d}:{m:02d}:{s:02d}")

    def _on_threshold_change(self, value):
        self.threshold_label.setText(f"Esik Degeri: {value/100:.2f}")
        self.video_thread.set_threshold(value)

    def _on_method_change(self, index):
        methods = ["statistical", "edge", "combined"]
        self.video_thread.detection_method = methods[index]
        self._log(f"Yontem: {methods[index]}")

    def show_error(self, msg):
        QMessageBox.critical(self, "Hata", f"Kamera hatasi:\n{msg}")
        self.stop_detection()

    def _log(self, message):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.append(f"<span style='color:{TEXT_MUTED}'>[{ts}]</span> {message}")
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )

    def closeEvent(self, event):
        self.video_thread.stop_camera()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setApplicationName("Anomali Tespit Sistemi")
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
