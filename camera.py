"""
camera.py - Gerçek zamanlı kamera akışı yönetimi
"""

import cv2
import threading
import numpy as np
from datetime import datetime


class CameraStream:
    """Thread-safe kamera akışı sınıfı"""

    def __init__(self, source=0, width=640, height=480):
        self.source = source
        self.width = width
        self.height = height
        self.cap = None
        self.frame = None
        self.running = False
        self.lock = threading.Lock()
        self.fps = 0
        self._frame_count = 0
        self._fps_time = datetime.now()

    def start(self):
        """Kamera akışını başlat"""
        self.cap = cv2.VideoCapture(self.source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)

        if not self.cap.isOpened():
            raise RuntimeError(f"Kamera açılamadı: {self.source}")

        self.running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        return self

    def _capture_loop(self):
        """Arka planda sürekli kare yakala"""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
                self._update_fps()

    def _update_fps(self):
        self._frame_count += 1
        elapsed = (datetime.now() - self._fps_time).total_seconds()
        if elapsed >= 1.0:
            self.fps = self._frame_count / elapsed
            self._frame_count = 0
            self._fps_time = datetime.now()

    def read(self):
        """Mevcut kareyi döndür"""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def stop(self):
        """Kamera akışını durdur"""
        self.running = False
        if self.cap:
            self.cap.release()

    def is_running(self):
        return self.running and self.cap is not None and self.cap.isOpened()

    def get_available_cameras(self):
        """Bağlı kameraları listele"""
        cameras = []
        for i in range(5):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                cameras.append(i)
                cap.release()
        return cameras


class ImagePreprocessor:
    """Görüntü ön işleme sınıfı"""

    def __init__(self, target_size=(256, 256)):
        self.target_size = target_size

    def preprocess(self, frame):
        """Kareyi modele hazırla"""
        if frame is None:
            return None

        # Yeniden boyutlandır
        resized = cv2.resize(frame, self.target_size)

        # Gürültü gider
        denoised = cv2.fastNlMeansDenoisingColored(resized, None, 10, 10, 7, 21)

        # Normalize et (0-1 arasına)
        normalized = denoised.astype(np.float32) / 255.0

        return normalized

    def enhance_contrast(self, frame):
        """Kontrast iyileştirme (CLAHE)"""
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        enhanced = cv2.merge((cl, a, b))
        return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    def extract_roi(self, frame, roi_rect):
        """İlgi bölgesini kes (x, y, w, h)"""
        if roi_rect is None:
            return frame
        x, y, w, h = roi_rect
        return frame[y:y+h, x:x+w]
