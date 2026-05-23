"""
detector.py - Anomali tespit motoru
OpenCV tabanlı istatistiksel ve görüntü işleme yöntemleri kullanır.
Opsiyonel: anomalib kuruluysa derin öğrenme modeli de kullanılabilir.
"""

import cv2
import numpy as np
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import json
import os


@dataclass
class AnomalyResult:
    """Anomali tespit sonucu"""
    timestamp: str
    score: float                          # 0.0 - 1.0 arası anomali skoru
    is_anomaly: bool
    confidence: float                     # Güven yüzdesi
    anomaly_map: Optional[np.ndarray]    # Isı haritası
    bounding_boxes: List[Tuple] = field(default_factory=list)  # [(x,y,w,h), ...]
    method: str = "statistical"
    frame_id: int = 0

    def to_dict(self):
        return {
            "timestamp": self.timestamp,
            "score": round(self.score, 4),
            "is_anomaly": self.is_anomaly,
            "confidence": round(self.confidence, 2),
            "method": self.method,
            "frame_id": self.frame_id,
            "bbox_count": len(self.bounding_boxes)
        }


class StatisticalDetector:
    """
    İstatistiksel anomali tespiti.
    Normal görüntülerin referans modelini oluşturur,
    sapmaları anomali olarak işaretler.
    """

    def __init__(self, threshold=0.45, learning_rate=0.02):
        self.threshold = threshold
        self.learning_rate = learning_rate
        self.background_model = None
        self.std_model = None
        self.is_calibrated = False
        self.calibration_frames = []
        self.frame_id = 0

        # MOG2 arka plan çıkarıcı
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=200,
            varThreshold=40,
            detectShadows=False
        )

    def calibrate(self, frames: List[np.ndarray]):
        """Normal görüntülerle kalibrasyon yap"""
        if len(frames) < 5:
            return False

        gray_frames = []
        for f in frames:
            gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
            gray_frames.append(gray)

        stack = np.stack(gray_frames, axis=0)
        self.background_model = np.mean(stack, axis=0)
        self.std_model = np.std(stack, axis=0) + 1e-6  # sıfıra bölme önlemi
        self.is_calibrated = True
        return True

    def detect(self, frame: np.ndarray) -> AnomalyResult:
        """Karedeki anomalileri tespit et"""
        self.frame_id += 1
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)

        if not self.is_calibrated:
            # Kalibrasyon yoksa MOG2 kullan
            return self._mog2_detect(frame, gray, timestamp)

        # Z-score tabanlı anomali haritası
        z_score = np.abs(gray - self.background_model) / self.std_model
        anomaly_map = np.clip(z_score / 10.0, 0, 1)

        # Arka planı güncelle (online learning)
        self.background_model = ((1 - self.learning_rate) * self.background_model
                                  + self.learning_rate * gray)

        # Anomali skoru
        score = float(np.mean(anomaly_map))
        is_anomaly = score > self.threshold

        # Bounding box tespiti
        bboxes = self._find_anomaly_regions(anomaly_map, threshold=0.5)

        # Isı haritasını renklendir
        heatmap = self._colorize_heatmap(anomaly_map, frame)

        confidence = min(score / self.threshold, 1.0) * 100 if is_anomaly else (1 - score / self.threshold) * 100

        return AnomalyResult(
            timestamp=timestamp,
            score=score,
            is_anomaly=is_anomaly,
            confidence=confidence,
            anomaly_map=heatmap,
            bounding_boxes=bboxes,
            method="z-score",
            frame_id=self.frame_id
        )

    def _mog2_detect(self, frame, gray, timestamp):
        """MOG2 ile anomali tespiti"""
        fg_mask = self.mog2.apply(frame)

        # Morfolojik işlemler
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

        score = float(np.sum(fg_mask > 0)) / fg_mask.size
        is_anomaly = score > self.threshold * 0.1

        bboxes = self._find_contour_bboxes(fg_mask)

        anomaly_map_colored = cv2.applyColorMap(fg_mask, cv2.COLORMAP_JET)
        heatmap = cv2.addWeighted(frame, 0.6, anomaly_map_colored, 0.4, 0)

        return AnomalyResult(
            timestamp=timestamp,
            score=score,
            is_anomaly=is_anomaly,
            confidence=min(score * 500, 100),
            anomaly_map=heatmap,
            bounding_boxes=bboxes,
            method="mog2",
            frame_id=self.frame_id
        )

    def _find_anomaly_regions(self, anomaly_map: np.ndarray, threshold=0.5):
        """Anomali bölgelerini bul"""
        binary = (anomaly_map > threshold).astype(np.uint8) * 255
        return self._find_contour_bboxes(binary)

    def _find_contour_bboxes(self, binary_mask):
        """Konturlardan bounding box çıkar"""
        contours, _ = cv2.findContours(
            binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        bboxes = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > 200:  # küçük gürültüyü filtrele
                x, y, w, h = cv2.boundingRect(cnt)
                bboxes.append((x, y, w, h))
        return bboxes

    def _colorize_heatmap(self, anomaly_map: np.ndarray, original: np.ndarray):
        """Anomali haritasını orijinal görüntü üzerine bindirme"""
        heatmap_uint8 = (anomaly_map * 255).astype(np.uint8)
        colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Orijinal boyuta yeniden boyutlandır
        if colored.shape[:2] != original.shape[:2]:
            colored = cv2.resize(colored, (original.shape[1], original.shape[0]))

        return cv2.addWeighted(original, 0.5, colored, 0.5, 0)

    def reset_calibration(self):
        self.background_model = None
        self.std_model = None
        self.is_calibrated = False
        self.mog2 = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=40, detectShadows=False
        )


class EdgeAnomalyDetector:
    """
    Kenar tabanlı anomali tespiti.
    Yüzey çatlakları ve yapısal bozulmalar için idealdir.
    """

    def __init__(self, threshold=0.3):
        self.threshold = threshold
        self.reference_edges = None
        self.frame_id = 0

    def set_reference(self, frame: np.ndarray):
        """Referans kareyi ayarla"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        self.reference_edges = cv2.Canny(blurred, 50, 150).astype(np.float32) / 255.0

    def detect(self, frame: np.ndarray) -> AnomalyResult:
        self.frame_id += 1
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        current_edges = cv2.Canny(blurred, 50, 150).astype(np.float32) / 255.0

        if self.reference_edges is None:
            self.reference_edges = current_edges
            return AnomalyResult(
                timestamp=timestamp, score=0.0, is_anomaly=False,
                confidence=100.0, anomaly_map=frame.copy(),
                method="edge", frame_id=self.frame_id
            )

        # Kenar farkını hesapla
        h, w = min(self.reference_edges.shape[0], current_edges.shape[0]), \
               min(self.reference_edges.shape[1], current_edges.shape[1])

        ref = cv2.resize(self.reference_edges, (w, h))
        cur = cv2.resize(current_edges, (w, h))

        diff = np.abs(cur - ref)
        score = float(np.mean(diff))
        is_anomaly = score > self.threshold

        # Görselleştirme
        diff_vis = (diff * 255).astype(np.uint8)
        colored_diff = cv2.applyColorMap(diff_vis, cv2.COLORMAP_HOT)
        frame_resized = cv2.resize(frame, (w, h))
        heatmap = cv2.addWeighted(frame_resized, 0.6, colored_diff, 0.4, 0)

        bboxes = []
        binary = (diff > 0.3).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            if cv2.contourArea(cnt) > 150:
                bboxes.append(cv2.boundingRect(cnt))

        return AnomalyResult(
            timestamp=timestamp,
            score=score,
            is_anomaly=is_anomaly,
            confidence=min(score / self.threshold, 1.0) * 100 if is_anomaly else 90.0,
            anomaly_map=heatmap,
            bounding_boxes=bboxes,
            method="edge",
            frame_id=self.frame_id
        )


class AnomalyLogger:
    """Anomali sonuçlarını dosyaya kaydet"""

    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.log_file = os.path.join(
            log_dir, f"anomaly_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
        )
        self.total_frames = 0
        self.anomaly_count = 0

    def log(self, result: AnomalyResult, save_frame: Optional[np.ndarray] = None):
        """Sonucu kaydet"""
        self.total_frames += 1
        if result.is_anomaly:
            self.anomaly_count += 1

            # JSONL formatında kaydet
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")

            # Hata görüntüsünü kaydet
            if save_frame is not None:
                img_path = os.path.join(
                    self.log_dir,
                    f"anomaly_{result.frame_id}_{result.timestamp.replace(':', '-').replace(' ', '_')}.jpg"
                )
                cv2.imwrite(img_path, save_frame)

    @property
    def anomaly_rate(self):
        if self.total_frames == 0:
            return 0.0
        return (self.anomaly_count / self.total_frames) * 100

    def get_summary(self):
        return {
            "total_frames": self.total_frames,
            "anomaly_count": self.anomaly_count,
            "anomaly_rate": round(self.anomaly_rate, 2),
            "log_file": self.log_file
        }
