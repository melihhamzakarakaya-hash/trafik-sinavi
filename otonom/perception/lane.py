"""Klasik görüntü işleme ile şerit tespiti (derin öğrenme yok).

Adımlar:
 1. Renk maskesi: beyaz ve sarı çizgileri HLS uzayında ayıkla
 2. Canny kenar tespiti
 3. İlgi bölgesi (ROI): sadece yolun olduğu yamuk alan
 4. Olasılıksal Hough dönüşümü ile doğru parçaları
 5. Eğime göre sol/sağ ayır, ortalama al, zamanla yumuşat
 6. Şerit merkezine göre aracın yanal sapmasını hesapla

Bu yöntem düz yollarda iyi çalışır; virajda ve gölgede zorlanır. Sonraki
aşamada bunu bir segmentasyon modeliyle karşılaştıracağız.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LaneResult:
    left: tuple[int, int, int, int] | None      # (x1, y1, x2, y2)
    right: tuple[int, int, int, int] | None
    offset: float | None                         # -1..1, + : araç şerit merkezinin sağında
    debug_edges: np.ndarray


class LaneDetector:
    def __init__(self, width: int, height: int, smooth: float = 0.8):
        self.w, self.h = width, height
        self.smooth = smooth
        self._left = None
        self._right = None
        # Yamuk ROI: alt kenar tüm genişlik, üst kenar ufka yakın dar şerit
        self.roi = np.array([[
            (int(0.02 * width), height),
            (int(0.42 * width), int(0.58 * height)),
            (int(0.58 * width), int(0.58 * height)),
            (int(0.98 * width), height),
        ]], dtype=np.int32)
        self.y_bottom = height
        self.y_top = int(0.62 * height)

    def _color_mask(self, bgr: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
        white = cv2.inRange(hls, (0, 190, 0), (180, 255, 255))
        yellow = cv2.inRange(hls, (15, 80, 90), (35, 220, 255))
        return cv2.bitwise_or(white, yellow)

    def detect(self, bgr: np.ndarray) -> LaneResult:
        mask = self._color_mask(bgr)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.bitwise_and(gray, gray, mask=mask)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)

        roi_mask = np.zeros_like(edges)
        cv2.fillPoly(roi_mask, self.roi, 255)
        edges = cv2.bitwise_and(edges, roi_mask)

        lines = cv2.HoughLinesP(edges, rho=2, theta=np.pi / 180, threshold=30,
                                minLineLength=25, maxLineGap=60)

        left_fits, right_fits = [], []
        if lines is not None:
            for x1, y1, x2, y2 in lines[:, 0]:
                if x2 == x1:
                    continue
                slope = (y2 - y1) / (x2 - x1)
                if abs(slope) < 0.4:                  # yataya yakın çizgileri at
                    continue
                intercept = y1 - slope * x1
                cx = (x1 + x2) / 2
                if slope < 0 and cx < self.w * 0.55:
                    left_fits.append((slope, intercept))
                elif slope > 0 and cx > self.w * 0.45:
                    right_fits.append((slope, intercept))

        self._left = self._blend(self._left, left_fits)
        self._right = self._blend(self._right, right_fits)
        left = self._to_segment(self._left)
        right = self._to_segment(self._right)

        offset = None
        if left and right:
            lane_center = (left[0] + right[0]) / 2
            lane_width = right[0] - left[0]
            if lane_width > 0:
                offset = (self.w / 2 - lane_center) / (lane_width / 2)
        return LaneResult(left, right, offset, edges)

    def _blend(self, prev, fits):
        if not fits:
            return prev                              # bu karede yoksa öncekini koru
        cur = np.mean(fits, axis=0)
        if prev is None:
            return cur
        return self.smooth * prev + (1 - self.smooth) * cur

    def _to_segment(self, fit):
        if fit is None:
            return None
        slope, intercept = fit
        if abs(slope) < 1e-3:
            return None
        x1 = int((self.y_bottom - intercept) / slope)
        x2 = int((self.y_top - intercept) / slope)
        return x1, self.y_bottom, x2, self.y_top

    def draw(self, bgr: np.ndarray, res: LaneResult) -> np.ndarray:
        out = bgr.copy()
        overlay = np.zeros_like(bgr)
        if res.left and res.right:
            l, r = res.left, res.right
            poly = np.array([[(l[0], l[1]), (l[2], l[3]), (r[2], r[3]), (r[0], r[1])]],
                            dtype=np.int32)
            cv2.fillPoly(overlay, poly, (0, 160, 0))
        for seg, color in ((res.left, (255, 80, 0)), (res.right, (0, 80, 255))):
            if seg:
                cv2.line(overlay, seg[:2], seg[2:], color, 8)
        out = cv2.addWeighted(out, 1.0, overlay, 0.5, 0)
        cv2.polylines(out, self.roi, True, (0, 255, 255), 1)
        return out
