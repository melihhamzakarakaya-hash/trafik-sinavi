"""Kamera görüntüsü üzerine bilgi paneli çizer."""
from __future__ import annotations

import cv2
import numpy as np


def draw_hud(img: np.ndarray, lines: list[str]) -> np.ndarray:
    pad, lh = 10, 24
    h = pad * 2 + lh * len(lines)
    w = 300
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, text in enumerate(lines):
        cv2.putText(img, text, (pad, pad + lh * (i + 1) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def steer_bar(img: np.ndarray, steer: float) -> np.ndarray:
    """Altta direksiyon göstergesi (-1 sol, +1 sağ)."""
    h, w = img.shape[:2]
    cx, y, half = w // 2, h - 20, 150
    cv2.line(img, (cx - half, y), (cx + half, y), (200, 200, 200), 2)
    cv2.line(img, (cx, y - 8), (cx, y + 8), (200, 200, 200), 1)
    px = int(cx + steer * half)
    cv2.circle(img, (px, y), 8, (0, 200, 255), -1)
    return img
