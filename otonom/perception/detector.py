"""Eğitilmiş YOLO modelini saran nesne tespit sınıfı."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from otonom.perception.autolabel import CLASSES


@dataclass
class Detection:
    cls: int
    name: str
    conf: float
    box: tuple[int, int, int, int]       # x1, y1, x2, y2

    @property
    def h(self) -> int:
        return self.box[3] - self.box[1]

    @property
    def cx(self) -> float:
        return (self.box[0] + self.box[2]) / 2


class Detector:
    def __init__(self, weights: str, conf: float = 0.4, imgsz: int = 800, half: bool = True):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.half = conf, imgsz, half
        self.names = self.model.names if self.model.names else dict(enumerate(CLASSES))

    def __call__(self, bgr: np.ndarray) -> list[Detection]:
        r = self.model.predict(bgr, conf=self.conf, imgsz=self.imgsz, half=self.half,
                               device=0, verbose=False)[0]
        out = []
        for (x1, y1, x2, y2), c, s in zip(r.boxes.xyxy.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int),
                                          r.boxes.conf.cpu().numpy()):
            out.append(Detection(int(c), self.names[int(c)], float(s),
                                 (int(x1), int(y1), int(x2), int(y2))))
        return out
