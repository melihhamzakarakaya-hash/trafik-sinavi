"""Kuşbakışı harita: ekrandaki mini harita ve sınav sonu karnesinin haritası."""
from __future__ import annotations

import carla
import cv2
import numpy as np

BG = (28, 30, 34)
ROAD = (88, 90, 96)
JUNCTION = (104, 106, 112)
ROUTE = (40, 150, 255)          # BGR: turuncu
PATH = (90, 220, 90)
BAD = (60, 60, 235)
BUILDING = (58, 66, 78)


class MapView:
    def __init__(self, world_map: carla.Map, ppm: float = 2.0, margin: float = 30.0):
        self.ppm = ppm
        lanes = []
        for a, _ in world_map.get_topology():
            pts = [a] + a.next_until_lane_end(2.0)
            lanes.append(([(w.transform.location.x, w.transform.location.y) for w in pts],
                          a.lane_width, a.is_junction))
        xs = [p[0] for l, _, _ in lanes for p in l]
        ys = [p[1] for l, _, _ in lanes for p in l]
        self.min_x, self.min_y = min(xs) - margin, min(ys) - margin
        w = int((max(xs) + margin - self.min_x) * ppm)
        h = int((max(ys) + margin - self.min_y) * ppm)
        self.base = np.full((h, w, 3), BG, np.uint8)
        for pts, width, junc in lanes:
            if len(pts) < 2:
                continue
            arr = np.array([self.w2p(x, y) for x, y in pts], np.int32)
            cv2.polylines(self.base, [arr], False, JUNCTION if junc else ROAD,
                          max(1, int(width * ppm)), cv2.LINE_AA)
        self.layer = self.base.copy()       # rota ve ihlaller bunun üstüne çizilir

    def add_buildings(self, boxes) -> None:
        """Bina dikdörtgenlerini yolların altına çizer (terrain.building_boxes çıktısı)."""
        import math
        mask = np.zeros(self.base.shape[:2], np.uint8)
        for b in boxes:
            (cx, cy), w, d = b["center"], b["w"], b["d"]
            yaw = math.radians(b["cubes"][0][4]) if b["cubes"] else 0.0
            c, s = math.cos(yaw), math.sin(yaw)
            corners = [self.w2p(cx + u * c - v * s, cy + u * s + v * c)
                       for u, v in ((-w / 2, -d / 2), (w / 2, -d / 2), (w / 2, d / 2), (-w / 2, d / 2))]
            cv2.fillPoly(mask, [np.array(corners, np.int32)], 255)
        bg = np.all(self.base == BG, axis=2) & (mask > 0)
        self.base[bg] = BUILDING
        self.layer = self.base.copy()

    def w2p(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.min_x) * self.ppm), int((y - self.min_y) * self.ppm)

    # ------------------------------------------------------------ katman
    def set_route(self, points: list[carla.Location], checkpoints=()) -> None:
        self.layer = self.base.copy()
        arr = np.array([self.w2p(p.x, p.y) for p in points], np.int32)
        cv2.polylines(self.layer, [arr], False, ROUTE, max(2, int(1.2 * self.ppm)), cv2.LINE_AA)
        for i, cp in enumerate(checkpoints):
            l = cp.transform.location
            col = (80, 200, 80) if i == 0 else (255, 255, 255) if i == len(checkpoints) - 1 else (0, 220, 255)
            cv2.circle(self.layer, self.w2p(l.x, l.y), int(3 * self.ppm), col, -1, cv2.LINE_AA)

    def mark(self, x: float, y: float) -> None:
        p = self.w2p(x, y)
        r = int(2.5 * self.ppm)
        cv2.circle(self.layer, p, r, BAD, -1, cv2.LINE_AA)
        cv2.circle(self.layer, p, r, (255, 255, 255), 1, cv2.LINE_AA)

    # ------------------------------------------------------------ mini harita
    def inset(self, tf: carla.Transform, size: int = 260, view_m: float = 140.0) -> np.ndarray:
        """Araç merkezde, gidiş yönü yukarıda olacak şekilde döndürülmüş kesit."""
        cx, cy = self.w2p(tf.location.x, tf.location.y)
        scale = size / (view_m * self.ppm)
        M = cv2.getRotationMatrix2D((cx, cy), tf.rotation.yaw + 90, scale)
        M[0, 2] += size / 2 - cx
        M[1, 2] += size * 0.62 - cy
        out = cv2.warpAffine(self.layer, M, (size, size), flags=cv2.INTER_LINEAR,
                             borderValue=BG)
        c = (size // 2, int(size * 0.62))
        tri = np.array([(c[0], c[1] - 9), (c[0] - 6, c[1] + 6), (c[0] + 6, c[1] + 6)], np.int32)
        cv2.fillPoly(out, [tri], (255, 255, 255), cv2.LINE_AA)
        cv2.rectangle(out, (0, 0), (size - 1, size - 1), (200, 200, 200), 1)
        return out

    # ------------------------------------------------------------ karne
    def report_map(self, route: list[carla.Location], path: list[tuple[float, float]],
                   violations, max_side: int = 760) -> np.ndarray:
        """Güzergâhı kapsayan bölgeyi kırpar, büyütür; rota/iz/ihlalleri büyütülmüş
        ölçekte çizer (geniş haritalarda çizgiler kaybolmasın)."""
        pts = [self.w2p(p.x, p.y) for p in route] + [self.w2p(x, y) for x, y in path]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        pad = int(40 * self.ppm)
        x0, x1 = max(0, min(xs) - pad), min(self.base.shape[1], max(xs) + pad)
        y0, y1 = max(0, min(ys) - pad), min(self.base.shape[0], max(ys) + pad)
        crop = self.base[y0:y1, x0:x1]
        k = max_side / max(crop.shape[:2])
        img = cv2.resize(crop, None, fx=k, fy=k,
                         interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)

        def q(x, y):
            px, py = self.w2p(x, y)
            return int((px - x0) * k), int((py - y0) * k)

        cv2.polylines(img, [np.array([q(p.x, p.y) for p in route], np.int32)], False,
                      ROUTE, 6, cv2.LINE_AA)
        if len(path) > 1:
            cv2.polylines(img, [np.array([q(x, y) for x, y in path], np.int32)], False,
                          PATH, 3, cv2.LINE_AA)
        if route:
            cv2.circle(img, q(route[0].x, route[0].y), 9, (80, 200, 80), -1, cv2.LINE_AA)
            cv2.circle(img, q(route[-1].x, route[-1].y), 9, (255, 255, 255), -1, cv2.LINE_AA)
        for i, v in enumerate(violations, 1):
            c = q(v.x, v.y)
            cv2.circle(img, c, 11, BAD, -1, cv2.LINE_AA)
            cv2.circle(img, c, 11, (255, 255, 255), 1, cv2.LINE_AA)
            t = str(i)
            (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.putText(img, t, (c[0] - tw // 2, c[1] + th // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
        return img
