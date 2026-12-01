"""Artırılmış gerçeklik katmanı: şerit çizgilerini ve sınav rotasını kamera görüntüsüne çizer.

OSM'den üretilen haritalarda CARLA yola şerit çizgisi ve doku koymuyor; yol
beyaz zeminde kayboluyor. Haritadaki şerit sınırlarını (3B) kamera modeliyle
görüntüye izdüşürüp çiziyoruz. Aynı yöntemle sınav rotası da yere çizilir.

İzdüşüm (iğne deliği kamera modeli), kamera koordinatında x ileri, y sağ, z yukarı:
    u = cx + f * y / x
    v = cy - f * z / x        f = genişlik / (2 * tan(fov / 2))
"""
from __future__ import annotations

import math

import carla
import cv2
import numpy as np

SOLID = {carla.LaneMarkingType.Solid, carla.LaneMarkingType.SolidSolid,
         carla.LaneMarkingType.SolidBroken, carla.LaneMarkingType.BrokenSolid}


class RoadOverlay:
    def __init__(self, world_map: carla.Map, width: int, height: int, fov: float,
                 step: float = 2.0, max_dist: float = 70.0):
        self.w, self.h = width, height
        self.f = width / (2 * math.tan(math.radians(fov) / 2))
        self.max_dist = max_dist
        pts, seg, solid = [], [], []          # her nokta: (x, y, z), çizgi kimliği
        sid = 0
        for a, _ in world_map.get_topology():
            if a.is_junction:                  # kavşak içi bağlantılar kalabalık yapar
                continue
            wps = [a] + a.next_until_lane_end(step)
            if len(wps) < 2:
                continue
            for side in (-1, 1):
                line_solid = None
                for wp in wps:
                    tf = wp.transform
                    r = tf.get_right_vector()
                    off = side * wp.lane_width / 2
                    l = tf.location
                    pts.append((l.x + r.x * off, l.y + r.y * off, l.z + 0.05))
                    seg.append(sid)
                    mark = wp.right_lane_marking if side > 0 else wp.left_lane_marking
                    if line_solid is None:
                        line_solid = (mark is None or mark.type in SOLID
                                      or mark.type == carla.LaneMarkingType.NONE)
                solid.append(bool(line_solid))
                sid += 1
        self.pts = np.array(pts, np.float64)
        self.seg = np.array(seg, np.int32)
        self.solid = np.array(solid, bool)

    def _project(self, cam_tf: carla.Transform, P: np.ndarray):
        """Dünya noktaları (N,3) -> piksel (N,2), derinlik (N,)"""
        M = np.array(cam_tf.get_inverse_matrix())             # dünya -> kamera
        H = np.c_[P, np.ones(len(P))] @ M.T
        x, y, z = H[:, 0], H[:, 1], H[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.w / 2 + self.f * y / x
            v = self.h / 2 - self.f * z / x
        return np.c_[u, v], x

    def draw_lanes(self, img: np.ndarray, cam_tf: carla.Transform) -> np.ndarray:
        loc = cam_tf.location
        near = (np.abs(self.pts[:, 0] - loc.x) < self.max_dist) & \
               (np.abs(self.pts[:, 1] - loc.y) < self.max_dist)
        idx = np.nonzero(near)[0]
        if len(idx) < 2:
            return img
        uv, depth = self._project(cam_tf, self.pts[idx])
        ok = depth > 1.0
        seg = self.seg[idx]
        layer = img.copy()
        start = 0
        for i in range(1, len(idx) + 1):
            if i == len(idx) or seg[i] != seg[start] or not ok[i] or idx[i] != idx[i - 1] + 1:
                run = uv[start:i][ok[start:i]]
                if len(run) >= 2:
                    poly = run.astype(np.int32)
                    solid = self.solid[seg[start]]
                    thick = 3 if solid else 2
                    color = (255, 255, 255) if solid else (210, 210, 210)
                    if solid:
                        cv2.polylines(layer, [poly], False, color, thick, cv2.LINE_AA)
                    else:
                        for a, b in zip(poly[::2], poly[1::2]):     # kesik çizgi
                            cv2.line(layer, tuple(a), tuple(b), color, thick, cv2.LINE_AA)
                start = i
        return layer

    def draw_route(self, img: np.ndarray, cam_tf: carla.Transform,
                   route_pts: list[carla.Location], start_idx: int, ahead: int = 60) -> np.ndarray:
        """Sınav rotasını yerde yarı saydam turuncu şerit olarak çizer."""
        pts = route_pts[start_idx:start_idx + ahead]
        if len(pts) < 2:
            return img
        P = np.array([(p.x, p.y, p.z + 0.08) for p in pts])
        uv, depth = self._project(cam_tf, P)
        ok = depth > 1.5
        poly = uv[ok].astype(np.int32)
        if len(poly) < 2:
            return img
        layer = img.copy()
        cv2.polylines(layer, [poly], False, (40, 150, 255), 10, cv2.LINE_AA)
        return cv2.addWeighted(layer, 0.45, img, 0.55, 0)

    def draw_ground_poly(self, img: np.ndarray, cam_tf: carla.Transform, pts: list[carla.Location],
                         color, thickness: int = 3, closed: bool = True, fill_alpha: float = 0.0,
                         lift: float = 0.04) -> np.ndarray:
        """Yerdeki çokgeni (park yeri, durma çizgisi) görüntüye çizer; kameranın arkası kırpılır."""
        dense = []
        seq = pts + ([pts[0]] if closed else [])
        for a, b in zip(seq, seq[1:]):
            n = max(2, int(a.distance(b) / 0.5))
            for i in range(n):
                t = i / n
                dense.append((a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t + lift))
        if not closed:
            dense.append((seq[-1].x, seq[-1].y, seq[-1].z + lift))
        P = np.array(dense)
        uv, depth = self._project(cam_tf, P)
        ok = depth > 0.8
        if ok.sum() < 2:
            return img
        layer = img.copy()
        runs, cur = [], []
        for p, o in zip(uv, ok):
            if o:
                cur.append(p)
            elif cur:
                runs.append(cur)
                cur = []
        if cur:
            runs.append(cur)
        if fill_alpha > 0 and ok.all():
            fl = img.copy()
            cv2.fillPoly(fl, [uv.astype(np.int32)], color, cv2.LINE_AA)
            img = cv2.addWeighted(fl, fill_alpha, img, 1 - fill_alpha, 0)
            layer = img.copy()
        for r in runs:
            if len(r) >= 2:
                cv2.polylines(layer, [np.array(r, np.int32)], False, color, thickness, cv2.LINE_AA)
        return cv2.addWeighted(layer, 0.9, img, 0.1, 0)
