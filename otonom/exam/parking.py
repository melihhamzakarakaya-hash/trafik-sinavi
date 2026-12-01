"""Park sistemleri: park sensörü (bip sesiyle) ve geri görüş kamerası yardımcı çizgileri.

Park sensörü gerçek araçlardaki gibi ön ve arka tamponda 4'er bölge ölçer.
Engel = yakındaki araçlar, yayalar ve park etmiş araçlar (sınır kutuları).
"""
from __future__ import annotations

import math

import carla
import numpy as np

ZONES = 4                       # tampon başına bölge (sol -> sağ)
RANGE = 2.0                     # m: bu mesafenin ötesi "temiz"


def _rect_pts(tf: carla.Transform, bb: carla.BoundingBox, n=6):
    """Sınır kutusunun zemindeki dış çevresinden örnek noktalar (dünya)."""
    e, c = bb.extent, bb.location
    pts = []
    for i in range(n + 1):
        t = -1 + 2 * i / n
        for (x, y) in ((t, 1), (t, -1), (1, t), (-1, t)):
            pts.append(tf.transform(carla.Location(c.x + x * e.x, c.y + y * e.y, 0)))
    return pts


class ParkSensors:
    def __init__(self, world: carla.World, vehicle: carla.Vehicle):
        self.world, self.vehicle = world, vehicle
        self.front = [RANGE] * ZONES
        self.rear = [RANGE] * ZONES
        self.active = False
        self._t = 0
        self._cache = []

    def update(self, speed_kmh: float, reverse: bool) -> None:
        self.active = reverse or speed_kmh < 12
        self.front = [RANGE] * ZONES
        self.rear = [RANGE] * ZONES
        if not self.active:
            return
        tf = self.vehicle.get_transform()
        me = self.vehicle.bounding_box
        L, W = me.extent.x, me.extent.y
        if self._t % 10 == 0:                         # aday listesini seyrek yenile
            loc = tf.location
            acts = self.world.get_actors()
            self._cache = [a for a in list(acts.filter("vehicle.*")) + list(acts.filter("walker.*"))
                           if a.id != self.vehicle.id and a.get_location().distance(loc) < 15]
        self._t += 1
        inv = np.array(tf.get_inverse_matrix())
        for a in self._cache:
            try:
                pts = _rect_pts(a.get_transform(), a.bounding_box)
            except RuntimeError:
                continue
            P = np.array([(p.x, p.y, p.z, 1.0) for p in pts]) @ inv.T
            for x, y in P[:, :2]:
                x -= me.location.x
                if abs(y) > W + RANGE * 0.8:
                    continue
                zone = int(np.clip((y + W) / (2 * W) * ZONES, 0, ZONES - 1))
                if x > L:
                    d = math.hypot(x - L, max(0.0, abs(y) - W))
                    if d < self.front[zone]:
                        self.front[zone] = d
                elif x < -L:
                    d = math.hypot(-L - x, max(0.0, abs(y) - W))
                    if d < self.rear[zone]:
                        self.rear[zone] = d

    def nearest(self) -> float:
        return min(self.front + self.rear)


class Beeper:
    """Mesafeye göre hızlanan bip; 0.3 m altında sürekli ton."""

    def __init__(self):
        self.ok = False
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1)
            sr = 22050
            t = np.arange(int(sr * 0.07)) / sr
            env = np.minimum(1, np.minimum(t / 0.005, (0.07 - t) / 0.01))
            beep = (np.sin(2 * math.pi * 2200 * t) * env * 9000).astype(np.int16)
            t2 = np.arange(int(sr * 0.25)) / sr
            cont = (np.sin(2 * math.pi * 2200 * t2) * 7000).astype(np.int16)
            self.s_beep = pygame.sndarray.make_sound(beep)
            self.s_cont = pygame.sndarray.make_sound(cont)
            self.ok = True
        except Exception:
            pass
        self._next = 0.0

    def step(self, t: float, dist: float, active: bool) -> None:
        if not self.ok or not active or dist >= 1.6:
            return
        if t < self._next:
            return
        if dist < 0.3:
            self.s_cont.play()
            self._next = t + 0.22
        else:
            self.s_beep.play()
            self._next = t + 0.1 + (dist - 0.3) * 0.45


def guide_lines(img: np.ndarray, steer: float, fov: float, cam_h: float, pitch_deg: float,
                wheelbase: float = 2.9, half_w: float = 1.0, max_steer_deg: float = 35.0):
    """Geri görüş kamerasına direksiyon açısına göre kıvrılan yardımcı çizgiler çizer."""
    import cv2
    H, W = img.shape[:2]
    f = W / (2 * math.tan(math.radians(fov) / 2))
    p = math.radians(-pitch_deg)              # aşağı bakış
    delta = math.radians(steer * max_steer_deg)
    # geri giderken arka akslar etrafında yay: eğrilik = tan(delta)/wheelbase (yön ters)
    k = -math.tan(delta) / wheelbase
    layer = img.copy()

    def proj(x, y):
        # kamera koordinatı: x ileri (aracın arkasına doğru), y sağ (kamerada), z yukarı
        z = -cam_h
        xc = x * math.cos(p) - z * math.sin(p)
        zc = x * math.sin(p) + z * math.cos(p)
        if xc < 0.3:
            return None
        return (int(W / 2 + f * y / xc), int(H / 2 - f * zc / xc))

    for side in (-1, 1):
        prev = None
        for i in range(0, 41):
            s = 0.25 + i * 0.075                  # 0.25 .. 3.25 m
            if abs(k) < 1e-4:
                cx, cy = s, 0.0
                hx, hy = 0.0, 1.0
            else:
                cx, cy = math.sin(k * s) / k, (1 - math.cos(k * s)) / k
                hx, hy = -math.sin(k * s), math.cos(k * s)
            pt = proj(cx + hx * side * half_w, cy + hy * side * half_w)
            if pt and prev:
                col = (60, 60, 235) if s < 1.0 else ((40, 210, 250) if s < 2.0 else (90, 210, 90))
                cv2.line(layer, prev, pt, col, 4, cv2.LINE_AA)
            prev = pt
    for s, col in ((1.0, (60, 60, 235)), (2.0, (40, 210, 250))):
        a = proj(s, -half_w)
        b = proj(s, half_w)
        if a and b:
            cv2.line(layer, a, b, col, 3, cv2.LINE_AA)
    return cv2.addWeighted(layer, 0.85, img, 0.15, 0)
