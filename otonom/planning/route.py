"""Yol haritasından (OpenDRIVE) waypoint tabanlı rota üretimi.

Araç önündeki şerit merkez noktalarını bir tampon (buffer) içinde tutar.
Kavşaklarda rastgele bir yön seçer; ileride bunu hedefe yönelik planlamayla
(A*) değiştireceğiz.
"""
from __future__ import annotations

import math
import random
from collections import deque

import carla


class LaneRoute:
    def __init__(self, world_map: carla.Map, vehicle: carla.Vehicle,
                 spacing: float = 2.0, horizon: int = 40):
        self.map = world_map
        self.vehicle = vehicle
        self.spacing = spacing          # waypoint aralığı (m)
        self.horizon = horizon          # tamponda tutulacak waypoint sayısı
        self.buffer: deque[carla.Waypoint] = deque()
        start = self.map.get_waypoint(vehicle.get_location(), project_to_road=True,
                                      lane_type=carla.LaneType.Driving)
        self.buffer.append(start)
        self._fill()

    def _fill(self) -> None:
        while len(self.buffer) < self.horizon:
            nxt = self.buffer[-1].next(self.spacing)
            if not nxt:
                break
            self.buffer.append(random.choice(nxt))

    def update(self) -> None:
        """Aracın geride bıraktığı waypoint'leri atar, tamponu doldurur."""
        tf = self.vehicle.get_transform()
        while len(self.buffer) > 2:
            local_x, _ = to_vehicle_frame(tf, self.buffer[0].transform.location)
            if local_x < 1.0:           # aracın arkasında / çok yakınında
                self.buffer.popleft()
            else:
                break
        self._fill()

    def lookahead_point(self, distance: float) -> carla.Location:
        """Araçtan en az `distance` metre uzaktaki ilk waypoint."""
        loc = self.vehicle.get_location()
        for wp in self.buffer:
            if wp.transform.location.distance(loc) >= distance:
                return wp.transform.location
        return self.buffer[-1].transform.location

    def upcoming_curvature(self, n: int = 15) -> float:
        """Önümüzdeki n waypoint boyunca toplam yön değişimi (radyan). Hız planı için."""
        pts = list(self.buffer)[:n]
        total = 0.0
        for a, b in zip(pts, pts[1:]):
            d = b.transform.rotation.yaw - a.transform.rotation.yaw
            d = (d + 180) % 360 - 180
            total += abs(math.radians(d))
        return total

    def distance_to_junction(self) -> float | None:
        """Rota üzerinde bir sonraki kavşağın girişine kalan mesafe (m).

        Kavşağın içindeysek ya da tamponda kavşak yoksa None döner.
        """
        loc = self.vehicle.get_location()
        if self.map.get_waypoint(loc).is_junction:
            return None
        prev = loc
        dist = 0.0
        for wp in self.buffer:
            p = wp.transform.location
            dist += p.distance(prev)
            prev = p
            if wp.is_junction:
                return dist
        return None

    def draw(self, world: carla.World, life: float = 0.1) -> None:
        """Rotayı simülatörde görselleştirir (hata ayıklama)."""
        for wp in list(self.buffer)[::2]:
            world.debug.draw_point(wp.transform.location + carla.Location(z=0.3),
                                   size=0.06, color=carla.Color(0, 255, 0), life_time=life)


def to_vehicle_frame(tf: carla.Transform, p: carla.Location) -> tuple[float, float]:
    """Dünya koordinatındaki noktayı araç koordinatına çevirir.

    CARLA (Unreal) sol-el koordinat sistemi: x ileri, y sağ.
    Dönen (x, y): x>0 aracın önünde, y>0 aracın sağında.
    """
    yaw = math.radians(tf.rotation.yaw)
    dx = p.x - tf.location.x
    dy = p.y - tf.location.y
    return (math.cos(yaw) * dx + math.sin(yaw) * dy,
            -math.sin(yaw) * dx + math.cos(yaw) * dy)
