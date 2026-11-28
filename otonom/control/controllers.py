"""Araç kontrolcüleri: boylamsal (hız) PID ve yanal (direksiyon) Pure Pursuit."""
from __future__ import annotations

import math

import carla

from otonom.planning.route import to_vehicle_frame


class PID:
    def __init__(self, kp: float, ki: float, kd: float, dt: float,
                 i_limit: float = 1.0):
        self.kp, self.ki, self.kd, self.dt = kp, ki, kd, dt
        self.i_limit = i_limit
        self._i = 0.0
        self._prev = None

    def reset(self) -> None:
        self._i, self._prev = 0.0, None

    def step(self, error: float) -> float:
        self._i = max(-self.i_limit, min(self.i_limit, self._i + error * self.dt))
        d = 0.0 if self._prev is None else (error - self._prev) / self.dt
        self._prev = error
        return self.kp * error + self.ki * self._i + self.kd * d


class SpeedController:
    """Hedef hız (m/s) -> gaz / fren."""

    def __init__(self, dt: float):
        self.pid = PID(kp=0.5, ki=0.08, kd=0.02, dt=dt, i_limit=5.0)

    def step(self, target: float, current: float) -> tuple[float, float]:
        if target < 0.1 and current < 0.5:          # tam dur
            self.pid.reset()
            return 0.0, 1.0
        u = self.pid.step(target - current)
        if u >= 0:
            return min(u, 0.85), 0.0
        return 0.0, min(-u, 1.0)


class PurePursuit:
    """Geometrik yol takip kontrolcüsü.

    Önde, Ld metre ileride bir hedef nokta seçilir; aracın o noktaya bir
    çember yayıyla ulaşması için gereken direksiyon açısı:
        delta = atan(2 * L * sin(alpha) / Ld)
    L: dingil mesafesi, alpha: araç yönü ile hedef arasındaki açı.
    """

    def __init__(self, vehicle: carla.Vehicle, k: float = 0.6,
                 min_ld: float = 4.0, max_ld: float = 20.0):
        self.vehicle = vehicle
        self.k, self.min_ld, self.max_ld = k, min_ld, max_ld
        phys = vehicle.get_physics_control()
        front = (phys.wheels[0].position + phys.wheels[1].position) / 2
        rear = (phys.wheels[2].position + phys.wheels[3].position) / 2
        self.wheelbase = front.distance(rear) / 100.0          # cm -> m
        self.max_steer = math.radians(phys.wheels[0].max_steer_angle)

    def lookahead(self, speed: float) -> float:
        return max(self.min_ld, min(self.max_ld, self.k * speed + self.min_ld))

    def step(self, target: carla.Location) -> float:
        """Hedef noktaya göre CARLA direksiyon komutu [-1, 1] döndürür."""
        x, y = to_vehicle_frame(self.vehicle.get_transform(), target)
        ld = math.hypot(x, y)
        if ld < 1e-3:
            return 0.0
        alpha = math.atan2(y, x)
        delta = math.atan2(2.0 * self.wheelbase * math.sin(alpha), ld)
        return max(-1.0, min(1.0, delta / self.max_steer))
