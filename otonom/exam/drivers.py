"""Sınava girecek sürücüler: klavyeyle insan sürücü ve otonom sürücü."""
from __future__ import annotations

import math

import carla

from otonom.control.controllers import PurePursuit, SpeedController
from otonom.exam.course import Course, RoadOption
from otonom.planning.route import to_vehicle_frame

LIGHT_MASK = ~(int(carla.VehicleLightState.LeftBlinker) | int(carla.VehicleLightState.RightBlinker))


def set_blinker(vehicle: carla.Vehicle, direction: int) -> None:
    """-1 sol, +1 sağ, 0 kapalı (diğer farlar korunur)."""
    state = int(vehicle.get_light_state()) & LIGHT_MASK
    if direction < 0:
        state |= int(carla.VehicleLightState.LeftBlinker)
    elif direction > 0:
        state |= int(carla.VehicleLightState.RightBlinker)
    vehicle.set_light_state(carla.VehicleLightState(state))


class KeyboardDriver:
    """W/↑ gaz · S/↓ fren · A/D ya da ←/→ direksiyon · Space el freni
    Z sol sinyal · C sağ sinyal · X sinyali kapat · R geri vites"""

    name = "Sen (klavye)"

    def __init__(self, vehicle: carla.Vehicle):
        self.vehicle = vehicle
        self.steer = 0.0
        self.reverse = False
        self.blinker = 0

    def on_key(self, key: int) -> None:
        import pygame
        if key == pygame.K_z:
            self.blinker = 0 if self.blinker == -1 else -1
        elif key == pygame.K_c:
            self.blinker = 0 if self.blinker == 1 else 1
        elif key == pygame.K_x:
            self.blinker = 0
        elif key == pygame.K_r:
            self.reverse = not self.reverse
        else:
            return
        set_blinker(self.vehicle, self.blinker)

    def step(self, dt: float) -> carla.VehicleControl:
        import pygame
        k = pygame.key.get_pressed()
        throttle = 0.7 if (k[pygame.K_w] or k[pygame.K_UP]) else 0.0
        brake = 1.0 if (k[pygame.K_s] or k[pygame.K_DOWN]) else 0.0
        left = k[pygame.K_a] or k[pygame.K_LEFT]
        right = k[pygame.K_d] or k[pygame.K_RIGHT]
        rate = 1.6 * dt
        if left and not right:
            self.steer = max(-0.7, min(self.steer, 0.0) - rate)
        elif right and not left:
            self.steer = min(0.7, max(self.steer, 0.0) + rate)
        else:
            self.steer *= 0.6                         # bırakınca direksiyon toplanır
        return carla.VehicleControl(throttle=throttle, brake=brake, steer=self.steer,
                                    hand_brake=bool(k[pygame.K_SPACE]), reverse=self.reverse)


class AutoDriver:
    """Sınav güzergâhını kendi kontrolcülerimizle süren otonom sürücü.

    Işık ve levha bilgisini simülatörden alır (kamera tabanlı sürüş ayrı adım).
    Kurallara uyar: hız limiti, kırmızıda dur, dur levhasında tam dur, dönüşte
    sinyal, öndeki araç/yaya için fren, hedefte dur.
    """

    name = "Otonom sürücü"

    def __init__(self, world: carla.World, vehicle: carla.Vehicle, course: Course,
                 referee, dt: float, v_max_kmh: float = 50.0):
        self.world = world
        self.vehicle = vehicle
        self.course = course
        self.referee = referee
        self.dt = dt
        self.v_max = v_max_kmh / 3.6
        self.lat = PurePursuit(vehicle, k=0.45, min_ld=3.0, max_ld=15.0)
        self.lon = SpeedController(dt)
        self.blinker = 0
        self.stop_timer = 0.0
        self.stop_done_for: int | None = None
        self.state = "SEYIR"

    def on_key(self, key: int) -> None:
        pass

    def _obstacle_distance(self) -> float:
        """Önümüzdeki şeritte en yakın araç/yaya mesafesi (yaklaşık, simülatör bilgisi)."""
        tf = self.vehicle.get_transform()
        best = float("inf")
        for a in self.world.get_actors().filter("*"):
            if a.id == self.vehicle.id or not (a.type_id.startswith("vehicle")
                                                or a.type_id.startswith("walker")):
                continue
            x, y = to_vehicle_frame(tf, a.get_location())
            if not (0 < x < 35):
                continue
            # rotanın o mesafedeki noktasına göre yanal sapma
            p = self.course.point_ahead(x)
            ax = a.get_location()
            if math.hypot(ax.x - p.x, ax.y - p.y) < (2.2 if a.type_id.startswith("vehicle") else 2.8):
                best = min(best, x - 2.5)
        return best

    def _light_stop_distance(self) -> float | None:
        """Kırmızı/sarı ışıkta durma çizgisine kalan mesafe."""
        tf = self.vehicle.get_transform()
        fwd = tf.get_forward_vector()
        best = None
        for tl, wp in self.referee._stop_lines:
            if tl.get_state() == carla.TrafficLightState.Green:
                continue
            wl = wp.transform.location
            d = wl.distance(tf.location)
            if d > 45:
                continue
            wf = wp.transform.get_forward_vector()
            if fwd.x * wf.x + fwd.y * wf.y < 0.7:
                continue
            ahead = (wl.x - tf.location.x) * wf.x + (wl.y - tf.location.y) * wf.y
            lateral = abs(-(tf.location.x - wl.x) * wf.y + (tf.location.y - wl.y) * wf.x)
            if ahead > 0.5 and lateral < wp.lane_width * 0.6:
                if tl.get_state() == carla.TrafficLightState.Yellow and ahead < 8:
                    continue                      # sarıda çizgiye çok yakınsa geç
                best = ahead if best is None else min(best, ahead)
        return best

    def _stop_sign(self, speed: float) -> float | None:
        """Dur levhası bölgesindeysek tam dur, 2 sn bekle; hedef hız döndürür."""
        loc = self.vehicle.get_location()
        for s in self.referee.stop_signs:
            if s.trigger_volume.contains(loc, s.get_transform()):
                if self.stop_done_for == s.id:
                    return None
                if speed < 0.2:
                    self.stop_timer += self.dt
                    if self.stop_timer > 2.0:
                        self.stop_done_for, self.stop_timer = s.id, 0.0
                        return None
                return 0.0
        self.stop_timer = 0.0
        return None

    def step(self, dt: float) -> carla.VehicleControl:
        v = self.vehicle.get_velocity()
        speed = math.hypot(v.x, v.y)
        c = self.course

        # sinyal: 35 m içinde dönüş ya da şerit değişimi varsa
        opts = c.options_ahead(35.0)
        want = 0
        if RoadOption.LEFT in opts or RoadOption.CHANGELANELEFT in opts:
            want = -1
        elif RoadOption.RIGHT in opts or RoadOption.CHANGELANERIGHT in opts:
            want = 1
        if want != self.blinker:
            self.blinker = want
            set_blinker(self.vehicle, want)

        # hedef hız: limit, viraj, ışık, levha, engel, hedef
        limit = self.referee.speed_limit() / 3.6 - 0.5
        v_ref = min(self.v_max, limit) * max(0.25, 1.0 - 0.45 * c.curvature_ahead(25.0))
        if want and c.next_instruction()[1] < 25:
            v_ref = min(v_ref, 18 / 3.6)                 # dönüşe yavaş gir
        sharp = c.curvature_ahead(18.0)                  # gerçek sokaklarda keskin köşeler
        if sharp > 1.2:
            v_ref = min(v_ref, 10 / 3.6)
        elif sharp > 0.7:
            v_ref = min(v_ref, 15 / 3.6)
        self.state = "SEYIR"

        def cap_for(dist: float, margin: float) -> float:
            return math.sqrt(max(0.0, 2 * 2.5 * (dist - margin)))

        light = self._light_stop_distance()
        if light is not None:
            v_ref = min(v_ref, cap_for(light, 2.0))
            self.state = "ISIK"
        s = self._stop_sign(speed * 3.6)
        if s is not None:
            v_ref, self.state = 0.0, "DUR_LEVHASI"
        obs = self._obstacle_distance()
        if obs < 30:
            v_ref = min(v_ref, cap_for(obs, 4.0))
            self.state = "ENGEL" if obs < 15 else self.state
        rem = c.remaining()
        if rem < 40:
            v_ref = min(v_ref, cap_for(rem, 1.0))
            self.state = "HEDEF" if rem < 15 else self.state

        target = c.point_ahead(self.lat.lookahead(speed))
        steer = self.lat.step(target)
        throttle, brake = self.lon.step(v_ref, speed)
        if v_ref < 0.3 and speed < 1.0:
            throttle, brake = 0.0, 1.0
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
