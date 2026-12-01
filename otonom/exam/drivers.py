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


def set_lights(vehicle: carla.Vehicle, on: bool) -> None:
    state = int(vehicle.get_light_state())
    beams = int(carla.VehicleLightState.Position) | int(carla.VehicleLightState.LowBeam)
    state = (state | beams) if on else (state & ~beams)
    vehicle.set_light_state(carla.VehicleLightState(state))


class KeyboardDriver:
    """W/↑ gaz · S/↓ fren · A/D direksiyon · Boşluk el freni (çek/indir) · R geri vites
    Z/C sinyal · X sinyal kapat · K kemer · Y ayna · E motor · H far"""

    name = "Sen (klavye)"

    def __init__(self, vehicle: carla.Vehicle, car=None):
        from otonom.exam.stages import CarState
        self.vehicle = vehicle
        self.car = car or CarState()
        self.steer = 0.0
        self.throttle = 0.0
        self._max_steer = 0.0

    @property
    def blinker(self):
        return self.car.blinker

    def on_key(self, key: int) -> None:
        import pygame
        c = self.car
        if key == pygame.K_z:
            c.blinker = 0 if c.blinker == -1 else -1
        elif key == pygame.K_c:
            c.blinker = 0 if c.blinker == 1 else 1
        elif key == pygame.K_x:
            c.blinker = 0
        elif key == pygame.K_k:
            c.seatbelt = not c.seatbelt
        elif key == pygame.K_y:
            c.mirrors = True
        elif key == pygame.K_e:
            c.engine = not c.engine
        elif key == pygame.K_h:
            c.lights = not c.lights
            set_lights(self.vehicle, c.lights)
        elif key == pygame.K_SPACE:
            c.handbrake = not c.handbrake
        elif key == pygame.K_r:
            v = self.vehicle.get_velocity()
            if math.hypot(v.x, v.y) < 0.8:         # vites yalnızca dururken değişir
                c.reverse = not c.reverse
                c.gear_changes += 1
        else:
            return
        set_blinker(self.vehicle, c.blinker)

    def step(self, dt: float) -> carla.VehicleControl:
        import pygame
        k = pygame.key.get_pressed()
        c = self.car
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
        # dönüş bitince sinyal kendiliğinden kapanır (gerçek araçtaki gibi)
        if c.blinker and self.steer * c.blinker > 0.3:
            self._max_steer = max(self._max_steer, abs(self.steer))
        elif self._max_steer > 0.3 and abs(self.steer) < 0.08:
            self._max_steer = 0.0
            c.blinker = 0
            set_blinker(self.vehicle, 0)
        self.throttle = throttle
        if not c.engine:
            throttle = 0.0
        return carla.VehicleControl(throttle=throttle, brake=brake, steer=self.steer,
                                    hand_brake=c.handbrake, reverse=c.reverse)


class AutoDriver:
    """Sınavı kendi kontrolcülerimizle veren otonom sürücü.

    Işık ve levha bilgisini simülatörden alır. Kurallara uyar: hız limiti, kırmızıda
    dur, dur levhasında tam dur, dönüşte sinyal, öndeki araç/yaya için fren.
    Türkiye sınavı aşamalarını da yapar: hazırlık listesi, yokuşta el freniyle
    duruş-kalkış ve iki araç arasına paralel park.
    """

    name = "Otonom sürücü"
    PREP = [("seatbelt", "Kemer takıldı"), ("mirrors", "Aynalar ayarlandı"),
            ("engine", "Motor çalıştı"), ("lights", "Farlar yandı"),
            ("blinker", "Sol sinyal"), ("handbrake", "El freni indi")]

    def __init__(self, world: carla.World, vehicle: carla.Vehicle, course: Course,
                 referee, dt: float, v_max_kmh: float = 50.0, car=None, flow=None,
                 turn_radius: float = 5.0):
        from otonom.exam.stages import CarState
        self.world = world
        self.vehicle = vehicle
        self.course = course
        self.referee = referee
        self.dt = dt
        self.v_max = v_max_kmh / 3.6
        self.lat = PurePursuit(vehicle, k=0.45, min_ld=3.0, max_ld=15.0)
        self.lon = SpeedController(dt)
        self.car = car or CarState()
        self.flow = flow
        self.stop_timer = 0.0
        self.stop_done_for: int | None = None
        self.state = "SEYIR"
        self.throttle = 0.0
        self._prep_i, self._prep_t = 0, 0.0
        self._hill_t = 0.0
        self._park_phase = "YAKLAS"
        self._park_t = 0.0
        self.R = turn_radius

    @property
    def blinker(self):
        return self.car.blinker

    def _set_blinker(self, d):
        if d != self.car.blinker:
            self.car.blinker = d
            set_blinker(self.vehicle, d)

    def on_key(self, key: int) -> None:
        pass

    def _obstacle_distance(self) -> float:
        """Önümüzdeki şeritte en yakın araç/yaya mesafesi (yaklaşık, simülatör bilgisi)."""
        tf = self.vehicle.get_transform()
        best = float("inf")
        self._obs_tick = getattr(self, "_obs_tick", 0) + 1
        if self._obs_tick % 20 == 1:              # dünyada binlerce statik nesne var: seyrek tara
            acts = self.world.get_actors()
            self._movers = [a for a in list(acts.filter("vehicle.*")) + list(acts.filter("walker.*"))
                            if a.id != self.vehicle.id]
        for a in self._movers:
            if not a.is_alive:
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

    # ------------------------------------------------------------ hazırlık
    def _prep(self, dt) -> carla.VehicleControl:
        self.state = "HAZIRLIK"
        self._prep_t += dt
        if self._prep_t > 0.7 and self._prep_i < len(self.PREP):
            key, _ = self.PREP[self._prep_i]
            c = self.car
            if key == "lights":
                if self.flow and self.flow.night:
                    c.lights = True
                    set_lights(self.vehicle, True)
            elif key == "blinker":
                self._set_blinker(-1)
            elif key == "handbrake":
                c.handbrake = False
            else:
                setattr(c, key, True)
            self._prep_i += 1
            self._prep_t = 0.0
        if self._prep_i >= len(self.PREP) and self._prep_t > 0.5:
            self.throttle = 0.45
            return carla.VehicleControl(throttle=0.45, steer=0.0)
        return carla.VehicleControl(brake=1.0, hand_brake=self.car.handbrake)

    # ------------------------------------------------------------ paralel park
    def _park(self, dt, speed) -> carla.VehicleControl | None:
        """None: henüz manevra yok, normal sürüşe devam (yaklaşma ayrıca ele alınır)."""
        f = self.flow
        s = f.slot
        x, y = s.to_local(self.vehicle.get_location())
        yaw = (self.vehicle.get_transform().rotation.yaw - s.yaw + 180) % 360 - 180
        x_stop = s.length / 2 + 0.4
        if not hasattr(self, "_geom"):
            pc = self.vehicle.get_physics_control()
            tf0 = self.vehicle.get_transform()
            fw0 = tf0.get_forward_vector()
            offs = [((w.position.x / 100 - tf0.location.x) * fw0.x + (w.position.y / 100 - tf0.location.y) * fw0.y)
                    for w in pc.wheels]
            front, rear = max(offs), min(offs)
            self._geom = (front - rear, -rear, max(w.max_steer_angle for w in pc.wheels))
            print(f"[park] aks aralığı {self._geom[0]:.2f} m, arka aks {self._geom[1]:.2f} m geride, "
                  f"azami direksiyon {self._geom[2]:.0f}°")
        wb, rear_off, max_deg = self._geom
        y_stop = -2.6
        ph = self._park_phase
        if ph != getattr(self, "_last_ph", None):
            print(f"[park] {ph}: x={x:+.2f} y={y:+.2f} yaw={yaw:+.1f} hız={speed:.2f}")
            self._last_ph = ph
        self.state = "PARK:" + ph
        c = self.car

        def rev(steer, v=1.0):
            if not c.reverse:
                if speed > 0.2:
                    return carla.VehicleControl(brake=1.0)
                c.reverse = True
                c.gear_changes += 1
            th = 0.5 if speed < v * 0.7 else (0.3 if speed < v * 1.1 else 0.0)
            br = 0.4 if speed > v * 1.6 else 0.0
            return carla.VehicleControl(throttle=th, brake=br, steer=steer, reverse=True)

        def fwd(steer, v=0.9):
            if c.reverse:
                if speed > 0.2:
                    return carla.VehicleControl(brake=1.0, reverse=True)
                c.reverse = False
                c.gear_changes += 1
            th = 0.45 if speed < v * 0.7 else (0.25 if speed < v * 1.1 else 0.0)
            return carla.VehicleControl(throttle=th, steer=steer)

        if ph == "YAKLAS":
            if x < -s.length / 2 - 30:
                return None
            # boşluğun yanından, park etmiş araçların solundan geç
            ld = max(4.0, speed * 1.2 + 3.0)
            ty = y_stop if x > -s.length / 2 - 14 else y_stop * max(0.0, (x + s.length / 2 + 30) / 16)
            target = s.to_world(x + ld, min(ty, -0.67))
            steer = self.lat.step(target)
            v_ref = min(14 / 3.6, math.sqrt(max(0.0, 2 * 1.2 * (x_stop - x - 0.2))))
            self._set_blinker(1)
            th, br = self.lon.step(v_ref, speed)
            if x_stop - x < 0.25 or (x > x_stop - 1.0 and speed < 0.15):
                self._park_phase, self._park_t = "DUR", 0.0
                return carla.VehicleControl(brake=1.0)
            return carla.VehicleControl(throttle=th, brake=br, steer=steer)
        self._park_t += dt
        # arka aks (Model 3: merkezin ~1.4 m gerisi): manevra geometrisi buna göre
        a = math.radians(yaw)
        yr = y - rear_off * math.sin(a)
        xr = x - rear_off * math.cos(a)
        r_min = wb / math.tan(math.radians(max_deg * 0.95))
        if ph == "DUR":
            if speed < 0.05 and self._park_t > 0.8:
                self._park_phase, self._park_t = "GERI_SAG", 0.0
                self._arc = [xr, yr, yaw, 0.0]
            return carla.VehicleControl(brake=1.0)
        if ph == "GERI_SAG":
            px, py, pyaw, sacc = self._arc
            sacc += math.hypot(xr - px, yr - py)
            self._arc = [xr, yr, pyaw, sacc]
            dyaw = abs(math.radians(yaw - pyaw))
            R = sacc / dyaw if dyaw > math.radians(12) else self.R
            self._R_est = R
            # şimdi tam sola kırıp düzelirsek arka aks ne kadar sağa kayar?
            # ikinci yayı en dar yarıçapın 1.35 katıyla atabilecek kadar dönünce bırak
            if yr + 1.35 * max(R, r_min) * (1 - math.cos(a)) >= 0.0 or yaw < -75:
                print(f"[park] yarıçap ~{R:.2f} m, dönüş {yaw:.0f}°")
                self._park_phase, self._park_t = "GERI_SOL", 0.0
            return rev(1.0)
        if ph == "GERI_SOL":
            if yaw >= -1.0:
                self._park_phase, self._park_t = "DUZELT", 0.0
                return carla.VehicleControl(brake=1.0, reverse=True)
            if x < -s.length / 2 + 2.4:              # arkadaki araca çok yaklaştı: ileri düzelt
                self._park_phase, self._park_t = "ILERI_DUZ", 0.0
                return carla.VehicleControl(brake=1.0, reverse=True)
            # kalan yanal mesafeyi tam açı sıfırlanırken kapatacak yarıçap -> direksiyon
            one_c = 1 - math.cos(a)
            if one_c < 1e-3:
                st = -0.3
            else:
                R_need = max(1e-3, (-0.12 - yr) / one_c)      # hedef: merkezin biraz solu
                st = -min(1.0, max(0.15, math.degrees(math.atan(wb / R_need)) / max_deg))
                if yr >= -0.12:
                    st = -1.0
            return rev(st)
        if ph == "ILERI_DUZ":
            if yaw >= -1.0 or x > s.length / 2 - 2.4:
                self._park_phase, self._park_t = "DUZELT", 0.0
                return carla.VehicleControl(brake=1.0)
            return fwd(1.0, 0.6)
        if ph == "TEKRAR":
            # boşluktan çık: arkadaki araca yanaş, sola tam kırarak ileri çık, yanaşma çizgisine otur
            if not hasattr(self, "_exit"):
                self._exit = "GERI"
            if self._exit == "GERI":
                if x > -s.length / 2 + 2.6:
                    return rev(0.0, 0.5)
                self._exit = "CIK"
                return carla.VehicleControl(brake=1.0, reverse=True)
            if self._exit == "CIK":
                if yaw > -40 and y > y_stop + 0.8:
                    return fwd(-1.0, 0.7)
                self._exit = "HIZALA"
            if x < x_stop + 3.0:
                tgt = s.to_world(x + 4.0, y_stop)
                return fwd(self.lat.step(tgt), 1.0)
            del self._exit
            self._park_phase, self._park_t = "GERI_HIZA", 0.0
            return carla.VehicleControl(brake=1.0)
        if ph == "GERI_HIZA":
            if x > x_stop + 0.1:
                return rev(0.0, 0.6)
            self._park_phase, self._park_t = "DUR", 0.0
            return carla.VehicleControl(brake=1.0, reverse=True)
        if ph == "DUZELT":
            if speed > 0.1 and self._park_t < 1.0:
                return carla.VehicleControl(brake=1.0, reverse=c.reverse)
            k = -0.08 * yaw
            if x > 0.3:
                return rev(max(-0.5, min(0.5, -k)), 0.6)
            if x < -0.3:
                return fwd(max(-0.5, min(0.5, k)), 0.6)
            self._park_phase, self._park_t = "BITTI", 0.0
            return carla.VehicleControl(brake=1.0, reverse=c.reverse)
        if ph == "BITTI":
            self._set_blinker(0)
            f = self.flow
            if f.park_attempts > getattr(self, "_seen_attempts", 0):    # olmadı: baştan dene
                self._seen_attempts = f.park_attempts
                c.handbrake = False
                self._park_phase = "TEKRAR"
                self._park_t = 0.0
                return carla.VehicleControl(brake=1.0)
            if speed < 0.05:
                if c.reverse:
                    c.reverse = False
                    c.gear_changes += 1
                c.handbrake = True
            return carla.VehicleControl(brake=1.0, hand_brake=c.handbrake)
        return None

    # ------------------------------------------------------------ ana adım
    def _lookahead(self, speed: float) -> float:
        """Pure Pursuit bakış mesafesi. Gerçek haritalarda kavşak dışında da 90°'lik kırılmalar
        var (Meram, Selçuklu); uzak bakış virajın içini kesip kaldırıma çıkarıyordu. Önümüzdeki
        12 m'de yön ne kadar çok dönüyorsa o kadar yakına bakılır."""
        ld = self.lat.lookahead(speed)
        bend = self.course.curvature_ahead(12.0)
        if bend > 0.5:
            ld = max(2.0, ld * max(0.45, 1.0 - 0.45 * (bend - 0.5)))
        return ld

    def step(self, dt: float) -> carla.VehicleControl:
        v = self.vehicle.get_velocity()
        speed = math.hypot(v.x, v.y)
        c = self.course
        f = self.flow
        if f and f.stage == "HAZIRLIK":
            return self._prep(dt)
        if f and f.stage == "PARK" and f.slot:
            ctrl = self._park(dt, speed)
            if ctrl is not None:
                return ctrl

        # sinyal: 35 m içinde dönüş ya da şerit değişimi varsa
        opts = c.options_ahead(35.0)
        want = 0
        if RoadOption.LEFT in opts or RoadOption.CHANGELANELEFT in opts:
            want = -1
        elif RoadOption.RIGHT in opts or RoadOption.CHANGELANERIGHT in opts:
            want = 1
        self._set_blinker(want)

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
        # keskin virajdan çıkarken araç yola hizalanmadan hızlanma (karşı şeride taşar)
        ryaw = c.route[min(c.idx + 2, len(c.route) - 1)][0].transform.rotation.yaw
        herr = abs((self.vehicle.get_transform().rotation.yaw - ryaw + 180) % 360 - 180)
        if herr > 8:
            v_ref = min(v_ref, max(10.0, 28 - herr) / 3.6)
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
        if not (f and f.slot):
            rem = c.remaining()
            if rem < 40:
                v_ref = min(v_ref, cap_for(rem, 1.0))
                self.state = "HEDEF" if rem < 15 else self.state

        # yokuşta duruş-kalkış
        if f and f.stage == "RAMPA" and f.hill:
            hc = c.cum[f.hill[0]]
            d = hc - f._along()
            if f.hill_state == "bekliyor":
                self.state = "RAMPA"
                v_ref = min(v_ref, math.sqrt(max(0.0, 2 * 1.5 * (d - 0.3))), 25 / 3.6)
                if d < 1.0 or (d < 6 and speed < 0.3):
                    if speed < 0.15:
                        self.car.handbrake = True
                    return carla.VehicleControl(brake=1.0, hand_brake=self.car.handbrake)
            elif f.hill_state == "durdu":
                self.state = "RAMPA"
                self._hill_t += dt
                if self._hill_t < 1.5:
                    return carla.VehicleControl(brake=1.0, hand_brake=True)
                if self.car.handbrake:
                    self.car.handbrake = False           # gazla aynı anda bırak
                target = c.point_ahead(self.lat.lookahead(speed))
                return carla.VehicleControl(throttle=0.75, steer=self.lat.step(target))

        target = c.point_ahead(self._lookahead(speed))
        steer = self.lat.step(target)
        throttle, brake = self.lon.step(v_ref, speed)
        if v_ref < 0.3 and speed < 1.0:
            throttle, brake = 0.0, 1.0
        self.throttle = throttle
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake,
                                    hand_brake=self.car.handbrake)
