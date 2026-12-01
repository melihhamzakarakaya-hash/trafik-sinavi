"""Türkiye direksiyon sınavının aşamaları: hazırlık, şehir içi sürüş, yokuşta kalkış, paralel park.

    HAZIRLIK  kemeri tak, aynaları ayarla, motoru çalıştır, (gece) farları yak,
              sol sinyal ver, el frenini indir, kalk
    TRAFİK    sınav güzergâhı (course.py + referee.py)
    RAMPA     güzergâhın en dik yokuşunda dur, el frenini çek, geri kaçırmadan kalk
    PARK      güzergâhın sonunda iki park etmiş aracın arasına paralel park,
              el frenini çek -> sınav biter

Her aşamanın hatası hakemin RULES tablosundaki kodlarla puandan düşülür.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import carla


@dataclass
class CarState:
    """Kokpit durumu: sürücü (klavye/otonom) değiştirir, aşamalar ve ekran okur."""
    seatbelt: bool = False
    mirrors: bool = False
    engine: bool = False
    lights: bool = False
    handbrake: bool = True
    reverse: bool = False
    blinker: int = 0
    gear_changes: int = 0          # ileri <-> geri geçiş sayısı (park manevrası)


@dataclass
class ParkSlot:
    center: carla.Location
    yaw: float                     # yolun yönü (derece)
    length: float
    width: float
    route_cum: float               # rotada boşluğun ortasının konumu (m)
    lane_center: carla.Location
    cars: list = field(default_factory=list)

    def to_local(self, loc: carla.Location) -> tuple[float, float]:
        a = math.radians(self.yaw)
        dx, dy = loc.x - self.center.x, loc.y - self.center.y
        return dx * math.cos(a) + dy * math.sin(a), -dx * math.sin(a) + dy * math.cos(a)

    def to_world(self, x: float, y: float, z: float | None = None) -> carla.Location:
        a = math.radians(self.yaw)
        return carla.Location(self.center.x + x * math.cos(a) - y * math.sin(a),
                              self.center.y + x * math.sin(a) + y * math.cos(a),
                              self.center.z if z is None else z)

    def corners(self) -> list[carla.Location]:
        L, W = self.length / 2, self.width / 2
        return [self.to_world(x, y, self.center.z + 0.03) for x, y in ((-L, -W), (L, -W), (L, W), (-L, W))]


def _vehicle_corners(v: carla.Vehicle) -> list[carla.Location]:
    tf = v.get_transform()
    e = v.bounding_box.extent
    c = v.bounding_box.location
    return [tf.transform(carla.Location(c.x + sx * e.x, c.y + sy * e.y, 0))
            for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


class ExamFlow:
    STAGES = ["HAZIRLIK", "TRAFİK", "RAMPA", "PARK"]

    def __init__(self, world: carla.World, vehicle: carla.Vehicle, course, referee,
                 car: CarState, night: bool = False, parking: bool = True, hill: bool = True,
                 slot_len: float = 8.0):
        self.world, self.vehicle, self.course, self.ref, self.car = world, vehicle, course, referee, car
        self.night = night
        self.stage = "HAZIRLIK"
        self.done_stages: set[str] = set()
        self.finished = False            # park tamam -> sınav bitti
        self.t = 0.0
        self.start_loc = vehicle.get_location()
        self.moved = False
        self._blink_left_t = -99.0
        self._hb_warned = False
        self.messages: list[str] = []    # ekrana kısa bildirim ("Kemer takıldı" gibi)
        # rampa
        self.hill = self._find_hill() if hill else None
        self.hill_state = "bekliyor" if self.hill is not None else "yok"
        self._hill_stop_t = 0.0
        self._hill_p0 = None
        self._hill_min = None
        # park
        self.slot = self._make_slot(slot_len) if parking else None
        self.park_t = 0.0
        self._park_gear0 = 0
        self._park_still = 0.0
        self._park_last_eval_hb = False
        self.park_attempts = 0
        self.failed = False              # park 3 denemede olmadı
        self._curb_flagged = False

    # ------------------------------------------------------------ kurulum
    def _find_hill(self):
        """Güzergâhın %15-%80'i arasında, kavşaktan uzak en dik yokuş (rota indeksi, eğim)."""
        c = self.course
        n = len(c.points)
        best = None
        for i in range(int(n * 0.15), int(n * 0.8)):
            j = i
            while j < n - 1 and c.cum[j] - c.cum[i] < 14:
                j += 1
            if c.cum[j] - c.cum[i] < 10:
                continue
            if any(c.route[k][0].is_junction for k in range(max(0, i - 8), min(n, j + 8))):
                continue
            grade = (c.points[j].z - c.points[i].z) / (c.cum[j] - c.cum[i])
            if best is None or grade > best[1]:
                best = ((i + j) // 2, grade)
        return best

    def _make_slot(self, slot_len):
        c = self.course
        n = len(c.points)
        for i in range(n - 1, 0, -1):
            if c.length - c.cum[i] < 16:
                continue
            if c.length - c.cum[i] > 90:
                break
            lo, hi = i, i
            while lo > 0 and c.cum[i] - c.cum[lo] < 17:
                lo -= 1
            while hi < n - 1 and c.cum[hi] - c.cum[i] < 12:
                hi += 1
            seg = range(lo, hi + 1)
            if any(c.route[k][0].is_junction for k in seg):
                continue
            yaws = [c.route[k][0].transform.rotation.yaw for k in seg]
            if max(abs((y - yaws[0] + 180) % 360 - 180) for y in yaws) > 8:
                continue
            wp = c.route[i][0]
            tf = wp.transform
            rv = tf.get_right_vector()
            off = wp.lane_width / 2 - 1.2           # bordüre yaslı
            center = tf.location + carla.Location(x=rv.x * off, y=rv.y * off)
            slot = ParkSlot(center, tf.rotation.yaw, slot_len, 2.5, c.cum[i], tf.location)
            print(f"[park] şerit {wp.lane_width:.2f} m, boşluk {slot_len} m, "
                  f"rotada {c.cum[i]:.0f}. m")
            return slot
        print("[sınav] park yeri bulunamadı, park aşaması atlanıyor")
        return None

    def _spawn_parked(self, slot: ParkSlot):
        """Park etmiş araçları koyar; bizim araç oradayken (güzergâh başı) bekler."""
        if slot.cars or self.vehicle.get_location().distance(slot.center) < 25:
            return
        lib = self.world.get_blueprint_library()
        names = ["vehicle.nissan.micra", "vehicle.audi.a2", "vehicle.citroen.c3", "vehicle.mini.cooper_s",
                 "vehicle.toyota.prius", "vehicle.seat.leon", "vehicle.ford.crown"]
        bps = [lib.filter(n)[0] for n in names if lib.filter(n)]
        rng = random.Random(5)
        for sign in (1, -1):
            bp = rng.choice(bps)
            if bp.has_attribute("color"):
                bp.set_attribute("color", rng.choice(bp.get_attribute("color").recommended_values))
            bp.set_attribute("role_name", "parked")
            v = None
            for dz in (0.3, 0.7, 1.2):
                loc = slot.to_world(sign * (slot.length / 2 + 2.25), 0.0, slot.center.z + dz)
                v = self.world.try_spawn_actor(bp, carla.Transform(loc, carla.Rotation(yaw=slot.yaw)))
                if v:
                    break
            if v:
                v.apply_control(carla.VehicleControl(hand_brake=True, brake=1.0))
                slot.cars.append(v)
        print(f"[park] {len(slot.cars)} park etmiş araç kondu")

    def destroy(self):
        if self.slot:
            for v in self.slot.cars:
                try:
                    v.destroy()
                except RuntimeError:
                    pass

    # ------------------------------------------------------------ yardımcı
    def checklist(self) -> list[tuple[str, bool, str]]:
        c = self.car
        items = [("Emniyet kemerini tak", c.seatbelt, "K"), ("Aynaları ayarla", c.mirrors, "Y"),
                 ("Motoru çalıştır", c.engine, "E")]
        if self.night:
            items.append(("Kısa farları yak", c.lights, "H"))
        items += [("Sol sinyal ver", self.t - self._blink_left_t < 6 or c.blinker == -1, "Z"),
                  ("El frenini indir", not c.handbrake, "Boşluk")]
        return items

    def _cum(self) -> float:
        return self.course.cum[self.course.idx]

    def _speed(self) -> float:
        v = self.vehicle.get_velocity()
        return math.hypot(v.x, v.y) * 3.6

    def _along(self) -> float:
        """Rota üzerindeki konum (m), indeks çözünürlüğünden ince: en yakın noktaya izdüşüm."""
        c = self.course
        i = c.idx
        loc = self.vehicle.get_location()
        if i + 1 >= len(c.points):
            return c.cum[i]
        p, q = c.points[i], c.points[i + 1]
        dx, dy = q.x - p.x, q.y - p.y
        L = math.hypot(dx, dy) or 1.0
        t = ((loc.x - p.x) * dx + (loc.y - p.y) * dy) / L
        return c.cum[i] + t

    # ------------------------------------------------------------ talimat
    def instruction(self):
        """Aşamaya özel talimat: (metin, simge, mesafe) ya da None (normal rota talimatı)."""
        if self.stage == "HAZIRLIK":
            for text, ok, key in self.checklist():
                if not ok:
                    return (f"{text}  [{key}]", "check", None)
            return ("Hazırsın: dikkatlice kalk", "go", None)
        if self.stage == "RAMPA" and self.hill:
            hc = self.course.cum[self.hill[0]]
            d = hc - self._cum()
            if self.hill_state == "bekliyor":
                if d > 7:
                    return (f"{d:.0f} m sonra yokuşta dur, el frenini çek", "hill", d)
                return ("Dur ve el frenini çek", "stop", None)
            if self.hill_state == "durdu":
                return ("El frenini indir, geri kaçırmadan kalk", "hill", None)
        if self.stage == "PARK" and self.slot:
            d = self.slot.route_cum - self._cum()
            if d > 12:
                return (f"{d:.0f} m sonra sağdaki boşluğa paralel park et", "park", d)
            return ("Paralel park et, bitince el frenini çek", "park", None)
        return None

    # ------------------------------------------------------------ adım
    def step(self, dt: float) -> None:
        self.t += dt
        if self.slot is not None and not self.slot.cars and self.stage != "HAZIRLIK":
            self._spawn_parked(self.slot)
        c = self.car
        if c.blinker == -1:
            self._blink_left_t = self.t
        speed = self._speed()
        loc = self.vehicle.get_location()
        moved = loc.distance(self.start_loc) > 1.0

        if self.stage == "HAZIRLIK":
            if c.handbrake and c.engine and not self._hb_warned and getattr(self, "throttle", 0) > 0.3:
                self._hb_warned = True
                self.ref._flag("el_freni")
            if moved:
                if not c.seatbelt:
                    self.ref._flag("kemer")
                if not c.mirrors:
                    self.ref._flag("ayna")
                if self.t - self._blink_left_t > 6 and c.blinker != -1:
                    self.ref._flag("sinyal_kalkis")
                if self.night and not c.lights:
                    self.ref._flag("far")
                self.done_stages.add("HAZIRLIK")
                self.stage = "TRAFİK"
            return

        if self.stage == "TRAFİK":
            cum = self._cum()
            if self.hill_state == "bekliyor" and cum > self.course.cum[self.hill[0]] - 70:
                self.stage = "RAMPA"
            elif self.slot and cum > self.slot.route_cum - 70 and self.hill_state in ("yok", "bitti"):
                self._enter_park()
            return

        if self.stage == "RAMPA":
            self._step_hill(dt, speed)
            return

        if self.stage == "PARK":
            self._step_park(dt, speed)

    def _step_hill(self, dt, speed):
        c = self.car
        hc = self.course.cum[self.hill[0]]
        along = self._along()
        if self.hill_state == "bekliyor":
            if abs(along - hc) <= 7 and speed < 0.6 and c.handbrake:
                self._hill_stop_t += dt
                if self._hill_stop_t > 1.0:
                    self.hill_state = "durdu"
                    self.messages.append("El freni çekildi")
            elif along > hc + 7:
                self.ref._flag("rampa_durmadi")
                self._end_hill()
        elif self.hill_state == "durdu":
            if not c.handbrake:
                if self._hill_p0 is None:
                    self._hill_p0 = along
                    self._hill_min = along
                self._hill_min = min(self._hill_min, along)
                if along > self._hill_p0 + 3.0:
                    back = self._hill_p0 - self._hill_min
                    if back > 0.4:
                        self.ref._flag("rampa_geri", f"{back:.1f} m")
                    else:
                        self.messages.append("Yokuşta kalkış başarılı")
                    self._end_hill()

    def _end_hill(self):
        self.hill_state = "bitti"
        self.done_stages.add("RAMPA")
        self.stage = "TRAFİK"

    def _enter_park(self):
        self.stage = "PARK"
        self.done_stages.add("TRAFİK")
        self._park_gear0 = self.car.gear_changes
        self.ref.relaxed = True

    def park_pose_error(self):
        """(boşluğa sığıyor mu, boyuna hata, yanal hata, açı hatası)"""
        s = self.slot
        inside = all(abs(x) <= s.length / 2 + 0.05 and abs(y) <= s.width / 2 + 0.15
                     for x, y in (s.to_local(p) for p in _vehicle_corners(self.vehicle)))
        x, y = s.to_local(self.vehicle.get_location())
        yaw = (self.vehicle.get_transform().rotation.yaw - s.yaw + 180) % 360 - 180
        return inside, x, y, yaw

    def _step_park(self, dt, speed):
        c = self.car
        s = self.slot
        self.park_t += dt
        if self.park_t > 180 and not getattr(self, "_park_time_flag", False):
            self._park_time_flag = True
            self.ref._flag("park_sure")
        extra = c.gear_changes - self._park_gear0 - 4
        if extra > getattr(self, "_extra_flagged", 0):
            self._extra_flagged = extra
            self.ref._flag("park_manevra")
        # bordüre çıkma: aracın sağ yanı bordürü (şerit kenarını) 0.3 m'den fazla aşarsa
        lx, ly = s.to_local(self.vehicle.get_location())
        curb_y = s.width / 2 + 0.08            # boşluğun sağ kenarı ~ bordür
        over = max(s.to_local(p)[1] for p in _vehicle_corners(self.vehicle)) - curb_y
        if abs(lx) < s.length and over > 0.3 and not self._curb_flagged:
            self._curb_flagged = True
            self.ref._flag("park_bordur")
        # değerlendirme: araç durmuş ve el freni çekilmişse
        if speed < 0.3 and c.handbrake:
            self._park_still += dt
            if self._park_still > 0.8 and not self._park_last_eval_hb:
                self._park_last_eval_hb = True
                inside, x, y, yaw = self.park_pose_error()
                print(f"[park] değerlendirme: içinde={inside} x={x:+.2f} y={y:+.2f} açı={yaw:+.1f}")
                if inside and abs(yaw) < 10:
                    self.done_stages.add("PARK")
                    self.finished = True
                    self.messages.append("Park tamam")
                elif abs(lx) < 12:
                    self.park_attempts += 1
                    self.ref._flag("park_hatali", f"açı {yaw:.0f}°, yanal {y:+.1f} m")
                    if self.park_attempts >= 3:
                        self.failed = True
                    else:
                        self.messages.append(f"Park olmadı, tekrar dene ({3 - self.park_attempts} hak)")
        else:
            self._park_still = 0.0
            if not c.handbrake:
                self._park_last_eval_hb = False
