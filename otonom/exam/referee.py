"""Sınav hakemi: her simülasyon adımında trafik kurallarını denetler, puan düşer.

Kurallar ve cezalar aşağıdaki RULES tablosunda. Hakem simülatörün gerçek
bilgisini kullanır (ışık rengi, şerit çizgisi, hız limiti), yani sürücü insan
da olsa otonom kod da olsa aynı ölçütle puanlanır.
"""
from __future__ import annotations

import math
import weakref
from dataclasses import dataclass

import carla

# kod: (ceza puanı, sınavı bitirir mi, açıklama)
RULES = {
    "kirmizi_isik": (100, True, "Kırmızı ışıkta geçti"),
    "yaya_carpma":  (100, True, "Yayaya çarptı"),
    "arac_carpma":  (100, True, "Başka bir araca çarptı"),
    "engel_carpma": (20, False, "Engele/kaldırıma çarptı"),
    "ters_yon":     (20, False, "Ters yöne girdi"),
    "yol_disi":     (10, False, "Yoldan çıktı"),
    "dur_levhasi":  (10, False, "Dur levhasında tam durmadı"),
    "rota_disi":    (10, False, "Sınav güzergâhından saptı"),
    "hiz":          (5, False, "Hız sınırını aştı"),
    "sinyal_donus": (5, False, "Sinyal vermeden döndü"),
    "duz_cizgi":    (3, False, "Düz şerit çizgisini geçti"),
    "sinyal_serit": (2, False, "Sinyal vermeden şerit değiştirdi"),
    "sure":         (15, False, "Süre aşıldı"),
    # hazırlık ve kalkış
    "kemer":        (10, False, "Emniyet kemeri takmadan hareket etti"),
    "ayna":         (3, False, "Ayna ayarı yapmadan kalktı"),
    "sinyal_kalkis": (5, False, "Sinyal vermeden kalkış yaptı"),
    "el_freni":     (3, False, "El freni çekiliyken gaz verdi"),
    "far":          (5, False, "Karanlıkta far yakmadan sürdü"),
    # yokuşta kalkış
    "rampa_durmadi": (10, False, "Yokuşta duruş-kalkış yapmadı"),
    "rampa_geri":   (10, False, "Yokuşta geri kaçırdı"),
    # paralel park
    "park_hatali":  (10, False, "Park yerine düzgün yerleşemedi"),
    "park_manevra": (5, False, "Parkta fazla manevra yaptı"),
    "park_bordur":  (5, False, "Park ederken bordüre çıktı"),
    "park_sure":    (15, False, "Park süresi aşıldı"),
}
PASS_SCORE = 70

SOLID = {carla.LaneMarkingType.Solid, carla.LaneMarkingType.SolidSolid,
         carla.LaneMarkingType.SolidBroken, carla.LaneMarkingType.BrokenSolid}


@dataclass
class Violation:
    t: float
    code: str
    penalty: int
    fatal: bool
    text: str
    x: float
    y: float
    detail: str = ""


class Referee:
    def __init__(self, world: carla.World, vehicle: carla.Vehicle,
                 speed_limit: float | None = None, time_limit: float | None = None,
                 speed_tolerance: float = 5.0):
        self.world = world
        self.map = world.get_map()
        self.vehicle = vehicle
        self.fixed_limit = speed_limit          # km/h; None -> simülatördeki levhalar
        self.time_limit = time_limit
        self.tol = speed_tolerance
        self.score = 100
        self.violations: list[Violation] = []
        self.failed = False
        self.t = 0.0
        self.path: list[tuple[float, float]] = []

        # durumlar
        self._cooldown: dict[str, float] = {}
        self._over_since: float | None = None
        self._wrong_way = False
        self._wrong_ok_since = 0.0
        self._off_road = False
        self._prev_loc = vehicle.get_location()
        self._stop_zone: int | None = None      # içinde bulunulan dur levhası
        self._stop_min_speed = 99.0
        self._in_junction = False
        self._junction_entry_yaw = 0.0
        self._blink_hist: list[tuple[float, int]] = []
        self._time_flagged = False
        self.relaxed = False                    # park alanında şerit/yol kuralları gevşer

        self.lights = list(world.get_actors().filter("traffic.traffic_light"))
        self._stop_lines = self._build_stop_lines()
        self.stop_signs = list(world.get_actors().filter("traffic.stop"))

        bp = world.get_blueprint_library()
        self._sensors = [
            world.spawn_actor(bp.find("sensor.other.collision"), carla.Transform(), attach_to=vehicle),
            world.spawn_actor(bp.find("sensor.other.lane_invasion"), carla.Transform(), attach_to=vehicle),
        ]
        me = weakref.ref(self)
        self._sensors[0].listen(lambda e: me() and me()._on_collision(e))
        self._sensors[1].listen(lambda e: me() and me()._on_lane(e))
        self._events: list[tuple[str, str]] = []

    # ------------------------------------------------------------ yardımcılar
    def _build_stop_lines(self):
        """Her trafik ışığı için durma çizgisi: (ışık, waypoint) çiftleri."""
        out = []
        for tl in self.lights:
            for wp in tl.get_stop_waypoints():
                out.append((tl, wp))
        return out

    def _flag(self, code: str, detail: str = "", cooldown: float = 0.0) -> None:
        if cooldown and self.t < self._cooldown.get(code, -1):
            return
        self._cooldown[code] = self.t + cooldown
        pen, fatal, text = RULES[code]
        loc = self.vehicle.get_location()
        self.violations.append(Violation(self.t, code, pen, fatal, text, loc.x, loc.y, detail))
        self.score = max(0, self.score - pen)
        if fatal:
            self.failed = True

    def _on_collision(self, e: carla.CollisionEvent) -> None:
        other = e.other_actor.type_id if e.other_actor else ""
        if other.startswith("walker"):
            self._events.append(("yaya_carpma", other))
        elif other.startswith("vehicle"):
            self._events.append(("arac_carpma", other))
        else:
            self._events.append(("engel_carpma", other or "statik"))

    def _on_lane(self, e: carla.LaneInvasionEvent) -> None:
        types = {m.type for m in e.crossed_lane_markings}
        if types & SOLID:
            self._events.append(("duz_cizgi", ""))
        elif carla.LaneMarkingType.Broken in types:
            self._events.append(("serit_degisti", ""))

    def _blinker(self) -> int:
        """-1 sol sinyal, +1 sağ sinyal, 0 yok."""
        s = self.vehicle.get_light_state()
        left = bool(s & carla.VehicleLightState.LeftBlinker)
        right = bool(s & carla.VehicleLightState.RightBlinker)
        if left and not right:
            return -1
        if right and not left:
            return 1
        return 0

    def _signalled(self, direction: int, window: float = 4.0) -> bool:
        return any(b == direction for t, b in self._blink_hist if self.t - t <= window)

    # ------------------------------------------------------------ ana döngü
    def step(self, dt: float) -> list[Violation]:
        """Bir simülasyon adımını denetler; bu adımda oluşan ihlalleri döndürür."""
        self.t += dt
        n0 = len(self.violations)
        tf = self.vehicle.get_transform()
        loc = tf.location
        v = self.vehicle.get_velocity()
        speed = math.sqrt(v.x ** 2 + v.y ** 2) * 3.6       # km/h
        if not self.path or math.dist(self.path[-1], (loc.x, loc.y)) > 1.0:
            self.path.append((loc.x, loc.y))

        blink = self._blinker()
        self._blink_hist.append((self.t, blink))
        self._blink_hist = [h for h in self._blink_hist if self.t - h[0] < 30.0]

        # sensör olayları
        events, self._events = self._events, []
        for code, detail in events:
            if self.relaxed and code in ("serit_degisti", "duz_cizgi"):
                continue
            if code == "serit_degisti":
                wp = self.map.get_waypoint(loc)
                if not (wp and wp.is_junction) and blink == 0 and not self._signalled(-1) \
                        and not self._signalled(1):
                    self._flag("sinyal_serit", cooldown=3.0)
            elif code == "duz_cizgi":
                wp = self.map.get_waypoint(loc)
                if not (wp and wp.is_junction):       # kavşak içinde çizgi kuralı yok
                    c = wp.transform.location
                    r = wp.transform.get_right_vector()
                    lat = (loc.x - c.x) * r.x + (loc.y - c.y) * r.y
                    near_j = any(w.is_junction for w in wp.next(8.0) + wp.previous(8.0))
                    # Sayılan: kavşaktan uzakta, sola (orta çizgiden karşı şeride) taşmak.
                    # Sağ kenar çizgisine teğet geçmek ve üretilmiş kavşak ağızları sayılmaz.
                    if not near_j and lat < -0.5:
                        self._flag(code, f"sola {abs(lat):.1f} m taştı", cooldown=3.0)
            else:
                self._flag(code, detail, cooldown=2.0)

        self._check_speed(speed)
        self._check_red_light(tf, speed)
        self._check_stop_sign(loc, speed)
        if not self.relaxed:
            self._check_road(tf, speed)
            self._check_turn_signal(tf)

        if self.time_limit and self.t > self.time_limit and not self._time_flagged:
            self._time_flagged = True
            self._flag("sure")

        self._prev_loc = loc
        return self.violations[n0:]

    def speed_limit(self) -> float:
        if self.fixed_limit:
            return self.fixed_limit
        lim = self.vehicle.get_speed_limit()
        return lim if lim and lim > 0 else 50.0

    def _check_speed(self, speed: float) -> None:
        limit = self.speed_limit()
        if speed > limit + self.tol:
            if self._over_since is None:
                self._over_since = self.t
            elif self.t - self._over_since > 1.0:
                self._flag("hiz", f"{speed:.0f}/{limit:.0f} km/h", cooldown=3.0)
        else:
            self._over_since = None

    def _check_red_light(self, tf: carla.Transform, speed: float) -> None:
        """Durma çizgisini kırmızıda, çizgiyi aşarak geçmek = ihlal."""
        loc = tf.location
        fwd = tf.get_forward_vector()
        for tl, wp in self._stop_lines:
            wl = wp.transform.location
            if wl.distance(loc) > 12:
                continue
            if tl.get_state() != carla.TrafficLightState.Red:
                continue
            wf = wp.transform.get_forward_vector()
            if fwd.x * wf.x + fwd.y * wf.y < 0.5:         # başka yöne gidiyoruz
                continue
            before = (self._prev_loc.x - wl.x) * wf.x + (self._prev_loc.y - wl.y) * wf.y
            after = (loc.x - wl.x) * wf.x + (loc.y - wl.y) * wf.y
            lateral = abs(-(loc.x - wl.x) * wf.y + (loc.y - wl.y) * wf.x)
            if before < 0 <= after and lateral < wp.lane_width * 0.6:
                self._flag("kirmizi_isik", cooldown=5.0)
                return

    def _check_stop_sign(self, loc: carla.Location, speed: float) -> None:
        inside = None
        for s in self.stop_signs:
            if s.trigger_volume.contains(loc, s.get_transform()):
                inside = s.id
                break
        if inside is not None:
            if self._stop_zone != inside:
                self._stop_zone, self._stop_min_speed = inside, speed
            self._stop_min_speed = min(self._stop_min_speed, speed)
        elif self._stop_zone is not None:
            if self._stop_min_speed > 1.0:          # 1 km/h altına inmeden çıktı
                self._flag("dur_levhasi", f"en düşük hız {self._stop_min_speed:.0f} km/h")
            self._stop_zone = None

    def _check_road(self, tf: carla.Transform, speed: float) -> None:
        """Yoldan çıkma: aracın merkezi şerit merkezinden (yarım şerit + 1 m)
        fazla uzaktaysa ve bu 0.5 sn sürerse. Kavşak içinde bakılmaz; üretilmiş
        haritalarda kavşak şeritleri alanın tamamını kaplamıyor."""
        loc = tf.location
        wp = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            return
        near_junction = wp.is_junction or any(w.is_junction for w in wp.next(6.0) + wp.previous(6.0))
        c = wp.transform.location
        lateral = math.hypot(loc.x - c.x, loc.y - c.y)
        out = lateral > wp.lane_width / 2 + 1.0 and not near_junction and speed > 2
        if out:
            self._off_since = getattr(self, "_off_since", None) or self.t
            if not self._off_road and self.t - self._off_since > 0.5:
                self._off_road = True
                self._flag("yol_disi")
        else:
            self._off_since = None
            self._off_road = False
        if wp.is_junction or speed < 3:
            return
        diff = abs((tf.rotation.yaw - wp.transform.rotation.yaw + 180) % 360 - 180)
        if diff > 120:
            if not self._wrong_way:
                self._wrong_way = True
                self._flag("ters_yon")
            self._wrong_ok_since = self.t
        elif self._wrong_way and self.t - self._wrong_ok_since > 3.0:
            self._wrong_way = False

    def _check_turn_signal(self, tf: carla.Transform) -> None:
        """Kavşağa girerken yön, çıkarken yön; fark büyükse dönüş yapılmıştır."""
        wp = self.map.get_waypoint(tf.location)
        in_j = bool(wp and wp.is_junction)
        if in_j and not self._in_junction:
            self._junction_entry_yaw = tf.rotation.yaw
            self._junction_entry_t = self.t
        elif not in_j and self._in_junction:
            turn = (tf.rotation.yaw - self._junction_entry_yaw + 180) % 360 - 180
            if abs(turn) > 35:
                direction = 1 if turn > 0 else -1           # CARLA: yaw artışı = sağa
                window = self.t - self._junction_entry_t + 4.0
                if not self._signalled(direction, window):
                    self._flag("sinyal_donus", "sağa" if direction > 0 else "sola")
        self._in_junction = in_j

    # ------------------------------------------------------------ sonuç
    @property
    def passed(self) -> bool:
        return not self.failed and self.score >= PASS_SCORE

    def destroy(self) -> None:
        for s in self._sensors:
            try:
                s.stop()
                s.destroy()
            except RuntimeError:
                pass
        self._sensors = []
