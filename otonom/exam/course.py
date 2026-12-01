"""Sınav güzergâhı: noktalar arası rota, ilerleme takibi ve sesli-yazılı talimatlar.

Güzergâh iki şekilde oluşur:
  * Rastgele: haritada belirli uzunlukta, içinde dönüşler olan bir rota seçilir.
  * Dosyadan (JSON): gerçek sınav güzergâhı. Noktalar CARLA koordinatı (x, y)
    ya da Google Haritalar'dan kopyalanan "enlem, boylam" olabilir.

        {
          "ad": "Örnek sınav alanı",
          "osm": "data/haritalar/ornek.osm",      (isteğe bağlı)
          "hiz_limiti": 50,                         (km/h, isteğe bağlı)
          "sure": 600,                              (saniye, isteğe bağlı)
          "noktalar": ["40.9871, 29.0412", "40.9890, 29.0450", [120.5, -33.2]]
        }
"""
from __future__ import annotations

import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path

import carla

CARLA_AGENTS = Path.home() / "CARLA_0.9.16" / "PythonAPI" / "carla"
if str(CARLA_AGENTS) not in sys.path:
    sys.path.append(str(CARLA_AGENTS))
from agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402
from agents.navigation.local_planner import RoadOption  # noqa: E402

TURN_TEXT = {
    RoadOption.LEFT: "sola dön",
    RoadOption.RIGHT: "sağa dön",
    RoadOption.STRAIGHT: "kavşaktan düz geç",
    RoadOption.CHANGELANELEFT: "sol şeride geç",
    RoadOption.CHANGELANERIGHT: "sağ şeride geç",
}


@dataclass
class CourseSpec:
    ad: str = "Rastgele güzergâh"
    noktalar: list = field(default_factory=list)
    osm: str | None = None
    xodr: str | None = None
    town: str | None = None
    hiz_limiti: float | None = None
    sure: float | None = None

    @classmethod
    def load(cls, path: Path) -> "CourseSpec":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        base = Path(path).parent
        spec = cls(**{k: d[k] for k in cls.__dataclass_fields__ if k in d})
        for key in ("osm", "xodr"):          # göreli yollar dosyanın klasörüne göre
            v = getattr(spec, key)
            if v and not Path(v).is_absolute() and not Path(v).exists():
                setattr(spec, key, str(base / v))
        return spec


_PLANNERS: dict = {}


class SafeRoutePlanner(GlobalRoutePlanner):
    """CARLA'nın planlayıcısı, bir yol parçasını sonuna varana kadar `next()` ile yürür.
    OSM'den üretilen bazı haritalarda (ör. Meram) bir parçanın sonu hiç gelmez, döngü
    belleği bitirir. Burada yürüyüş, parçanın düz uzunluğunun birkaç katında kesilir ve
    o parça atlanır."""

    def _build_topology(self):
        self._topology = []
        res = self._sampling_resolution
        skipped = 0
        for wp1, wp2 in self._wmap.get_topology():
            l1, l2 = wp1.transform.location, wp2.transform.location
            x1, y1, z1, x2, y2, z2 = [round(v, 0) for v in (l1.x, l1.y, l1.z, l2.x, l2.y, l2.z)]
            seg = {"entry": wp1, "exit": wp2, "entryxyz": (x1, y1, z1), "exitxyz": (x2, y2, z2),
                   "path": []}
            if l1.distance(l2) > res:
                limit = int(5 * l1.distance(l2) / res) + 500
                w = wp1.next(res)[0]
                while w.transform.location.distance(l2) > res:
                    seg["path"].append(w)
                    if len(seg["path"]) > limit:
                        break
                    nxt = w.next(res)
                    if not nxt:
                        break
                    w = nxt[0]
                if len(seg["path"]) > limit:
                    skipped += 1
                    continue
            else:
                nxt = wp1.next(res)
                if not nxt:
                    continue
                seg["path"].append(nxt[0])
            self._topology.append(seg)
        if skipped:
            print(f"[rota] {skipped} bozuk yol parçası atlandı")


def _planner(world_map: carla.Map, sampling: float) -> GlobalRoutePlanner:
    """Rota planlayıcı grafını harita başına bir kez kur (pahalı)."""
    key = (world_map.name, id(world_map), sampling)
    if key not in _PLANNERS:
        _PLANNERS[key] = SafeRoutePlanner(world_map, sampling)
    return _PLANNERS[key]


class Course:
    def __init__(self, world_map: carla.Map, locations: list[carla.Location],
                 name: str = "Sınav", sampling: float = 2.0):
        if len(locations) < 2:
            raise ValueError("Güzergâh için en az 2 nokta gerekir")
        self.map = world_map
        self.name = name
        self.grp = _planner(world_map, sampling)
        self.checkpoints = [self._snap(l) for l in locations]
        self.route: list[tuple[carla.Waypoint, RoadOption]] = []
        for a, b in zip(self.checkpoints, self.checkpoints[1:]):
            try:
                part = self.grp.trace_route(a.transform.location, b.transform.location)
            except Exception as e:          # networkx.NetworkXNoPath: tek yön / kopuk yol
                raise RuntimeError(f"Noktalar arasında gidilebilir yol yok ({e})") from e
            if self.route and part:
                part = part[1:]
            self.route.extend(part)
        if len(self.route) < 5:
            raise RuntimeError("Noktalar arasında yol bulunamadı")
        self.points = [wp.transform.location for wp, _ in self.route]
        self.cum = [0.0]
        for p, q in zip(self.points, self.points[1:]):
            self.cum.append(self.cum[-1] + p.distance(q))
        self.length = self.cum[-1]
        self.idx = 0
        self.maneuvers = self._find_maneuvers()

    def _snap(self, loc: carla.Location) -> carla.Waypoint:
        wp = self.map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            raise RuntimeError(f"Nokta yola oturtulamadı: {loc}")
        return wp

    # ------------------------------------------------------------ rastgele
    @classmethod
    def random(cls, world_map: carla.Map, spawn_points: list[carla.Transform],
               target_len: float = 1200.0, min_turns: int = 3,
               tries: int = 30) -> "Course":
        """Yaklaşık target_len metre uzunluğunda, en az min_turns dönüşlü rota."""
        best = None
        for _ in range(tries * 2):
            locs = [random.choice(spawn_points).location]
            total = 0.0
            while total < target_len and len(locs) < 8:
                cands = [sp.location for sp in random.sample(spawn_points, min(20, len(spawn_points)))
                         if 120 < sp.location.distance(locs[-1]) < 450]
                if not cands:
                    break
                locs.append(random.choice(cands))
                total += locs[-1].distance(locs[-2]) * 1.3
            if len(locs) < 2:
                continue
            try:
                c = cls(world_map, locs, name="Rastgele güzergâh")
            except RuntimeError:
                continue
            turns = sum(1 for m in c.maneuvers if m[1] in (RoadOption.LEFT, RoadOption.RIGHT))
            score = (turns >= min_turns, -abs(c.length - target_len))
            if best is None or score > best[0]:
                best = (score, c)
            if turns >= min_turns and abs(c.length - target_len) < target_len * 0.3:
                break
        if best is None:
            raise RuntimeError("Rastgele güzergâh üretilemedi")
        return best[1]

    @property
    def start_transform(self) -> carla.Transform:
        tf = self.route[0][0].transform
        return carla.Transform(tf.location + carla.Location(z=0.6), tf.rotation)

    # ------------------------------------------------------------ talimatlar
    def _find_maneuvers(self) -> list[tuple[int, RoadOption]]:
        """Rota üzerindeki her manevranın başladığı nokta (indeks) ve türü."""
        out = []
        prev = RoadOption.LANEFOLLOW
        for i, (_, opt) in enumerate(self.route):
            if opt != prev and opt in TURN_TEXT:
                out.append((i, opt))
            prev = opt
        return out

    def update(self, loc: carla.Location, window: int = 40) -> float:
        """Aracın rotadaki ilerlemesini günceller. Rotaya olan uzaklığı (m) döndürür."""
        lo, hi = self.idx, min(len(self.points), self.idx + window)
        best_i, best_d = self.idx, float("inf")
        for i in range(lo, hi):
            d = self.points[i].distance(loc)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i
        return best_d

    def rejoin(self, loc: carla.Location) -> float:
        """Araç rotadan saptıysa tüm rotada en yakın ileri noktayı bulur."""
        best_i, best_d = self.idx, float("inf")
        for i in range(self.idx, len(self.points)):
            d = self.points[i].distance(loc)
            if d < best_d:
                best_i, best_d = i, d
        self.idx = best_i
        return best_d

    def replan(self, loc: carla.Location) -> None:
        """Rotadan çıkan sürücü için bulunduğu yerden kalan noktalara yeni rota."""
        remaining = [cp for cp in self.checkpoints
                     if self._cp_index(cp) > self.idx] or [self.checkpoints[-1]]
        new = Course(self.map, [loc] + [cp.transform.location for cp in remaining],
                     name=self.name)
        done = self.route[:self.idx]
        self.route = done + new.route
        self.points = [wp.transform.location for wp, _ in self.route]
        self.cum = [0.0]
        for p, q in zip(self.points, self.points[1:]):
            self.cum.append(self.cum[-1] + p.distance(q))
        self.length = self.cum[-1]
        self.maneuvers = self._find_maneuvers()

    def _cp_index(self, cp: carla.Waypoint) -> int:
        loc = cp.transform.location
        return min(range(len(self.points)), key=lambda i: self.points[i].distance(loc))

    def next_instruction(self) -> tuple[str, float, RoadOption | None]:
        """('120 m sonra sola dön', mesafe, manevra)"""
        for i, opt in self.maneuvers:
            if i >= self.idx - 2:
                dist = max(0.0, self.cum[i] - self.cum[self.idx])
                if dist < 250:
                    txt = TURN_TEXT[opt]
                    if dist < 8:
                        return txt.capitalize() + "!", dist, opt
                    return f"{dist:.0f} m sonra {txt}", dist, opt
                break
        left = self.remaining()
        if left < 60:
            return f"{left:.0f} m sonra hedefte dur", left, None
        return "Yolu takip et", left, None

    def remaining(self) -> float:
        return self.length - self.cum[self.idx]

    def progress(self) -> float:
        return self.cum[self.idx] / max(self.length, 1e-6)

    def point_ahead(self, distance: float) -> carla.Location:
        """Rotada mevcut ilerlemeden `distance` metre ilerideki nokta."""
        target = self.cum[self.idx] + distance
        for i in range(self.idx, len(self.points)):
            if self.cum[i] >= target:
                return self.points[i]
        return self.points[-1]

    def options_ahead(self, distance: float) -> list[RoadOption]:
        end = self.cum[self.idx] + distance
        out = []
        for i in range(self.idx, len(self.route)):
            if self.cum[i] > end:
                break
            out.append(self.route[i][1])
        return out

    def curvature_ahead(self, distance: float = 30.0) -> float:
        """Önümüzdeki yolda toplam yön değişimi (radyan)."""
        end = self.cum[self.idx] + distance
        total, prev = 0.0, None
        for i in range(self.idx, len(self.route)):
            if self.cum[i] > end:
                break
            yaw = self.route[i][0].transform.rotation.yaw
            if prev is not None:
                total += abs(math.radians((yaw - prev + 180) % 360 - 180))
            prev = yaw
        return total

    @property
    def end(self) -> carla.Location:
        return self.points[-1]
