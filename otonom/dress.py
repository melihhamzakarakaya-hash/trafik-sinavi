"""Gerçek haritayı "giydirme": CARLA'nın hazır ev/apartman/ağaç modelleri ve zemin.

OSM'den üretilen haritada yoldan başka bir şey yok. Burada:
  * yol kenarlarına, ön cephesi yola bakan ev ve apartmanlar dizilir
    (Konya mahallesi: çoğu 4-6 katlı apartman, arada müstakil evler),
  * OSM'deki gerçek bina izleri, ölçüsüne en uygun apartman modeliyle doldurulur,
  * kaldırım hizasına ağaç, bahçelere çalı konur,
  * yolların dışındaki boşluğa, arazinin eğimini izleyen zemin karoları döşenir
    (görüntüde render.py bunları toprak/çimen/kaldırım olarak boyar).

Modellerin ölçüleri ilk çalıştırmada sunucudan okunur, data/mesh_olcu.json'a yazılır.
"""
from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MESH_CACHE = ROOT / "data" / "mesh_olcu.json"
B = "/Game/Carla/Static/Building/"
V = "/Game/Carla/Static/Vegetation/"
GROUND_CUBE = "/Game/Carla/Static/Ground/GroundCube.GroundCube"   # 1 m küp, etiket: Ground


def _p(folder, name):
    return f"{folder}{name}.{name}"


# (model, ön cephe yönü (modelin yerel açısı, derece), ağırlık, tür)
# Ön cephe: kapının olduğu yüz. Evlerde yerel +Y (90), bloklarda +X (0).
BUILDINGS = [
    (_p(B, "SM_House01"), 90, 3, "ev"),
    (_p(B, "SM_House02"), 90, 2, "ev"),
    (_p(B, "SM_House05"), 90, 2, "ev"),
    (_p(B, "SM_House10"), 90, 3, "ev"),
    (_p(B, "SM_House11"), 90, 3, "ev"),
    (_p(B, "SM_House12_1"), 90, 2, "ev"),
    (_p(B, "SM_TerracedHouse02_1"), 90, 3, "ev"),
    (_p(B, "SM_TerracedHouse_1"), 90, 3, "ev"),
    (_p(B, "SM_Apartment01_1"), 90, 3, "apartman"),
    (_p(B, "SM_Apartment02_1"), 90, 3, "apartman"),
    (_p(B, "SM_Block04_fixed"), 0, 5, "apartman"),
    (_p(B, "SM_Bloc04"), 0, 4, "apartman"),
    (_p(B, "SM_Block01_fixed"), 0, 4, "apartman"),
    (_p(B, "SM_Block05"), 0, 3, "apartman"),
]
TREES = [_p(V + "Trees/", f"SM_Maple_S_v{i}") for i in (1, 4, 5, 6)] + \
        [_p(V + "Trees/", f"SM_Oak_S_v{i}") for i in (1, 4, 5, 6)] + \
        [_p(V + "Trees/", f"SM_Oak_M_v{i}") for i in (4, 5)] + \
        [_p(V + "Trees/", f"SM_Pine_S_v{i}") for i in (4, 5)] + \
        [_p(V + "Trees/", "SM_Acer_Red_01")]
BUSHES = [_p(V + "Bushes/", f"SM_Bush_M_v{i}") for i in range(1, 6)] + \
         [_p(V + "Bushes/", "SM_Cypress_Bush"), _p(V + "Bushes/", "SM_Hedge_01")]


# ---------------------------------------------------------------- ölçüler
def mesh_sizes(world, paths) -> dict:
    """{model: (x boyu, y boyu, yükseklik, merkez x, merkez y, taban z)}; önbellekli."""
    cache = json.loads(MESH_CACHE.read_text()) if MESH_CACHE.exists() else {}
    missing = [p for p in paths if p not in cache]
    if missing:
        import carla
        bp = world.get_blueprint_library().find("static.prop.mesh")
        sync = world.get_settings().synchronous_mode
        for i, p in enumerate(missing):
            bp.set_attribute("mesh_path", p)
            a = world.try_spawn_actor(bp, carla.Transform(carla.Location(5000 + i * 60, 5000, 400)))
            if a is None:
                continue
            world.tick() if sync else world.wait_for_tick()
            bb = a.bounding_box
            cache[p] = [round(v, 3) for v in (bb.extent.x * 2, bb.extent.y * 2, bb.extent.z * 2,
                                               bb.location.x, bb.location.y,
                                               bb.location.z - bb.extent.z)]
            a.destroy()
        MESH_CACHE.parent.mkdir(parents=True, exist_ok=True)
        MESH_CACHE.write_text(json.dumps(cache, indent=0))
    return cache


@dataclass
class Placed:
    path: str
    x: float
    y: float
    z: float
    yaw: float
    scale: float
    # mini harita / çakışma için kaplanan dikdörtgen (dünya, CARLA)
    cx: float
    cy: float
    w: float           # yol boyunca
    d: float           # derinlik
    ryaw: float        # dikdörtgenin açısı
    kind: str = "bina"


def _pivot(size, cx, cy, ground_z, yaw_deg, scale):
    """Modelin sınır kutusu merkezi (cx, cy) ye, tabanı ground_z'ye gelsin diye aktör konumu."""
    _, _, _, ox, oy, oz = size
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    x = cx - (ox * c - oy * s) * scale
    y = cy - (ox * s + oy * c) * scale
    return x, y, ground_z - oz * scale


# ---------------------------------------------------------------- yerleşim
class Occupancy:
    """Basit çakışma ızgarası: döndürülmüş dikdörtgenleri dairelerle yaklaşık tutar."""

    def __init__(self, cell=20.0):
        self.cell, self.g = cell, {}

    def _keys(self, x, y):
        gx, gy = int(x // self.cell), int(y // self.cell)
        for i in (gx - 1, gx, gx + 1):
            for j in (gy - 1, gy, gy + 1):
                yield (i, j)

    def free(self, x, y, r, k=0.9):
        for key in self._keys(x, y):
            for (ox, oy, orr) in self.g.get(key, ()):
                if math.hypot(x - ox, y - oy) < (r + orr) * k:
                    return False
        return True

    def add(self, x, y, r):
        self.g.setdefault((int(x // self.cell), int(y // self.cell)), []).append((x, y, r))

    def add_rect(self, cx, cy, w, d, yaw_deg):
        """Uzun dikdörtgeni birkaç daireyle kaplar."""
        a = math.radians(yaw_deg)
        n = max(1, int(round(max(w, d) / max(1.0, min(w, d)))))
        long_is_w = w >= d
        L, S = (w, d) if long_is_w else (d, w)
        for i in range(n):
            t = -L / 2 + L * (i + 0.5) / n
            u, v = (t, 0) if long_is_w else (0, t)
            self.add(cx + u * math.cos(a) - v * math.sin(a), cy + u * math.sin(a) + v * math.cos(a),
                     math.hypot(L / n, S) / 2)


def _rect_hits_road(world_map, cx, cy, w, d, yaw_deg, margin=0.6):
    import carla
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    for fu in (-0.5, -0.25, 0, 0.25, 0.5):
        for fv in (-0.5, 0, 0.5):
            u, v = fu * (w + 2 * margin), fv * (d + 2 * margin)
            loc = carla.Location(x=cx + u * c - v * s, y=cy + u * s + v * c, z=0)
            if world_map.get_waypoint(loc, project_to_road=False,
                                      lane_type=carla.LaneType.Driving) is not None:
                return True
    return False


class Dresser:
    def __init__(self, world, world_map, elev=None, seed=11):
        self.world, self.map, self.elev = world, world_map, elev
        self.rng = random.Random(seed)
        paths = [b[0] for b in BUILDINGS] + TREES + BUSHES + [GROUND_CUBE]
        self.size = mesh_sizes(world, paths)
        self.blds = [b for b in BUILDINGS if b[0] in self.size]
        self.trees = [t for t in TREES if t in self.size]
        self.bushes = [t for t in BUSHES if t in self.size]
        self.occ = Occupancy()
        self.placed: list[Placed] = []
        self.reserved: list[tuple[float, float, float]] = []      # (x, y, r) boş kalacak yerler

    def reserve(self, x, y, r):
        self.reserved.append((x, y, r))
        self.occ.add(x, y, r)

    def ground_z(self, x, y, fallback):
        if self.elev is None:
            return fallback
        return float(self.elev.at(x, -y))

    # --------------------------------------------------- binalar
    def _footprint(self, b):
        sx, sy, h = self.size[b[0]][:3]
        front = b[1]
        return (sx, sy, h) if front == 90 else (sy, sx, h)   # (cephe genişliği, derinlik, yükseklik)

    def _yaw_facing(self, front_local, toward_yaw):
        """Ön cephe `toward_yaw` yönüne baksın diye model açısı."""
        return toward_yaw - front_local

    def osm_buildings(self, boxes) -> list:
        """Gerçek OSM bina izlerini ölçüsüne uyan modelle doldurur.
        Uymayanlar (cami, çok büyük yapılar) kutu olarak kalsın diye geri döndürülür."""
        leftover = []
        for b in boxes:
            (cx, cy), w, d = b["center"], b["w"], b["d"]
            yaw = b["cubes"][0][4] if b["cubes"] else 0.0
            if w * d > 700 or b.get("height", 9) > 30:
                leftover.append(b)
                continue
            best = None
            for cand in self.blds:
                fw, fd, fh = self._footprint(cand)
                for rot, (W, D) in ((0, (w, d)), (90, (d, w))):
                    sc = min(W / fw, D / fd)
                    if not 0.6 <= sc <= 1.35:
                        continue
                    fill = (fw * sc * fd * sc) / (W * D)
                    hscore = 1 - min(1, abs(fh * sc - b.get("height", 12)) / 15)
                    score = fill + 0.5 * hscore + self.rng.random() * 0.15
                    if best is None or score > best[0]:
                        best = (score, cand, sc, rot)
            if best is None:
                leftover.append(b)
                continue
            _, cand, sc, rot = best
            gz = b["cubes"][0][2] - b["cubes"][0][3] / 2 if b["cubes"] else self.ground_z(cx, cy, 0)
            gz = min(gz + 1.0, self.ground_z(cx, cy, gz + 1.0))      # küpler 1 m gömülüydü
            myaw = yaw + rot - cand[1] + 90 + (180 if self.rng.random() < 0.5 else 0)
            self._put(cand[0], cx, cy, gz, myaw, sc, w, d, yaw, "osm")
            self.occ.add_rect(cx, cy, w, d, yaw)
        return leftover

    def _put(self, path, cx, cy, gz, yaw, sc, w, d, ryaw, kind):
        x, y, z = _pivot(self.size[path], cx, cy, gz - 0.15, yaw, sc)
        self.placed.append(Placed(path, x, y, z, yaw, sc, cx, cy, w, d, ryaw, kind))

    def street_buildings(self, near_pts=None, radius=320.0, setback=3.6, max_n=900):
        """Her yolun sağ yakası boyunca, cephesi yola dönük binalar dizer."""
        import carla
        near = None
        if near_pts:
            near = np.array([(p.x, p.y) for p in near_pts[::4]])
        topo = [a for a, _ in self.map.get_topology() if not a.is_junction]
        self.rng.shuffle(topo)
        apt_w = [b for b in self.blds if b[3] == "apartman"]
        ev_w = [b for b in self.blds if b[3] == "ev"]
        n = 0
        seen = set()
        for start in topo:
            key = (start.road_id, start.lane_id)
            if key in seen:
                continue
            seen.add(key)
            r = start.get_right_lane()
            if r is not None and r.lane_type == carla.LaneType.Driving and (r.lane_id > 0) == (start.lane_id > 0):
                continue                                   # en sağ şerit değil
            wp = start
            s_gap = self.rng.uniform(2, 8)
            wps = [wp] + wp.next_until_lane_end(1.0)
            i = int(s_gap)
            while i < len(wps) - 2 and n < max_n:
                w0 = wps[i]
                loc = w0.transform.location
                if near is not None and np.min(np.hypot(near[:, 0] - loc.x, near[:, 1] - loc.y)) > radius:
                    i += 10
                    continue
                pool = apt_w if self.rng.random() < 0.62 else ev_w
                cand = self.rng.choices(pool, weights=[b[2] for b in pool])[0]
                fw, fd, fh = self._footprint(cand)
                sc = self.rng.uniform(0.85, 1.1)
                if cand[0].endswith("SM_Block05.SM_Block05"):
                    sc = self.rng.uniform(0.62, 0.75)          # 8 kat çok yüksek, 5-6 kata indir
                W, D = fw * sc, fd * sc
                mid = min(len(wps) - 1, i + int(W / 2))
                wm = wps[mid]
                if any(x.is_junction for x in wm.next(8.0) + wm.previous(8.0)) or mid + int(W / 2) >= len(wps):
                    i += 4
                    continue
                tf = wm.transform
                rv = tf.get_right_vector()
                off = wm.lane_width / 2 + setback + D / 2
                cx, cy = tf.location.x + rv.x * off, tf.location.y + rv.y * off
                ryaw = tf.rotation.yaw
                rad = math.hypot(W, D) / 2
                if not self.occ.free(cx, cy, rad * 0.8) or _rect_hits_road(self.map, cx, cy, W, D, ryaw):
                    i += 3
                    continue
                gz = min(tf.location.z, self.ground_z(cx, cy, tf.location.z))
                toward_road = ryaw - 90                    # sağ yakadaki binanın yola bakan yönü
                self._put(cand[0], cx, cy, gz, self._yaw_facing(cand[1], toward_road), sc, W, D, ryaw,
                          cand[3])
                self.occ.add_rect(cx, cy, W, D, ryaw)
                n += 1
                i += int(W + self.rng.uniform(1.5, 5.0))
        return n

    # --------------------------------------------------- ağaç ve çalı
    def street_trees(self, near_pts=None, radius=300.0, every=(9, 20), max_n=700):
        import carla
        near = np.array([(p.x, p.y) for p in near_pts[::4]]) if near_pts else None
        n = 0
        for wp in self.map.generate_waypoints(4.0):
            if n >= max_n:
                break
            if wp.is_junction:
                continue
            r = wp.get_right_lane()
            if r is not None and r.lane_type == carla.LaneType.Driving and (r.lane_id > 0) == (wp.lane_id > 0):
                continue
            if self.rng.random() > 4.0 / self.rng.uniform(*every):
                continue
            loc = wp.transform.location
            if near is not None and np.min(np.hypot(near[:, 0] - loc.x, near[:, 1] - loc.y)) > radius:
                continue
            if any(x.is_junction for x in wp.next(6.0) + wp.previous(6.0)):
                continue
            rv = wp.transform.get_right_vector()
            off = wp.lane_width / 2 + self.rng.uniform(1.4, 2.0)
            x, y = loc.x + rv.x * off, loc.y + rv.y * off
            if not self.occ.free(x, y, 1.6, k=1.0):
                continue
            path = self.rng.choice(self.trees)
            sc = self.rng.uniform(0.8, 1.15)
            gz = min(loc.z, self.ground_z(x, y, loc.z))
            self._put(path, x, y, gz + 0.1, self.rng.uniform(0, 360), sc, 1.2, 1.2, 0, "agac")
            self.occ.add(x, y, 1.2)
            n += 1
        # bahçe çalıları: binaların yan boşluklarına
        for p in list(self.placed):
            if p.kind not in ("ev",) or self.rng.random() < 0.4:
                continue
            a = math.radians(p.ryaw)
            for side in (-1, 1):
                u = side * (p.w / 2 + 1.0)
                x, y = p.cx + u * math.cos(a), p.cy + u * math.sin(a)
                if self.occ.free(x, y, 0.8, k=1.0):
                    path = self.rng.choice(self.bushes)
                    self._put(path, x, y, self.ground_z(x, y, p.z), self.rng.uniform(0, 360), 1.0,
                              1, 1, 0, "cali")
        return n

    # --------------------------------------------------- zemin
    def ground_tiles(self, center_pts, radius=210.0, tile=16.0) -> list:
        """Arazi eğimini izleyen zemin karoları (GroundCube, üstü yol yüzeyinin biraz altında)."""
        if self.elev is None:
            return []
        pts = np.array([(p.x, p.y) for p in center_pts[::3]])
        x0, y0 = pts.min(0) - radius
        x1, y1 = pts.max(0) + radius
        out = []
        size = tile * 1.04                       # komşularla hafif bindirme: aralık kalmasın
        for gx in np.arange(x0, x1, tile):
            for gy in np.arange(y0, y1, tile):
                cx, cy = gx + tile / 2, gy + tile / 2
                if np.min(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)) > radius:
                    continue
                zc = self.ground_z(cx, cy, 0)
                dzx = (self.ground_z(cx + 4, cy, 0) - self.ground_z(cx - 4, cy, 0)) / 8
                dzy = (self.ground_z(cx, cy + 4, 0) - self.ground_z(cx, cy - 4, 0)) / 8
                pitch = math.degrees(math.atan(dzx))      # +x yönünde yükselme
                roll = -math.degrees(math.atan(dzy))
                out.append((cx, cy, zc - 0.14 - size / 2, size, pitch, roll))
        return out

    # --------------------------------------------------- oluştur
    def spawn(self, client, tiles=()) -> list[int]:
        import carla
        bp = self.world.get_blueprint_library().find("static.prop.mesh")
        batch = []
        for p in self.placed:
            bp.set_attribute("mesh_path", p.path)
            bp.set_attribute("scale", f"{p.scale:.3f}")
            batch.append(carla.command.SpawnActor(bp, carla.Transform(
                carla.Location(p.x, p.y, p.z), carla.Rotation(yaw=p.yaw))))
        bp.set_attribute("mesh_path", GROUND_CUBE)
        for (cx, cy, cz, size, pitch, roll) in tiles:
            bp.set_attribute("scale", f"{size:.3f}")
            batch.append(carla.command.SpawnActor(bp, carla.Transform(
                carla.Location(cx, cy, cz), carla.Rotation(pitch=pitch, roll=roll))))
        ids = []
        for i in range(0, len(batch), 400):
            for r in client.apply_batch_sync(batch[i:i + 400], False):
                if not r.error:
                    ids.append(r.actor_id)
        kinds = {}
        for p in self.placed:
            kinds[p.kind] = kinds.get(p.kind, 0) + 1
        print(f"[dünya] {kinds} · {len(tiles)} zemin karosu · {len(ids)} aktör")
        return ids

    def boxes(self) -> list[dict]:
        """MapView.add_buildings için dikdörtgenler (ağaçlar hariç)."""
        return [{"center": (p.cx, p.cy), "w": p.w, "d": p.d, "cubes": [(0, 0, 0, 0, p.ryaw)]}
                for p in self.placed if p.kind in ("ev", "apartman", "osm")]
