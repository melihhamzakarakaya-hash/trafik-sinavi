"""Gerçek haritaya yükseklik (yokuşlar) ve binalar ekleme.

* Yükseklik: SRTM 30 m sayısal yükseklik modeli (OpenTopoData, yedek: Open-Meteo)
  ızgara olarak indirilir, yumuşatılır ve her yolun OpenDRIVE <elevationProfile>'ına
  parça parça kübik eğri olarak yazılır. CARLA yol yüzeyini buna göre eğer.
* Binalar: OpenStreetMap'teki bina izleri (kat sayısı / yükseklik bilgisiyle)
  indirilir. CARLA çalışırken yeni model yükleyemediği için her bina, izini
  kaplayan dikdörtgene oturtulup motorun 1 m'lik küpleriyle örülür
  (static.prop.mesh yalnızca eşit ölçeklemeye izin veriyor).

Koordinatlar: OpenDRIVE'da x doğu, y kuzey; CARLA'da x doğu, y güney.
"""
from __future__ import annotations

import json
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

UA = {"User-Agent": "trafik-sinavi-sim/0.1"}


# --------------------------------------------------------------------------- izdüşüm
class LocalProj:
    """Enlem/boylam <-> yerel düzlem (doğu, kuzey) metre; merkez (lat0, lon0)."""

    A = 6378137.0
    E2 = 6.69437999014e-3

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        phi = math.radians(lat0)
        w = 1 - self.E2 * math.sin(phi) ** 2
        self.m_rad = self.A * (1 - self.E2) / w ** 1.5        # meridyen yarıçapı
        self.n_rad = self.A / math.sqrt(w)                      # dik yarıçap
        self.kx = self.n_rad * math.cos(phi)

    def to_en(self, lat, lon):
        lat, lon = np.asarray(lat, float), np.asarray(lon, float)
        return (self.kx * np.radians(lon - self.lon0), self.m_rad * np.radians(lat - self.lat0))

    def to_latlon(self, east, north):
        east, north = np.asarray(east, float), np.asarray(north, float)
        return (self.lat0 + np.degrees(north / self.m_rad), self.lon0 + np.degrees(east / self.kx))


def proj_from_xodr(xodr_text: str) -> LocalProj:
    import re
    m = re.search(r"\+lat_0=([-0-9.]+).*?\+lon_0=([-0-9.]+)", xodr_text[:20000], re.S)
    if not m:
        raise RuntimeError("Bu harita OSM'den üretilmemiş (geoReference yok)")
    return LocalProj(float(m.group(1)), float(m.group(2)))


# --------------------------------------------------------------------------- yükseklik
def download_elevation(bbox, out: Path, step_m: float = 30.0) -> Path:
    """Kutuyu step_m aralıklı ızgarayla örnekler, yükseklikleri .npz'ye yazar."""
    s, w, n, e = bbox
    lat_c = (s + n) / 2
    ny = max(2, int(round((n - s) * 111_320 / step_m)) + 1)
    nx = max(2, int(round((e - w) * 111_320 * math.cos(math.radians(lat_c)) / step_m)) + 1)
    lats, lons = np.linspace(s, n, ny), np.linspace(w, e, nx)
    LA, LO = np.meshgrid(lats, lons, indexing="ij")
    pts = list(zip(LA.ravel(), LO.ravel()))
    z = np.full(len(pts), np.nan)
    print(f"[yukseklik] {ny}x{nx} = {len(pts)} nokta indiriliyor...")
    for i in range(0, len(pts), 100):
        chunk = pts[i:i + 100]
        z[i:i + len(chunk)] = _fetch_heights(chunk)
        time.sleep(1.05)                     # OpenTopoData: saniyede 1 istek
    if np.isnan(z).any():
        raise RuntimeError("Bazı yükseklikler indirilemedi")
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, lats=lats, lons=lons, z=z.reshape(ny, nx))
    print(f"[yukseklik] {z.min():.1f} – {z.max():.1f} m (deniz seviyesinden)")
    return out


def _fetch_heights(pts) -> list[float]:
    locs = "|".join(f"{a:.6f},{b:.6f}" for a, b in pts)
    errors = []
    for attempt in range(3):
        try:
            url = "https://api.opentopodata.org/v1/srtm30m?" + urllib.parse.urlencode({"locations": locs})
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                d = json.load(r)
            if d.get("status") == "OK":
                return [float(x["elevation"]) for x in d["results"]]
            errors.append(str(d.get("error")))
        except (urllib.error.URLError, TimeoutError, ValueError) as ex:
            errors.append(f"opentopodata: {ex}")
        try:                                  # yedek: Copernicus 90 m
            url = "https://api.open-meteo.com/v1/elevation?" + urllib.parse.urlencode({
                "latitude": ",".join(f"{a:.6f}" for a, _ in pts),
                "longitude": ",".join(f"{b:.6f}" for _, b in pts)})
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return [float(x) for x in json.load(r)["elevation"]]
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as ex:
            errors.append(f"open-meteo: {ex}")
        time.sleep(3)
    raise RuntimeError("Yükseklik indirilemedi:\n  " + "\n  ".join(errors[-4:]))


class Elevation:
    """Yerel (doğu, kuzey) noktada zemin yüksekliği, en alçak nokta = 0 m.

    SRTM yüzeyi binaları/ağaçları da biraz içerdiği için ~60 m'lik bir
    Gauss yumuşatması uygulanır; böylece yol profilinde sahte tümsek olmaz.
    """

    def __init__(self, npz: Path, proj: LocalProj, smooth_m: float = 60.0):
        d = np.load(npz)
        self.lats, self.lons, z = d["lats"], d["lons"], d["z"].astype(float)
        step = (self.lats[1] - self.lats[0]) * 111_320
        z = _gauss(z, max(0.0, smooth_m / step / 2))
        self.z = z
        self.base = float(z.min())
        self.proj = proj

    @property
    def relief(self) -> float:
        return float(self.z.max() - self.z.min())

    def at(self, east, north):
        lat, lon = self.proj.to_latlon(east, north)
        fi = np.clip((lat - self.lats[0]) / (self.lats[1] - self.lats[0]), 0, len(self.lats) - 1.001)
        fj = np.clip((lon - self.lons[0]) / (self.lons[1] - self.lons[0]), 0, len(self.lons) - 1.001)
        i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
        ti, tj = fi - i0, fj - j0
        z = self.z
        v = (z[i0, j0] * (1 - ti) * (1 - tj) + z[i0 + 1, j0] * ti * (1 - tj)
             + z[i0, j0 + 1] * (1 - ti) * tj + z[i0 + 1, j0 + 1] * ti * tj)
        return v - self.base


def _gauss(z: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0.3:
        return z
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    zp = np.pad(z, r, mode="edge")
    zp = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 0, zp)
    return np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), 1, zp)


# --------------------------------------------------------------------------- OpenDRIVE
def _ref_line(road: ET.Element, ds: float = 2.0):
    """Yolun referans çizgisi boyunca (s, x, y) örnekleri."""
    out = []
    for g in road.find("planView").findall("geometry"):
        s0, x0, y0 = float(g.get("s")), float(g.get("x")), float(g.get("y"))
        hdg, L = float(g.get("hdg")), float(g.get("length"))
        kind = g[0]
        n = max(2, int(math.ceil(L / ds)) + 1)
        for t in np.linspace(0, L, n):
            if kind.tag == "line":
                u, v = t, 0.0
            elif kind.tag == "arc":
                k = float(kind.get("curvature"))
                u, v = (math.sin(k * t) / k, (1 - math.cos(k * t)) / k) if abs(k) > 1e-9 else (t, 0.0)
            elif kind.tag == "paramPoly3":
                p = t / L if kind.get("pRange", "normalized") == "normalized" else t
                c = {a: float(kind.get(a)) for a in ("aU", "bU", "cU", "dU", "aV", "bV", "cV", "dV")}
                u = c["aU"] + c["bU"] * p + c["cU"] * p * p + c["dU"] * p ** 3
                v = c["aV"] + c["bV"] * p + c["cV"] * p * p + c["dV"] * p ** 3
            elif kind.tag == "poly3":
                u = t
                v = sum(float(kind.get(a)) * t ** i for i, a in enumerate("abcd"))
            else:                              # spiral vb.: düz kabul et (kısa parçalar)
                u, v = t, 0.0
            ch, sh = math.cos(hdg), math.sin(hdg)
            out.append((s0 + t, x0 + u * ch - v * sh, y0 + u * sh + v * ch))
    return out


def _junction_flattened(root: ET.Element, elev: Elevation, blend_m: float = 12.0):
    """Kavşakları düzleştiren yükseklik fonksiyonu (x, y) -> z.

    Yükseklik her yolun referans çizgisinde ölçülür ve şerit boyunca yana doğru sabit
    kalır. Kavşakta bağlantı yollarının referans çizgileri birkaç metre arayla üst üste
    biner; yokuşta bu, yüzeyler arasında 20 cm'ye varan basamak demek (araç çarpar).
    Burada her kavşak tek bir yükseklikte düz tutulur, çevresindeki blend_m metrede DEM'e
    yumuşakça geçilir. Tüm yollar aynı fonksiyonu örneklediği için uçları yine buluşur."""
    groups: dict[str, list] = {}
    for road in root.iter("road"):
        j = road.get("junction", "-1")
        if j != "-1":
            groups.setdefault(j, []).extend((x, y) for _, x, y in _ref_line(road, 1.0))
    js = []
    for pts in groups.values():
        a = np.array(pts)
        c = a.mean(axis=0)
        r = float(np.hypot(*(a - c).T).max()) + 2.0
        h = float(np.mean(elev.at(a[:, 0], a[:, 1])))
        js.append((c[0], c[1], r, h))
    if not js:
        return elev.at
    J = np.array(js)

    def height(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        base = elev.at(x, y)
        d = np.hypot(x[..., None] - J[:, 0], y[..., None] - J[:, 1]) - J[:, 2]
        t = np.clip(1.0 - d / blend_m, 0.0, 1.0)
        w = t * t * (3 - 2 * t)                       # smoothstep: içeride 1, dışarıda 0
        ws = w.sum(axis=-1)
        hj = np.where(ws > 0, (w * J[:, 3]).sum(axis=-1) / np.maximum(ws, 1e-9), 0.0)
        a = np.minimum(ws, 1.0)
        return base * (1 - a) + hj * a

    return height


def add_elevation(xodr: str, elev: Elevation, seg_m: float = 10.0) -> str:
    """Her yola DEM'den yükseklik profili yazar (kübik Hermite parçaları)."""
    root = ET.fromstring(xodr)
    max_grade = 0.0
    height = _junction_flattened(root, elev)
    for road in root.iter("road"):
        L = float(road.get("length"))
        pts = _ref_line(road)
        S = np.array([p[0] for p in pts])
        Z = height(np.array([p[1] for p in pts]), np.array([p[2] for p in pts]))
        n = max(1, int(math.ceil(L / seg_m)))
        knots = np.linspace(0, L, n + 1)
        zk = np.interp(knots, S, Z)
        # Uçlardaki eğimi komşu yollarla uyumlu olsun diye DEM'den (yoldan bağımsız) al
        mk = np.gradient(zk, knots) if n > 1 else np.array([(zk[1] - zk[0]) / max(L, 1e-6)] * 2)
        max_grade = max(max_grade, float(np.abs(mk).max()))
        prof = road.find("elevationProfile")
        if prof is None:
            prof = ET.Element("elevationProfile")
            road.insert(list(road).index(road.find("planView")) + 1, prof)
        for e in list(prof):
            prof.remove(e)
        for i in range(n):
            h = knots[i + 1] - knots[i]
            z0, z1, m0, m1 = zk[i], zk[i + 1], mk[i], mk[i + 1]
            c = (3 * (z1 - z0) / h - 2 * m0 - m1) / h
            d = (m0 + m1 - 2 * (z1 - z0) / h) / (h * h)
            ET.SubElement(prof, "elevation", s=f"{knots[i]:.4f}", a=f"{z0:.4f}", b=f"{m0:.6f}",
                          c=f"{c:.8f}", d=f"{d:.10f}")
    print(f"[yukseklik] yollara işlendi · bölgedeki fark {elev.relief:.1f} m · en dik yer %{max_grade * 100:.1f}")
    return ET.tostring(root, encoding="unicode")


# --------------------------------------------------------------------------- binalar
def buildings_from_osm(osm_path: Path) -> list[dict]:
    """.osm XML dosyasındaki bina izleri (dosya OSM API'sinden geldiyse binaları da içerir)."""
    root = ET.parse(osm_path).getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    blds = []
    for way in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in way.findall("tag")}
        if "building" not in tags:
            continue
        pts = [list(nodes[nd.get("ref")]) for nd in way.findall("nd") if nd.get("ref") in nodes]
        if len(pts) >= 4:
            blds.append({"id": int(way.get("id")), "tags": tags, "pts": pts})
    return blds


def download_buildings(bbox, out: Path, overpass_urls: list[str], osm_path: Path | None = None) -> Path:
    if osm_path is not None:
        blds = buildings_from_osm(osm_path)
        if blds:
            out.write_text(json.dumps(blds), encoding="utf-8")
            print(f"[bina] {len(blds)} bina (harita dosyasından)")
            return out
    s, w, n, e = bbox
    q = f'[out:json][timeout:90];(way["building"]({s},{w},{n},{e}););out tags geom;'
    data = urllib.parse.urlencode({"data": q}).encode()
    errors = []
    for attempt in range(1):
        for url in overpass_urls:
            try:
                req = urllib.request.Request(url, data=data, headers=UA)
                with urllib.request.urlopen(req, timeout=120) as r:
                    d = json.load(r)
                blds = []
                for el in d.get("elements", []):
                    g = el.get("geometry") or []
                    if len(g) >= 4:
                        blds.append({"id": el["id"], "tags": el.get("tags", {}),
                                     "pts": [[p["lat"], p["lon"]] for p in g]})
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(blds), encoding="utf-8")
                print(f"[bina] {len(blds)} bina indirildi")
                return out
            except (urllib.error.URLError, TimeoutError, ValueError) as ex:
                errors.append(f"{url.split('/')[2]}: {ex}")
        time.sleep(5)
    raise RuntimeError("Binalar indirilemedi:\n  " + "\n  ".join(errors))


def building_height(tags: dict) -> float:
    """OSM etiketlerinden bina yüksekliği (m). Bilgi yoksa türüne göre tahmin."""
    for key in ("height", "building:height"):
        try:
            return max(2.5, float(str(tags[key]).replace("m", "").replace(",", ".").strip()))
        except (KeyError, ValueError):
            pass
    try:
        levels = float(tags.get("building:levels", ""))
        return 3.0 * levels + 1.0
    except ValueError:
        pass
    kind = tags.get("building", "yes")
    return {"house": 6.0, "detached": 6.0, "garage": 3.0, "garages": 3.0, "shed": 3.0,
            "roof": 4.0, "kiosk": 3.0, "industrial": 8.0, "warehouse": 8.0, "mosque": 12.0,
            "school": 10.0, "apartments": 13.0, "commercial": 10.0, "retail": 6.0,
            "hut": 3.0, "construction": 6.0}.get(kind, 9.0)


# Konya cephe renkleri (bej, krem, açık turuncu, gri); bina kimliğine göre sabit
FACADE_COLORS = [(222, 205, 178), (235, 225, 205), (214, 180, 150), (200, 200, 195),
                 (230, 210, 170), (190, 160, 135), (240, 236, 228), (205, 190, 170)]


def _min_rect(xy: np.ndarray):
    """Noktaları kapsayan en küçük alanlı dikdörtgen: (merkez, genişlik, derinlik, açı)."""
    from_hull = _convex_hull(xy)
    best = None
    for i in range(len(from_hull)):
        p, q = from_hull[i], from_hull[(i + 1) % len(from_hull)]
        ang = math.atan2(q[1] - p[1], q[0] - p[0])
        c, s = math.cos(ang), math.sin(ang)
        R = np.array([[c, s], [-s, c]])
        r = xy @ R.T
        lo, hi = r.min(0), r.max(0)
        area = (hi - lo).prod()
        if best is None or area < best[0]:
            mid = (lo + hi) / 2
            center = mid @ R                    # geri döndür
            best = (area, center, hi[0] - lo[0], hi[1] - lo[1], ang)
    return best[1:]


def _convex_hull(pts: np.ndarray) -> np.ndarray:
    P = sorted(map(tuple, np.unique(np.round(pts, 3), axis=0)))
    if len(P) < 3:
        return np.array(P)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, up = [], []
    for p in P:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0:
            lo.pop()
        lo.append(p)
    for p in reversed(P):
        while len(up) >= 2 and cross(up[-2], up[-1], p) <= 0:
            up.pop()
        up.append(p)
    return np.array(lo[:-1] + up[:-1])


def building_boxes(blds_json: Path, proj: LocalProj, elev: Elevation | None,
                   max_cubes: int = 40):
    """Her bina için küp listesi: [(x, y, z_merkez, kenar, yaw_derece, renk), ...] (CARLA koordinatı)."""
    blds = json.loads(Path(blds_json).read_text(encoding="utf-8"))
    out = []
    for b in blds:
        lat = np.array([p[0] for p in b["pts"]])
        lon = np.array([p[1] for p in b["pts"]])
        E, N = proj.to_en(lat, lon)
        xy = np.stack([E, N], 1)
        if len(np.unique(np.round(xy, 2), axis=0)) < 3:
            continue
        (cx, cy), w, d, ang = _min_rect(xy)
        if w < 1.5 or d < 1.5:
            continue
        H = building_height(b["tags"])
        ground = float(elev.at(cx, cy)) if elev else 0.0
        z_bot, z_top = ground - 1.0, ground + H          # 1 m gömülü: eğimde havada kalmasın
        size = max(2.0, min(w, d, z_top - z_bot))
        nu, nv, nz = (max(1, math.ceil(L / size - 1e-6)) for L in (w, d, z_top - z_bot))
        while nu * nv * nz > max_cubes:                  # çok büyük binada küpü büyüt
            size *= 1.25
            nu, nv, nz = (max(1, math.ceil(L / size - 1e-6)) for L in (w, d, z_top - z_bot))
        color = FACADE_COLORS[b["id"] % len(FACADE_COLORS)]
        c, s = math.cos(ang), math.sin(ang)
        cubes = []
        for i in range(nu):
            u = _spread(i, nu, w, size)
            for j in range(nv):
                v = _spread(j, nv, d, size)
                e_, n_ = cx + u * c - v * s, cy + u * s + v * c
                for k in range(nz):
                    z = z_bot + size / 2 + (0 if nz == 1 else k * (z_top - z_bot - size) / (nz - 1))
                    # OpenDRIVE(doğu, kuzey) -> CARLA(x, y=-kuzey); yaw da ters döner
                    cubes.append((e_, -n_, z, size, -math.degrees(ang)))
        out.append({"id": b["id"], "height": H, "w": w, "d": d, "center": (cx, -cy),
                    "color": color, "cubes": cubes})
    return out


def _spread(i: int, n: int, L: float, size: float) -> float:
    """n küpü L boyuna, uçlar tam kenara gelecek şekilde (gerekirse üst üste) diz."""
    if n == 1:
        return 0.0
    return -L / 2 + size / 2 + i * (L - size) / (n - 1)


def spawn_buildings(client, world, boxes, world_map=None, road_margin: float = 0.5):
    """Bina küplerini topluca oluşturur. Yolun üstüne taşan binalar atlanır.
    Dönüş: (aktör kimlikleri, yerleştirilen binalar)."""
    import carla
    bp = world.get_blueprint_library().find("static.prop.mesh")
    bp.set_attribute("mesh_path", "/Engine/BasicShapes/Cube.Cube")
    batch, skipped, kept = [], 0, []
    for b in boxes:
        if world_map is not None and _overlaps_road(world_map, b, road_margin):
            skipped += 1
            continue
        kept.append(b)
        for (x, y, z, size, yaw) in b["cubes"]:
            bp.set_attribute("scale", f"{size:.3f}")
            # Küpün pivotu ortada (1 m kenar)
            tf = carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=yaw))
            batch.append(carla.command.SpawnActor(bp, tf))
    ids = []
    for i in range(0, len(batch), 500):
        for r in client.apply_batch_sync(batch[i:i + 500], False):
            if not r.error:
                ids.append(r.actor_id)
    print(f"[bina] {len(boxes) - skipped} bina, {len(ids)} parça yerleştirildi"
          + (f" · yolla çakışan {skipped} bina atlandı" if skipped else ""))
    return ids, kept


def _overlaps_road(world_map, b, margin: float) -> bool:
    import carla
    (cx, cy), w, d = b["center"], b["w"], b["d"]
    cubes = b["cubes"]
    yaw = math.radians(cubes[0][4]) if cubes else 0.0
    c, s = math.cos(yaw), math.sin(yaw)
    for fu in (-0.5, -0.25, 0, 0.25, 0.5):
        for fv in (-0.5, -0.25, 0, 0.25, 0.5):
            u, v = fu * (w - 2 * margin), fv * (d - 2 * margin)
            loc = carla.Location(x=cx + u * c - v * s, y=cy + u * s + v * c, z=0)
            wp = world_map.get_waypoint(loc, project_to_road=False,
                                        lane_type=carla.LaneType.Driving)
            if wp is not None:
                return True
    return False


# ---------------------------------------------------------------- otomatik evler
def fill_houses(world_map, existing=(), near=None, radius: float = 300.0,
                spacing: float = 15.0, setback: float = 3.0, max_houses: int = 700,
                seed: int = 7, max_cubes: int = 12):
    """OSM'de bina olmayan yol kenarlarına konut dizer (Konya mahallesi: 1-5 katlı).

    Her yolun iki yakasına (en sağdaki şeridin dışına, kaldırım payı bırakarak)
    `spacing` aralıkla ev kutusu koyar. Kavşak ağızları, yolla çakışanlar ve
    `existing` (gerçek OSM binaları) ile üst üste binenler atlanır.
    `near`: CARLA noktaları; verilirse yalnızca bunlara `radius` m yakın yerlere ev konur.
    Dönüş building_boxes ile aynı biçimde liste (spawn_buildings / MapView kullanabilir).
    """
    import carla
    near_xy = None
    if near:
        near_xy = np.array([(p.x, p.y) for p in near[::5]], float)
    taken = [(b["center"][0], b["center"][1], max(b["w"], b["d"]) / 2) for b in existing]
    grid: dict = {}
    for t in taken:
        grid.setdefault((int(t[0] // 20), int(t[1] // 20)), []).append(t)

    def free(x, y, r):
        gx, gy = int(x // 20), int(y // 20)
        for i in range(gx - 1, gx + 2):
            for j in range(gy - 1, gy + 2):
                for (ox, oy, orr) in grid.get((i, j), ()):
                    if math.hypot(x - ox, y - oy) < (r + orr) * 0.85:
                        return False
        return True

    def near_junction(wp, d=7.0):
        for nxt in wp.next(d) + wp.previous(d):
            if nxt.is_junction:
                return True
        return wp.is_junction

    out = []
    wps = world_map.generate_waypoints(spacing)
    rng0 = random.Random(seed)
    rng0.shuffle(wps)
    for wp in wps:
        if len(out) >= max_houses:
            break
        if wp.lane_type != carla.LaneType.Driving:
            continue
        r = wp.get_right_lane()            # yalnızca en sağ şeritten dışarı bak
        if r is not None and r.lane_type == carla.LaneType.Driving and (r.lane_id > 0) == (wp.lane_id > 0):
            continue
        loc = wp.transform.location
        if near_xy is not None and np.min(np.hypot(near_xy[:, 0] - loc.x, near_xy[:, 1] - loc.y)) > radius:
            continue
        if near_junction(wp):
            continue
        rng = random.Random(hash((round(loc.x), round(loc.y), seed)))
        w = rng.uniform(9.0, 13.0)                 # yol boyunca
        d = rng.uniform(9.0, 13.0)                 # derinlik
        floors = rng.choices([1, 2, 3, 4, 5], weights=[2, 4, 4, 3, 1])[0]
        H = floors * 3.0 + 0.6
        rv = wp.transform.get_right_vector()
        off = wp.lane_width / 2 + setback + d / 2
        cx, cy = loc.x + rv.x * off, loc.y + rv.y * off
        rad = max(w, d) / 2
        if not free(cx, cy, rad):
            continue
        yaw = wp.transform.rotation.yaw
        box = {"id": -(len(out) + 1), "height": H, "w": w, "d": d, "center": (cx, cy),
               "color": FACADE_COLORS[rng.randrange(len(FACADE_COLORS))], "cubes": [(0, 0, 0, 0, yaw)]}
        if _overlaps_road(world_map, _grow(box, 1.0), 0.0):
            continue
        z_bot, z_top = loc.z - 1.0, loc.z + H
        box["cubes"] = _rect_cubes(cx, cy, w, d, yaw, z_bot, z_top, max_cubes)
        out.append(box)
        t = (cx, cy, rad)
        grid.setdefault((int(cx // 20), int(cy // 20)), []).append(t)
    print(f"[ev] {len(out)} ev üretildi (OSM'de olmayan yapılar)")
    return out


def _grow(box, m):
    b = dict(box)
    b["w"], b["d"] = box["w"] + 2 * m, box["d"] + 2 * m
    return b


def _rect_cubes(cx, cy, w, d, yaw_deg, z_bot, z_top, max_cubes):
    """CARLA koordinatında döndürülmüş dikdörtgen kutuyu küplerle doldurur."""
    size = max(2.0, min(w, d, z_top - z_bot))
    nu, nv, nz = (max(1, math.ceil(L / size - 1e-6)) for L in (w, d, z_top - z_bot))
    while nu * nv * nz > max_cubes:
        size *= 1.25
        nu, nv, nz = (max(1, math.ceil(L / size - 1e-6)) for L in (w, d, z_top - z_bot))
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    cubes = []
    for i in range(nu):
        u = _spread(i, nu, w, size)
        for j in range(nv):
            v = _spread(j, nv, d, size)
            for k in range(nz):
                z = z_bot + size / 2 + (0 if nz == 1 else k * (z_top - z_bot - size) / (nz - 1))
                cubes.append((cx + u * c - v * s, cy + u * s + v * c, z, size, yaw_deg))
    return cubes
