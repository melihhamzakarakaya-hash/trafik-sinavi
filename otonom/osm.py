"""Gerçek dünya yollarını CARLA'ya getirme: OpenStreetMap -> OpenDRIVE -> simülatör.

Akış:
  1. download_osm()     Overpass API'den bir bölgenin yol verisini (.osm) indirir
  2. osm_to_xodr()      CARLA'nın Osm2Odr çeviricisiyle OpenDRIVE (.xodr) üretir
  3. load_xodr_world()  .xodr dosyasını simülatörde dünya olarak açar

Google Haritalar'dan aldığın enlem/boylam noktalarını simülatör koordinatına
çevirmek için GeoProjector kullanılır (sağ tık -> koordinatı kopyala).

Yokuşlar (yükseklik verisi) ve binalar otonom/terrain.py'de eklenir:
harita dosyasının yanında <ad>_yukseklik.npz ve <ad>_binalar.json varsa kullanılır.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import carla
import numpy as np

# Ana sunucu meşgulse sırayla yedekler denenir
OVERPASS_URLS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]

# Arabaların gidebildiği OSM yol türleri
DRIVABLE = [
    "motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link",
    "secondary", "secondary_link", "tertiary", "tertiary_link", "unclassified",
    "residential", "living_street", "service",
]


def bbox_around(lat: float, lon: float, radius_m: float) -> tuple[float, float, float, float]:
    """Merkez nokta + yarıçaptan (güney, batı, kuzey, doğu) kutusu."""
    dlat = radius_m / 111_320.0
    dlon = radius_m / (111_320.0 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def download_osm(bbox: tuple[float, float, float, float], out: Path,
                 timeout: float = 120.0) -> Path:
    """Kutudaki araç yollarını (düğümleri ve trafik ışıklarıyla) .osm olarak indirir."""
    s, w, n, e = bbox
    types = "|".join(DRIVABLE)
    query = (f'[out:xml][timeout:90];'
             f'(way["highway"~"^({types})$"]({s},{w},{n},{e}););'
             f'(._;>;);out body;')
    data = urllib.parse.urlencode({"data": query}).encode()
    body, errors = None, []
    for attempt in range(1):
        for url in OVERPASS_URLS:
            req = urllib.request.Request(url, data=data,
                                         headers={"User-Agent": "trafik-sinavi-sim/0.1"})
            try:
                with urllib.request.urlopen(req, timeout=min(timeout, 45)) as r:
                    body = r.read()
                break
            except (urllib.error.URLError, TimeoutError) as ex:
                errors.append(f"{url.split('/')[2]}: {ex}")
        if body is not None:
            break
        time.sleep(5)
    if body is None:                     # yedek: OSM'nin kendi API'si (her şey tek dosyada)
        url = f"https://api.openstreetmap.org/api/0.6/map?bbox={w},{s},{e},{n}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "trafik-sinavi-sim/0.1"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                body = r.read()
            print("[osm] Overpass cevap vermedi, OpenStreetMap API'sinden indirildi")
        except (urllib.error.URLError, TimeoutError) as ex:
            errors.append(f"api.openstreetmap.org: {ex}")
    if body is None:
        raise RuntimeError("OSM indirilemedi:\n  " + "\n  ".join(errors))
    if b"<way" not in body:
        raise RuntimeError("Bu bölgede yol bulunamadı (kutu çok küçük ya da yanlış olabilir)")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(body)
    return out


def elevation_path(osm_path: Path) -> Path:
    return Path(osm_path).with_name(Path(osm_path).stem + "_yukseklik.npz")


def buildings_path(osm_path: Path) -> Path:
    return Path(osm_path).with_name(Path(osm_path).stem + "_binalar.json")


def osm_to_xodr(osm_path: Path, xodr_path: Path, lane_width: float = 3.5,
                traffic_lights: bool = True, all_junctions_lights: bool = False) -> Path:
    """OSM yol verisini CARLA'nın okuyabildiği OpenDRIVE formatına çevirir."""
    osm_text = osm_path.read_text(encoding="utf-8")
    lat0, lon0 = _osm_center(osm_text)
    # Bölgenin merkezine oturan projeksiyon: CARLA'da (0,0) = bölge merkezi.
    # Kaydırma kapalı ki koordinatlar enlem/boylama birebir bağlı kalsın.
    proj = (f"+proj=tmerc +lat_0={lat0:.7f} +lon_0={lon0:.7f} +k=1 +x_0=0 +y_0=0 "
            f"+ellps=WGS84 +units=m +no_defs")
    settings = carla.Osm2OdrSettings()
    settings.set_osm_way_types(DRIVABLE)
    settings.default_lane_width = lane_width
    settings.generate_traffic_lights = traffic_lights
    settings.all_junctions_with_traffic_lights = all_junctions_lights
    settings.proj_string = proj
    settings.center_map = False
    settings.use_offsets = False
    xodr = carla.Osm2Odr.convert(osm_text, settings)
    if "<road " not in xodr:
        raise RuntimeError("Çeviri sonucu boş: OSM dosyasında araç yolu yok")
    xodr = fix_xodr(xodr, proj)
    dem = elevation_path(osm_path)
    if dem.exists():
        from otonom.terrain import Elevation, LocalProj, add_elevation
        xodr = add_elevation(xodr, Elevation(dem, LocalProj(lat0, lon0)))
    xodr_path.parent.mkdir(parents=True, exist_ok=True)
    xodr_path.write_text(xodr, encoding="utf-8")
    return xodr_path


def _osm_center(osm_text: str) -> tuple[float, float]:
    lats = [float(m) for m in re.findall(r'<node [^>]*lat="([-0-9.]+)"', osm_text)]
    lons = [float(m) for m in re.findall(r'<node [^>]*lon="([-0-9.]+)"', osm_text)]
    if not lats:
        raise RuntimeError("OSM dosyasında düğüm yok")
    return (min(lats) + max(lats)) / 2, (min(lons) + max(lons)) / 2


def fix_xodr(xodr: str, proj: str) -> str:
    """Çeviricinin ürettiği, CARLA sunucusunu çökerten kusurları düzeltir.

    * Yol nesneleri/işaretleri bazen yolun bitişinden birkaç mm ileride
      konumlanıyor (s > uzunluk); sunucu "s <= road->GetLength()" ile çöküyor.
      Bunları yolun içine çekiyoruz.
    * geoReference'a merkez enlem/boylamı yazıyoruz; CARLA'nın konum <-> enlem/
      boylam çevirisi bunu okuyor.
    """
    root = ET.fromstring(xodr)
    fixed = 0
    for road in root.iter("road"):
        length = float(road.get("length"))
        for tag in ("object", "signal", "signalReference", "laneSection", "laneOffset",
                    "elevation", "superelevation", "crossfall", "shape", "type"):
            for e in road.iter(tag):
                s = e.get("s")
                if s is not None and float(s) > length:
                    e.set("s", f"{max(0.0, length - 0.01):.8f}")
                    fixed += 1
    header = root.find("header")
    if header is not None:
        geo = header.find("geoReference")
        if geo is None:
            geo = ET.SubElement(header, "geoReference")
        geo.text = proj
    if fixed:
        print(f"[osm] {fixed} hatalı konum düzeltildi")
    return ET.tostring(root, encoding="unicode")


def load_xodr_world(client: carla.Client, xodr_path: str | Path,
                    pedestrians: bool = True) -> carla.World:
    """OpenDRIVE dosyasını simülatörde açar (yollar için otomatik 3B zemin üretilir).

    pedestrians=False: yaya navigasyonu üretilmez. Sunucu bunun için RecastBuilder
    başlatıyor; o süreç dakikalarca tam bir işlemci çekirdeğini meşgul ediyor."""
    text = Path(xodr_path).read_text(encoding="utf-8")
    params = carla.OpendriveGenerationParameters(
        vertex_distance=2.0,
        max_road_length=500.0,
        wall_height=0.0,            # yol kenarına duvar koyma
        additional_width=0.6,       # şerit dışına biraz pay
        smooth_junctions=True,
        enable_mesh_visibility=True,
        enable_pedestrian_navigation=pedestrians,
    )
    return client.generate_opendrive_world(text, params)


class GeoProjector:
    """Enlem/boylam <-> CARLA koordinatı.

    OSM'den ürettiğimiz haritalarda geoReference'taki merkez (lat_0, lon_0)
    okunur ve WGS84 elipsoidinin o enlemdeki yarıçaplarıyla yerel düzleme
    izdüşüm yapılır (birkaç km içinde hata cm düzeyinde). CARLA'nın kendi
    transform_to_geolocation fonksiyonu farklı bir formül kullandığı için
    gerçek haritalarda onlarca metre kayıyor; onu sadece CARLA şehirlerinde
    yedek olarak kullanıyoruz.
    """

    A = 6378137.0
    E2 = 6.69437999014e-3

    def __init__(self, world_map: carla.Map):
        self.map = world_map
        m = re.search(r"\+lat_0=([-0-9.]+).*?\+lon_0=([-0-9.]+)", world_map.to_opendrive()[:5000], re.S)
        if m:
            self.lat0, self.lon0 = float(m.group(1)), float(m.group(2))
            phi = math.radians(self.lat0)
            w = 1 - self.E2 * math.sin(phi) ** 2
            self.m_rad = self.A * (1 - self.E2) / w ** 1.5        # meridyen yarıçapı
            self.n_rad = self.A / math.sqrt(w)                      # dik yarıçap
            self.coef = None
        else:
            pts = [wp.transform.location for wp in world_map.generate_waypoints(50.0)][:400]
            geo = [world_map.transform_to_geolocation(p) for p in pts]
            A = np.array([[g.latitude, g.longitude, 1.0] for g in geo])
            X = np.array([[p.x, p.y] for p in pts])
            self.coef, *_ = np.linalg.lstsq(A, X, rcond=None)

    def to_location(self, lat: float, lon: float, z: float = 0.5) -> carla.Location:
        if self.coef is not None:
            x, y = np.array([lat, lon, 1.0]) @ self.coef
            return carla.Location(float(x), float(y), z)
        x = self.n_rad * math.cos(math.radians(self.lat0)) * math.radians(lon - self.lon0)
        north = self.m_rad * math.radians(lat - self.lat0)
        return carla.Location(x, -north, z)                 # CARLA'da y güneye bakar

    def to_latlon(self, loc: carla.Location) -> tuple[float, float]:
        if self.coef is not None:
            g = self.map.transform_to_geolocation(loc)
            return g.latitude, g.longitude
        lat = self.lat0 + math.degrees(-loc.y / self.m_rad)
        lon = self.lon0 + math.degrees(loc.x / (self.n_rad * math.cos(math.radians(self.lat0))))
        return lat, lon


def parse_latlon(text: str) -> tuple[float, float]:
    """'40.98765, 29.12345' (Google Haritalar'dan kopyalanan biçim) -> (enlem, boylam)."""
    a, b = [float(t) for t in text.replace(" ", "").split(",")[:2]]
    return a, b
