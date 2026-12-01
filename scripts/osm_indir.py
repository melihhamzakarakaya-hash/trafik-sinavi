"""Gerçek bir bölgenin yollarını OpenStreetMap'ten indirir ve CARLA haritasına çevirir.

Google Haritalar'da yere sağ tıkla, en üstteki "enlem, boylam" sayısına tıkla
(kopyalanır), sonra:

    python scripts/osm_indir.py --merkez "40.9871, 29.0412" --yaricap 600 --ad sinav_alani

Çıktı: data/haritalar/sinav_alani.osm, .xodr, _yukseklik.npz (yokuşlar), _binalar.json
Sonra:  python apps/07_trafik_sinavi.py --osm data/haritalar/sinav_alani.osm
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from otonom.osm import (OVERPASS_URLS, bbox_around, buildings_path, download_osm, elevation_path,
                        osm_to_xodr, parse_latlon)
from otonom.terrain import download_buildings, download_elevation


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--merkez", help='"enlem, boylam"')
    p.add_argument("--yaricap", type=float, default=600, help="metre (önerilen 300-1000)")
    p.add_argument("--kutu", help='"güney,batı,kuzey,doğu" (merkez yerine)')
    p.add_argument("--ad", required=True, help="dosya adı")
    p.add_argument("--serit", type=float, default=3.5, help="şerit genişliği (m)")
    p.add_argument("--tum-kavsak-isik", action="store_true",
                   help="her kavşağa trafik ışığı koy (OSM'de ışık bilgisi eksikse)")
    p.add_argument("--yokussuz", action="store_true", help="yükseklik verisi indirme (düz zemin)")
    p.add_argument("--binasiz", action="store_true", help="binaları indirme")
    a = p.parse_args()
    if a.kutu:
        bbox = tuple(float(x) for x in a.kutu.split(","))
    elif a.merkez:
        bbox = bbox_around(*parse_latlon(a.merkez), a.yaricap)
    else:
        p.error("--merkez ya da --kutu gerekli")
    out = ROOT / "data" / "haritalar"
    osm = download_osm(bbox, out / f"{a.ad}.osm")
    print(f"İndirildi: {osm} ({osm.stat().st_size // 1024} KB)")
    if not a.binasiz:
        download_buildings(bbox, buildings_path(osm), OVERPASS_URLS, osm)
    if not a.yokussuz:
        s, w, n, e = bbox
        m = 0.002                                   # kenarda pay (~200 m)
        download_elevation((s - m, w - m, n + m, e + m), elevation_path(osm))
    xodr = osm_to_xodr(osm, out / f"{a.ad}.xodr", lane_width=a.serit,
                       all_junctions_lights=a.tum_kavsak_isik)
    print(f"Çevrildi:  {xodr}")
    print(f"\nSınava başla:\n  python apps/07_trafik_sinavi.py --osm {osm.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
