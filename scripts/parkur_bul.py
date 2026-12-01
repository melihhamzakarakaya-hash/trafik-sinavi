"""Gerçek bir haritada sınav turu arar ve parkur JSON'u yazar.

Haritanın merkezine yakın, ~2 km'lik, bol dönüşlü, aynı yoldan iki kez geçmeyen ve
başladığı yerde biten bir tur seçer. Rota CARLA'nın yol ağında planlandığı için tek yönlü
yollara uyar. CARLA açık olmalı.

    python scripts/parkur_bul.py --osm data/haritalar/meram_sinav.osm \
        --ad "Konya Meram sınav alanı (Karahüyük turu)" --cikti parkurlar/meram_sinav.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import carla  # noqa: E402

from otonom.exam.course import Course  # noqa: E402
from otonom.osm import GeoProjector, load_xodr_world, osm_to_xodr, parse_latlon  # noqa: E402


def score(co: Course, target: float):
    turns = sum(1 for _, o in co.maneuvers if o.name in ("LEFT", "RIGHT"))
    lanechg = sum(1 for _, o in co.maneuvers if "CHANGELANE" in o.name)
    pts = co.points[::3]
    rev = sum(1 for i, p in enumerate(pts) for q in pts[i + 8:] if p.distance(q) < 3) / max(1, len(pts))
    ok = 0.8 * target < co.length < 1.25 * target
    return (ok, -rev * 10 - lanechg * 0.5 + min(turns, 12) * 0.3 - abs(co.length - target) / 500), turns, rev


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--osm", required=True)
    p.add_argument("--ad", required=True, help="parkurun ekranda görünen adı")
    p.add_argument("--cikti", required=True, help="yazılacak parkur JSON'u")
    p.add_argument("--merkez", help='"enlem, boylam" (boş: haritanın merkezi)')
    p.add_argument("--yaricap", type=float, default=450, help="ara noktaların merkeze en uzak mesafesi (m)")
    p.add_argument("--uzunluk", type=float, default=2200, help="hedef tur uzunluğu (m)")
    p.add_argument("--deneme", type=int, default=400)
    p.add_argument("--hiz-limiti", type=float, default=50)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    random.seed(a.seed)

    osm = Path(a.osm).resolve()
    xodr = osm.with_suffix(".xodr")
    if not xodr.exists():
        osm_to_xodr(osm, xodr)
    client = carla.Client("localhost", 2000)
    client.set_timeout(120)
    world = load_xodr_world(client, xodr, pedestrians=False)
    m = world.get_map()
    proj = GeoProjector(m)
    center = proj.to_location(*parse_latlon(a.merkez)) if a.merkez else carla.Location(0, 0, 0)
    wps = [w for w in m.generate_waypoints(25) if not w.is_junction
           and w.transform.location.distance(center) < a.yaricap]
    print(f"{len(wps)} aday nokta")
    best = []
    for _ in range(a.deneme):
        seq = random.sample(wps, 4)
        locs = [w.transform.location for w in seq]
        if min(x.distance(y) for i, x in enumerate(locs) for y in locs[i + 1:]) < 200:
            continue
        locs.append(locs[0])
        try:
            co = Course(m, locs, name="t")
        except Exception:
            continue
        sc, turns, rev = score(co, a.uzunluk)
        best.append((sc, co.length, turns, rev, locs))
    if not best:
        sys.exit("Uygun tur bulunamadı; --yaricap ya da --deneme artır.")
    best.sort(key=lambda b: b[0], reverse=True)
    for sc, length, turns, rev, _ in best[:3]:
        print(f"  {length:.0f} m, {turns} dönüş, tekrar {rev:.2f}")
    _, length, turns, _, locs = best[0]
    out = {
        "ad": a.ad,
        "osm": str(Path("..") / osm.relative_to(ROOT)) if osm.resolve().is_relative_to(ROOT) else str(osm),
        "hiz_limiti": a.hiz_limiti,
        "noktalar": ["%.6f, %.6f" % proj.to_latlon(l) for l in locs],
    }
    Path(a.cikti).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Yazıldı: {a.cikti} ({length:.0f} m, {turns} dönüş)")


if __name__ == "__main__":
    main()
