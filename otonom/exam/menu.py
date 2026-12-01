"""Açılış ekranı: sınav alanı, sürücü ve zorluk seçimi.

parkurlar/ klasöründeki her JSON bir kart olur (adı "ornek" ile başlayanlar hariç).
Sağda seçili alanın OSM'den çizilmiş haritası, üstünde parkurun noktaları görünür.

    ↑/↓ alan · S sen sür / O otonom · 1-4 zorluk · Enter başla · ESC çık
Fareyle de seçilebilir.
"""
from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import pygame

from otonom.exam.hud_tr import AMBER, BLUE, GREEN, INK, MUTE, ORANGE, _font, rrect

BG = (18, 20, 25)
CARD = (32, 35, 42)
CARD_ON = (44, 48, 58)
ROAD_MAJOR = {"motorway", "trunk", "primary", "secondary", "tertiary"}
ROAD_SKIP = {"footway", "path", "steps", "cycleway", "pedestrian", "track", "bridleway",
             "corridor", "proposed", "construction", "platform", "elevator"}


@dataclass
class Area:
    path: Path | None          # None: CARLA şehri, rastgele güzergâh
    name: str
    district: str
    desc: str
    points: list               # [(enlem, boylam), ...]
    osm: Path | None
    _thumb: pygame.Surface | None = None


def _latlon(p):
    if isinstance(p, str):
        a, b = [float(t) for t in p.replace(" ", "").split(",")[:2]]
        return a, b
    return None


def load_areas(folder: Path) -> list[Area]:
    areas = []
    for f in sorted(folder.glob("*.json")):
        if f.stem.startswith("ornek"):
            continue
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        pts = [q for q in (_latlon(p) for p in d.get("noktalar", [])) if q]
        osm = d.get("osm")
        osm_p = None
        if osm:
            osm_p = Path(osm) if Path(osm).is_absolute() else (f.parent / osm).resolve()
        name = d.get("ad", f.stem)
        areas.append(Area(f, d.get("baslik", name.split("(")[0].strip()), d.get("ilce", ""),
                          d.get("aciklama", name), pts, osm_p if osm_p and osm_p.exists() else None))
    areas.append(Area(None, "CARLA şehri", "Sanal şehir",
                      "Simülatörün kendi şehrinde rastgele güzergâh", [], None))
    return areas


def _thumb(area: Area, size: int) -> pygame.Surface:
    """OSM yolları + binaları + parkur noktaları, kare küçük resim."""
    s = pygame.Surface((size, size))
    s.fill((26, 29, 34))
    if not area.osm or not area.points:
        f = _font("NotoSans-SemiBold.ttf", 22, True)
        img = f.render("Önizleme yok", True, MUTE)
        s.blit(img, img.get_rect(center=(size // 2, size // 2)))
        return s
    lat0 = sum(p[0] for p in area.points) / len(area.points)
    lon0 = sum(p[1] for p in area.points) / len(area.points)
    k = 111320.0
    kx = k * math.cos(math.radians(lat0))
    xy = [((lo - lon0) * kx, (la - lat0) * k) for la, lo in area.points]
    half = max(450.0, max(max(abs(x), abs(y)) for x, y in xy) + 150)
    sc = size / (2 * half)

    def px(la, lo):
        return (size / 2 + (lo - lon0) * kx * sc, size / 2 - (la - lat0) * k * sc)

    root = ET.parse(area.osm).getroot()
    nodes = {n.get("id"): (float(n.get("lat")), float(n.get("lon"))) for n in root.iter("node")}
    blds = area.osm.with_name(area.osm.stem + "_binalar.json")
    if blds.exists():
        try:
            for b in json.loads(blds.read_text(encoding="utf-8")):
                poly = [px(la, lo) for la, lo in b.get("pts", [])]
                if len(poly) >= 3:
                    pygame.draw.polygon(s, (58, 54, 50), poly)
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    ways = []
    for w in root.iter("way"):
        tags = {t.get("k"): t.get("v") for t in w.iter("tag")}
        hw = tags.get("highway")
        if not hw or hw in ROAD_SKIP:
            continue
        pts = [px(*nodes[r.get("ref")]) for r in w.iter("nd") if r.get("ref") in nodes]
        if len(pts) >= 2:
            ways.append((hw in ROAD_MAJOR, pts))
    for major, pts in sorted(ways, key=lambda t: t[0]):
        pygame.draw.lines(s, (120, 124, 132) if major else (84, 88, 96), False, pts, 4 if major else 2)
    route = [px(la, lo) for la, lo in area.points]
    for i, p in enumerate(route[:-1] if route[0] == route[-1] else route):
        pygame.draw.circle(s, ORANGE, p, 9)
        pygame.draw.circle(s, BG, p, 9, 2)
        if i == 0:
            pygame.draw.circle(s, GREEN, p, 12, 3)
    return s


LEVEL_DESC = {1: "Gündüz, boş yol", 2: "Gündüz, trafik", 3: "Gece, yağmur, trafik",
              4: "Gece, yağmur, trafik, ani yaya"}


def choose(W: int, H: int, surucu: str = "klavye", zorluk: int = 1, areas_dir: Path | None = None):
    """Seçim ekranını gösterir. Dönüş: (Area, surucu, zorluk) ya da çıkışta None."""
    pygame.init()
    pygame.display.set_caption("Trafik Sınavı")
    surf = pygame.display.set_mode((W, H))
    areas = load_areas(areas_dir)
    f_title = _font("NotoSans-ExtraCondensedBlack.ttf", 56)
    f_big = _font("NotoSans-Bold.ttf", 24, True)
    f_mid = _font("NotoSans-SemiBold.ttf", 18, True)
    f = _font("NotoSans-Regular.ttf", 16)
    f_small = _font("NotoSans-SemiBold.ttf", 14, True)
    sel = 0
    clock = pygame.time.Clock()
    TH = 430
    list_x, list_y, card_w, card_h = 40, 150, 500, 78

    def txt(s, pos, font, color=INK, anchor="tl"):
        img = font.render(s, True, color)
        r = img.get_rect(**{{"tl": "topleft", "c": "center", "ml": "midleft"}[anchor]: pos})
        surf.blit(img, r)
        return r

    while True:
        hits = []
        surf.fill(BG)
        txt("DİREKSİYON SINAVI", (list_x, 30), f_title, INK)
        txt("Sınav alanını seç", (list_x + 4, 100), f_mid, MUTE)

        for i, a in enumerate(areas):
            y = list_y + i * (card_h + 10)
            r = pygame.Rect(list_x, y, card_w, card_h)
            pygame.draw.rect(surf, CARD_ON if i == sel else CARD, r, border_radius=12)
            if i == sel:
                pygame.draw.rect(surf, ORANGE, r, 2, border_radius=12)
                pygame.draw.rect(surf, ORANGE, (r.x, r.y + 14, 5, r.h - 28), border_radius=3)
            txt(a.name, (r.x + 22, r.y + 12), f_big, INK)
            txt(a.district, (r.x + 22, r.y + 46), f, AMBER if a.path else MUTE)
            hits.append((r, ("alan", i)))

        # Önizleme
        a = areas[sel]
        px0, py0 = W - TH - 40, 150
        if a._thumb is None:
            a._thumb = _thumb(a, TH)
        surf.blit(a._thumb, (px0, py0))
        pygame.draw.rect(surf, (60, 64, 72), (px0, py0, TH, TH), 1)
        rrect(surf, (px0, py0 + TH - 40, TH, 40), (0, 0, 0, 170), 0)
        txt(a.desc, (px0 + 12, py0 + TH - 20), f, INK, "ml")
        if a.path:
            pygame.draw.circle(surf, GREEN, (px0 + 8, py0 - 16), 6, 2)
            r = txt("başlangıç", (px0 + 20, py0 - 16), f_small, MUTE, "ml")
            pygame.draw.circle(surf, ORANGE, (r.right + 20, py0 - 16), 6)
            txt("parkur noktaları", (r.right + 32, py0 - 16), f_small, MUTE, "ml")

        # Sürücü ve zorluk
        by = H - 110
        txt("Sürücü", (list_x, by - 30), f_small, MUTE)
        for j, (key, label, hk) in enumerate((("klavye", "Sen sür", "S"), ("otonom", "Otonom", "O"))):
            r = pygame.Rect(list_x + j * 150, by, 140, 46)
            on = surucu == key
            pygame.draw.rect(surf, BLUE if on else CARD, r, border_radius=10)
            txt(f"{label}  ({hk})", r.center, f_mid, INK if on else MUTE, "c")
            hits.append((r, ("surucu", key)))
        zx = list_x + 330
        txt("Zorluk", (zx, by - 30), f_small, MUTE)
        for z in range(1, 5):
            r = pygame.Rect(zx + (z - 1) * 56, by, 48, 46)
            on = zorluk == z
            pygame.draw.rect(surf, ORANGE if on else CARD, r, border_radius=10)
            txt(str(z), r.center, f_big, (20, 20, 20) if on else MUTE, "c")
            hits.append((r, ("zorluk", z)))
        txt(LEVEL_DESC[zorluk], (zx, by + 54), f, INK)

        start = pygame.Rect(W - 260, by - 4, 220, 54)
        pygame.draw.rect(surf, GREEN, start, border_radius=12)
        txt("BAŞLA", start.center, f_big, (16, 32, 20), "c")
        hits.append((start, ("basla", None)))
        txt("Yukarı/Aşağı alan · S/O sürücü · 1-4 zorluk · Enter başla · ESC çık",
            (W // 2, H - 18), f_small, (110, 114, 122), "c")
        pygame.display.flip()

        for e in pygame.event.get():
            act = None
            if e.type == pygame.QUIT:
                return None
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    return None
                if e.key in (pygame.K_UP, pygame.K_w):
                    sel = (sel - 1) % len(areas)
                elif e.key in (pygame.K_DOWN, pygame.K_TAB):
                    sel = (sel + 1) % len(areas)
                elif e.key == pygame.K_s:
                    surucu = "klavye"
                elif e.key == pygame.K_o:
                    surucu = "otonom"
                elif pygame.K_1 <= e.key <= pygame.K_4:
                    zorluk = e.key - pygame.K_0
                elif e.key in (pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE):
                    act = ("basla", None)
            if e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                for r, h in hits:
                    if r.collidepoint(e.pos):
                        act = h
            if e.type == pygame.MOUSEBUTTONDOWN and e.button in (4, 5):
                sel = (sel + (1 if e.button == 5 else -1)) % len(areas)
            if act:
                kind, v = act
                if kind == "alan":
                    if v == sel and e.type == pygame.MOUSEBUTTONDOWN:
                        act = ("basla", None)       # seçili karta tekrar tık: başla
                    sel = v
                elif kind == "surucu":
                    surucu = v
                elif kind == "zorluk":
                    zorluk = v
                if act[0] == "basla":
                    loading(surf, areas[sel], f_title, f_mid, W, H)
                    return areas[sel], surucu, zorluk
        clock.tick(30)


def loading(surf, area: Area, f_title, f_mid, W, H):
    surf.fill(BG)
    img = f_title.render(area.name, True, INK)
    surf.blit(img, img.get_rect(center=(W // 2, H // 2 - 30)))
    img = f_mid.render("Harita yükleniyor, biraz sürebilir...", True, MUTE)
    surf.blit(img, img.get_rect(center=(W // 2, H // 2 + 30)))
    pygame.display.flip()
    pygame.event.pump()
