"""7. adım: Trafik (ehliyet) sınavı simülatörü.

Haritada bir sınav güzergâhı çizilir; sürücü (sen ya da otonom kod) güzergâhı
tamamlar, hakem her kural ihlalinde puan düşer. 100 puandan başlanır, 70 altı
ya da ağır ihlal (kırmızı ışık, kaza) = KALDI. Sonunda karne kaydedilir.

    # Sen sür (klavye), CARLA şehri, rastgele güzergâh
    python apps/07_trafik_sinavi.py --town Town05

    # Otonom aracı sınava sok, trafikli ve gece-yağmurlu
    python apps/07_trafik_sinavi.py --surucu otonom --zorluk 3

    # Gerçek yer: OpenStreetMap'ten çekilmiş harita + kendi güzergâh dosyan
    python apps/07_trafik_sinavi.py --parkur parkurlar/ornek.json

Sınav Türkiye'deki gibi aşamalı: hazırlık (kemer, ayna, motor, sinyal, el freni),
şehir içi sürüş, yokuşta duruş-kalkış, iki araç arasına paralel park.

Tuşlar (klavye sürücü): W/↑ gaz · S/↓ fren · A/D direksiyon · Boşluk el freni
K kemer · Y ayna · E motor · H far · R geri vites (dururken)
Z sol sinyal · C sağ sinyal · X sinyal kapat · ESC bitir
M mini harita · L şerit çizgileri · N rota çizgisi · V geri görüş kamerası
"""
import argparse
import json
import math
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import carla
import cv2
import numpy as np
import pygame

from otonom.exam.course import Course, CourseSpec
from otonom.dress import Dresser
from otonom.exam.drivers import AutoDriver, KeyboardDriver, set_blinker
from otonom.exam.hud_tr import Hud, GREEN as HUD_GREEN
from otonom.exam.parking import Beeper, ParkSensors, guide_lines
from otonom.exam.render import Beautifier
from otonom.exam.stages import CarState, ExamFlow
from otonom.exam.mapview import MapView
from otonom.exam.overlay import RoadOverlay
from otonom.exam.referee import PASS_SCORE, Referee
from otonom.osm import GeoProjector, osm_to_xodr, parse_latlon
from otonom.sim import CarlaSession, SimConfig
from otonom.terrain import building_boxes, fill_houses, proj_from_xodr, spawn_buildings, Elevation

W, H = 1280, 720
LEVELS = {
    1: dict(weather="ClearNoon", npc=0, walkers=0, sudden=False, desc="Gündüz, boş yol"),
    2: dict(weather="CloudyNoon", npc=25, walkers=30, sudden=False, desc="Gündüz, trafik"),
    3: dict(weather="MidRainyNight", npc=30, walkers=40, sudden=False, desc="Gece, yağmur, trafik"),
    4: dict(weather="MidRainyNight", npc=30, walkers=40, sudden=True,
            desc="Gece, yağmur, trafik + aniden yola çıkan yaya"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--town", default=None, help="CARLA şehri, örn. Town05 (boş: açık olan)")
    p.add_argument("--xodr", default=None, help="OpenDRIVE harita dosyası")
    p.add_argument("--osm", default=None, help="OpenStreetMap dosyası (otomatik çevrilir)")
    p.add_argument("--parkur", default=None, help="Sınav güzergâhı JSON dosyası")
    p.add_argument("--surucu", choices=["klavye", "otonom"], default="klavye")
    p.add_argument("--zorluk", type=int, choices=[1, 2, 3, 4], default=1)
    p.add_argument("--uzunluk", type=float, default=1200, help="Rastgele güzergâh uzunluğu (m)")
    p.add_argument("--limit", type=float, default=None, help="Sabit hız limiti (km/h)")
    p.add_argument("--sure", type=float, default=None, help="Süre sınırı (sn)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--max-sure", type=float, default=None, help="Test için: bu kadar sn sonra bitir")
    p.add_argument("--binasiz", action="store_true", help="Gerçek haritada binaları koyma")
    p.add_argument("--evsiz", action="store_true",
                   help="OSM'de olmayan evleri yol kenarlarına otomatik dizme")
    p.add_argument("--sade", action="store_true",
                   help="Güzelleştirmeyi kapat (gerçek modeller, ağaç, zemin, doku yok; zayıf makineler için)")
    p.add_argument("--asama", choices=["hepsi", "rampa", "park"], default="hepsi",
                   help="Yalnızca bir aşamayı çalış: araç o aşamanın biraz öncesinden başlar")
    p.add_argument("--parksiz", action="store_true", help="Paralel park aşaması olmasın")
    p.add_argument("--rampasiz", action="store_true", help="Yokuşta kalkış aşaması olmasın")
    p.add_argument("--secim", action="store_true",
                   help="Açılışta sınav alanı seçim ekranını göster (alan verilmezse zaten açılır)")
    p.add_argument("--ekran-kaydet", type=float, default=None,
                   help="Her N saniyede bir ekran görüntüsünü data/ekran/ altına kaydet")
    return p.parse_args()


def resolve_map(args, spec: CourseSpec | None) -> tuple[str | None, str | None]:
    """(town, xodr) seçimi. OSM verildiyse önce .xodr'ye çevrilir (önbellekli)."""
    osm = args.osm or (spec.osm if spec else None)
    xodr = args.xodr or (spec.xodr if spec else None)
    town = args.town or (spec.town if spec else None)
    if osm and not xodr:
        osm_p = Path(osm)
        xodr_p = osm_p.with_suffix(".xodr")
        if not xodr_p.exists() or xodr_p.stat().st_mtime < osm_p.stat().st_mtime:
            print(f"[harita] {osm_p.name} -> OpenDRIVE çevriliyor...")
            osm_to_xodr(osm_p, xodr_p)
        xodr = str(xodr_p)
    return town, xodr


def course_locations(spec: CourseSpec, world_map: carla.Map) -> list[carla.Location]:
    proj = None
    out = []
    for pt in spec.noktalar:
        if isinstance(pt, str):                         # "enlem, boylam"
            proj = proj or GeoProjector(world_map)
            out.append(proj.to_location(*parse_latlon(pt)))
        else:
            out.append(carla.Location(float(pt[0]), float(pt[1]), 0.5))
    return out


class SuddenWalker:
    """Güzergâhın ortalarında, araç yaklaşınca sağdan yola fırlayan yaya."""

    def __init__(self, world: carla.World, course: Course):
        self.world, self.course = world, course
        i = int(len(course.route) * 0.55)
        while i < len(course.route) - 5 and course.route[i][0].is_junction:
            i += 1
        self.idx = i
        wp = course.route[i][0]
        right = wp.transform.get_right_vector()
        off = wp.lane_width / 2 + 2.5
        loc = wp.transform.location + carla.Location(x=right.x * off, y=right.y * off, z=1.0)
        self.dir = carla.Vector3D(-right.x, -right.y, 0)
        self.cross = wp.lane_width * 2 + 5
        bp = random.choice(world.get_blueprint_library().filter("walker.pedestrian.*"))
        if bp.has_attribute("is_invincible"):
            bp.set_attribute("is_invincible", "false")
        self.walker = world.try_spawn_actor(bp, carla.Transform(loc))
        self.start = None
        self.moving = False

    def step(self) -> None:
        if not self.walker:
            return
        ahead = self.course.cum[self.idx] - self.course.cum[self.course.idx]
        if not self.moving and 0 < ahead < 28:
            self.moving = True
            self.start = self.walker.get_location()
        if self.moving:
            if self.walker.get_location().distance(self.start) < self.cross:
                self.walker.apply_control(carla.WalkerControl(direction=self.dir, speed=1.8))
            else:
                self.walker.apply_control(carla.WalkerControl(speed=0.0))

    def destroy(self):
        if self.walker:
            self.walker.destroy()


# ---------------------------------------------------------------- çizim
class Screen:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Trafik Sınavı")
        self.surf = pygame.display.set_mode((W, H))
        f = "dejavusans,notosans,liberationsans,freesans"
        self.f_big = pygame.font.SysFont(f, 34, bold=True)
        self.f_mid = pygame.font.SysFont(f, 22, bold=True)
        self.f = pygame.font.SysFont(f, 18)
        self.f_small = pygame.font.SysFont(f, 15)

    def text(self, s, pos, font=None, color=(255, 255, 255), center=False):
        img = (font or self.f).render(s, True, color)
        r = img.get_rect()
        if center:
            r.center = pos
        else:
            r.topleft = pos
        self.surf.blit(img, r)
        return r

    def panel(self, rect, alpha=160):
        s = pygame.Surface(rect[2:], pygame.SRCALPHA)
        s.fill((0, 0, 0, alpha))
        self.surf.blit(s, rect[:2])

    def bgr(self, img, pos):
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.surf.blit(pygame.image.frombuffer(rgb.tobytes(), rgb.shape[1::-1], "RGB"), pos)


def save_report(ref: Referee, course: Course, mapview: MapView, driver_name: str,
                level: int, reason: str, out_dir: Path, scr: Screen, flow=None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    m = mapview.report_map(course.points, ref.path, ref.violations, max_side=640)
    surf = pygame.Surface((W, H))
    surf.fill((24, 26, 30))
    rgb = cv2.cvtColor(m, cv2.COLOR_BGR2RGB)
    surf.blit(pygame.image.frombuffer(rgb.tobytes(), rgb.shape[1::-1], "RGB"), (20, 60))
    old, scr.surf = scr.surf, surf
    ok = ref.passed and reason == "tamamlandı"
    scr.text("SINAV KARNESİ", (20, 14), scr.f_mid)
    x = 700
    scr.text("GEÇTİ" if ok else "KALDI", (x, 20), scr.f_big, (110, 230, 110) if ok else (255, 90, 90))
    scr.text(f"Puan: {ref.score} / 100   (geçme: {PASS_SCORE})", (x, 70), scr.f_mid)
    scr.text(f"Sürücü: {driver_name}   Zorluk: {level}", (x, 104))
    scr.text(f"Güzergâh: {course.name}  ({course.length:.0f} m)", (x, 130))
    scr.text(f"Süre: {ref.t:.0f} sn   Bitiş: {reason}   İlerleme: %{course.progress() * 100:.0f}",
             (x, 156))
    if flow is not None:
        names = {"HAZIRLIK": "Hazırlık", "TRAFİK": "Trafik", "RAMPA": "Yokuş", "PARK": "Park"}
        stages = [st for st in ExamFlow.STAGES if st != "PARK" or flow.slot]
        txt = "   ".join(f"{names[st]} {'✓' if st in flow.done_stages else '✗'}" for st in stages)
        scr.text("Aşamalar:  " + txt, (x, 182), scr.f)
    scr.text("İhlaller:" if ref.violations else "İhlal yok, tebrikler!", (x, 214), scr.f_mid)
    y = 248
    for i, v in enumerate(ref.violations[:18], 1):
        d = f" ({v.detail})" if v.detail else ""
        scr.text(f"{i:2d}. {int(v.t // 60):02d}:{int(v.t % 60):02d}  -{v.penalty:<3d} {v.text}{d}",
                 (x, y), scr.f_small, (255, 140, 140) if v.fatal else (235, 235, 235))
        y += 24
    if len(ref.violations) > 18:
        scr.text(f"... ve {len(ref.violations) - 18} ihlal daha", (x, y), scr.f_small)
    scr.text("Turuncu: sınav güzergâhı · Yeşil: gidilen yol · Kırmızı: ihlal · Yeşil nokta: başlangıç · Beyaz: hedef",
             (20, H - 30), scr.f_small, (180, 180, 180))
    scr.surf = old
    png = out_dir / f"karne_{stamp}.png"
    pygame.image.save(surf, str(png))
    (out_dir / f"karne_{stamp}.json").write_text(json.dumps({
        "sonuc": "GECTI" if ok else "KALDI", "puan": ref.score, "bitis": reason,
        "surucu": driver_name, "zorluk": level, "guzergah": course.name,
        "uzunluk_m": round(course.length), "sure_sn": round(ref.t, 1),
        "ihlaller": [vars(v) for v in ref.violations],
        "asamalar": sorted(flow.done_stages) if flow is not None else [],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return png


def main():
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    want_menu = args.secim or not (args.parkur or args.town or args.osm or args.xodr)
    if want_menu and os.environ.get("SDL_VIDEODRIVER") != "dummy":
        from otonom.exam.menu import choose
        picked = choose(W, H, args.surucu, args.zorluk, ROOT / "parkurlar")
        if picked is None:
            return
        area, args.surucu, args.zorluk = picked
        if area.path:
            args.parkur = str(area.path)
        else:
            args.town = args.town or "Town05"
    spec = CourseSpec.load(Path(args.parkur)) if args.parkur else None
    town, xodr = resolve_map(args, spec)
    lv = LEVELS[args.zorluk]
    pretty = bool(xodr) and not args.sade
    cfg = SimConfig(host=args.host, port=args.port, town=town, xodr=xodr, fps=args.fps,
                    seed=args.seed, cam_width=W, cam_height=H, cam_fov=100,
                    pedestrians=bool(lv["walkers"] or lv["sudden"]))
    dt = 1.0 / args.fps
    night = "Night" in lv["weather"]

    with CarlaSession(cfg) as sim:
        sim.set_weather(lv["weather"])
        if lv["weather"] == "ClearNoon":       # öğleden sonra güneşi: uzun, yumuşak gölgeler
            wp_ = carla.WeatherParameters.ClearNoon
            wp_.sun_altitude_angle, wp_.sun_azimuth_angle = 38.0, 235.0
            wp_.cloudiness, wp_.fog_density, wp_.fog_distance = 18.0, 3.0, 80.0
            sim.world.set_weather(wp_)
        if pretty:                             # güzelleştirici için yarım çözünürlükte derinlik + etiket
            front_tf = carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5))
            sim.attach_camera("depth", "depth", front_tf, W // 2, H // 2, 100)
            sim.attach_camera("semantic_segmentation", "semantic_segmentation", front_tf, W // 2, H // 2, 100)
        # Güzergâh
        if spec and spec.noktalar:
            course = Course(sim.map, course_locations(spec, sim.map), name=spec.ad)
        else:
            course = Course.random(sim.map, sim.spawn_points(), target_len=args.uzunluk)
        print(f"[sinav] {course.name}: {course.length:.0f} m, {len(course.maneuvers)} manevra")
        sim.vehicle.set_transform(course.start_transform)
        sim.vehicle.set_target_velocity(carla.Vector3D())

        car = CarState()
        ref_tmp = None
        # Dünya: binalar, ağaçlar, zemin
        boxes, bld_ids = [], []
        if xodr and not args.binasiz:
            stem = Path(xodr).with_suffix("")
            bjson = Path(str(stem) + "_binalar.json")
            dem = Path(str(stem) + "_yukseklik.npz")
            proj = proj_from_xodr(sim.map.to_opendrive())
            elev = Elevation(dem, proj) if dem.exists() else None
            osm_boxes = building_boxes(bjson, proj, elev) if bjson.exists() else []
            if pretty:
                dresser = Dresser(sim.world, sim.map, elev)
                # park yeri ve başlangıç çevresi boş kalsın
                dresser.reserve(course.points[0].x, course.points[0].y, 6)
                osm_boxes = [b for b in osm_boxes if not _overlaps_road_any(sim.map, b)]
                left = dresser.osm_buildings(osm_boxes)
                if not args.evsiz:
                    dresser.street_buildings(course.points)
                dresser.street_trees(course.points)
                tiles = dresser.ground_tiles(course.points)
                bld_ids = dresser.spawn(sim.client, tiles)
                ids2, left = spawn_buildings(sim.client, sim.world, left, sim.map)
                bld_ids += ids2
                boxes = dresser.boxes() + left
            else:
                bld_ids, boxes = spawn_buildings(sim.client, sim.world, osm_boxes, sim.map)
                if not args.evsiz:
                    houses = fill_houses(sim.map, boxes, near=course.points)
                    h_ids, houses = spawn_buildings(sim.client, sim.world, houses)
                    bld_ids += h_ids
                    boxes += houses
        if night:
            car.lights = False
        for _ in range(5):
            sim.tick()
        if lv["npc"]:
            if xodr:                          # gerçek harita: trafik güzergâh çevresinde, daha az araç
                sim._spawn_npcs(min(lv["npc"], 20), near=course.points)
            else:
                sim._spawn_npcs(lv["npc"])
        if lv["walkers"]:
            try:
                sim._spawn_walkers(lv["walkers"])
            except RuntimeError as e:
                print(f"[sinav] yaya eklenemedi: {e}")

        limit = args.limit or (spec.hiz_limiti if spec else None)
        time_limit = args.sure or (spec.sure if spec else None) or (course.length / (22 / 3.6) + 150)
        ref = Referee(sim.world, sim.vehicle, speed_limit=limit, time_limit=time_limit)
        flow = ExamFlow(sim.world, sim.vehicle, course, ref, car, night=night,
                        parking=not args.parksiz, hill=not args.rampasiz)
        if args.surucu == "otonom":
            driver = AutoDriver(sim.world, sim.vehicle, course, ref, dt,
                                v_max_kmh=min(50, limit or 50), car=car, flow=flow)
        else:
            driver = KeyboardDriver(sim.vehicle, car)
        sudden = SuddenWalker(sim.world, course) if lv["sudden"] else None

        if args.asama != "hepsi":
            jump_to_stage(args.asama, sim, course, flow, car, driver)
        rear_tf = carla.Transform(carla.Location(x=-2.3, z=1.05), carla.Rotation(yaw=180, pitch=-22))
        rear_on, rear_off_t = False, 0.0       # geri görüş kameraları yalnızca geri viteste çalışır
        sensors = ParkSensors(sim.world, sim.vehicle)
        beeper = Beeper()

        overlay = RoadOverlay(sim.map, W, H, cfg.cam_fov)
        beaut = Beautifier(sim.map, W, H, cfg.cam_fov, area_pts=course.points) if pretty else None
        beaut_rear = Beautifier(sim.map, 480, 270, 120, share=beaut) if pretty else None
        if beaut_rear is not None:
            beaut_rear.lut = None
        show_lanes, show_route, show_rear = bool(xodr), True, True
        mapview = MapView(sim.map)
        if boxes:
            mapview.add_buildings(boxes)
        mapview.set_route(course.points, course.checkpoints)
        scr = Screen()
        hud = Hud(W, H)
        clock = pygame.time.Clock()
        show_map, reason, end_t, stopped_at_end = True, None, None, 0.0
        print(f"[sinav] Zorluk {args.zorluk}: {lv['desc']} · süre sınırı {time_limit:.0f} sn"
              + (f" · yokuş %{flow.hill[1] * 100:.1f}" if flow.hill else "")
              + (" · paralel park var" if flow.slot else ""))
        marks = []
        if flow.hill:
            marks.append((course.cum[flow.hill[0]] / course.length, "Yokuş", (255, 196, 40)))
        if flow.slot:
            marks.append((flow.slot.route_cum / course.length, "P", (60, 140, 255)))

        prof = Profiler(os.environ.get("PROFIL") == "1")
        from concurrent.futures import ThreadPoolExecutor
        ticker = ThreadPoolExecutor(max_workers=1)
        _, cam = sim.tick()
        imgs = dict(sim.images)
        cam_tf = sim.camera.get_transform()
        rear_cam_tf = None
        tf = sim.vehicle.get_transform()
        kmh, now, ctrl = 0.0, time.time(), carla.VehicleControl()
        try:
            while reason is None or time.time() < end_t:
                for e in pygame.event.get():
                    if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                        reason, end_t = reason or "yarıda bırakıldı", time.time()
                    elif e.type == pygame.KEYDOWN:
                        if e.key == pygame.K_m:
                            show_map = not show_map
                        elif e.key == pygame.K_l:
                            show_lanes = not show_lanes
                        elif e.key == pygame.K_n:
                            show_route = not show_route
                        elif e.key == pygame.K_v:
                            show_rear = not show_rear
                        driver.on_key(e.key)
                if reason and time.time() >= end_t:
                    break

                want_rear = car.reverse and show_rear
                if want_rear and not rear_on:
                    sim.attach_camera("rear", "rgb", rear_tf, 480, 270, 120)
                    if pretty:
                        sim.attach_camera("rear_depth", "depth", rear_tf, 240, 135, 120)
                        sim.attach_camera("rear_seg", "semantic_segmentation", rear_tf, 240, 135, 120)
                    rear_on = True
                elif rear_on and not want_rear:
                    rear_off_t += dt
                    if rear_off_t > 3.0:
                        for nm in ("rear", "rear_depth", "rear_seg"):
                            sim.detach_camera(nm)
                        rear_on, rear_off_t = False, 0.0
                if want_rear:
                    rear_off_t = 0.0
                prof.mark("olay")
                ctrl = driver.step(dt) if reason is None else carla.VehicleControl(brake=1.0, hand_brake=True)
                flow.throttle = getattr(driver, "throttle", 0.0)
                sim.vehicle.apply_control(ctrl)
                prof.mark("sürücü")
                fut = ticker.submit(sim.tick)          # sonraki kare sunucuda çizilirken bu kareyi işle
                # ---- görüntü (bir önceki adımın karesi)
                if beaut is not None:
                    cam = beaut.process(cam, imgs["depth"], imgs["semantic_segmentation"], cam_tf)
                    road = cv2.dilate(beaut.last_road, np.ones((5, 5), np.uint8))
                else:
                    road = None
                prof.mark("güzelleştir")
                painted = cam
                if show_lanes:
                    painted = overlay.draw_lanes(painted, cam_tf)
                if flow.slot is not None:
                    painted = overlay.draw_ground_poly(painted, cam_tf, flow.slot.corners(), (255, 255, 255), 3,
                                                       fill_alpha=0.18 if flow.stage == "PARK" else 0.0)
                if flow.hill is not None and flow.hill_state in ("bekliyor", "durdu"):
                    wp = course.route[flow.hill[0]][0]
                    t2, r2 = wp.transform, wp.transform.get_right_vector()
                    hw = wp.lane_width / 2
                    for dx in (-7, 7):
                        f2 = t2.get_forward_vector()
                        c0 = t2.location + carla.Location(x=f2.x * dx, y=f2.y * dx)
                        a = c0 + carla.Location(x=-r2.x * hw, y=-r2.y * hw)
                        b = c0 + carla.Location(x=r2.x * hw, y=r2.y * hw)
                        painted = overlay.draw_ground_poly(painted, cam_tf, [a, b], (40, 200, 255), 5, closed=False)
                if show_route and reason is None and flow.stage != "PARK":
                    painted = overlay.draw_route(painted, cam_tf, course.points, course.idx)
                if night:                             # gece çizgiler de ışık kadar parlak olsun
                    painted = cv2.addWeighted(painted, 0.45, cam, 0.55, 0)
                if road is not None:
                    cv2.copyTo(painted, road, cam)
                else:
                    cam = painted

                prof.mark("katman")
                scr.bgr(cam, (0, 0))
                s = scr.surf
                inst = flow.instruction()
                if inst is None:
                    text, dist, opt = course.next_instruction()
                    kind = {"LEFT": "left", "RIGHT": "right", "STRAIGHT": "straight",
                            "CHANGELANELEFT": "slight_left", "CHANGELANERIGHT": "slight_right"}.get(
                        getattr(opt, "name", ""), "straight")
                    if opt is None and "hedef" in text:
                        kind = "finish"
                    inst = (text, kind, dist if opt is not None else None)
                hud.instruction(s, *inst)
                hud.score(s, ref.score, ref.failed, PASS_SCORE, flow.stage, flow.done_stages,
                          ExamFlow.STAGES if flow.slot else ExamFlow.STAGES[:3])
                if flow.stage == "HAZIRLIK":
                    hud.checklist(s, flow.checklist())
                if show_map:
                    hud.minimap(s, mapview.inset(tf, size=230))
                lim = ref.speed_limit()
                gear = "R" if car.reverse else ("P" if car.handbrake and kmh < 1 else "D")
                hud.cluster(s, kmh, lim, kmh > lim + ref.tol, gear, car, int(now * 2.5) % 2 == 0, night)
                hud.progress(s, course.progress(), marks, ref.t, time_limit)
                prof.mark("hud")
                rear = None
                if car.reverse and show_rear and "rear" in imgs and rear_cam_tf is not None:
                    from otonom.sim import to_bgra
                    rear = to_bgra(imgs["rear"])[:, :, :3].copy()
                    if beaut_rear is not None and "rear_depth" in imgs and "rear_seg" in imgs:
                        rear = beaut_rear.process(rear, imgs["rear_depth"], imgs["rear_seg"], rear_cam_tf, k=1)
                    rear = guide_lines(rear, ctrl.steer, 120, 1.05, -22)
                if rear is not None or (sensors.active and sensors.nearest() < 1.6):
                    hud.park_view(s, rear, sensors)
                prof.mark("park")
                hud.toasts_draw(s, now, 150 if flow.stage != "HAZIRLIK" else 150 + 56 + 34 * len(flow.checklist()))
                if reason:
                    ok = ref.passed and reason == "tamamlandı"
                    hud.result(s, ok, ref.score, reason)
                pygame.display.flip()
                prof.mark("çiz")
                _, cam = fut.result()
                imgs = dict(sim.images)
                cam_tf = sim.camera.get_transform()
                rear_cam_tf = sim.cameras["rear"].get_transform() if "rear" in sim.cameras else None
                prof.mark("carla")
                sim.follow_spectator()
                prof.mark("izleyici")
                prof.extra("tick", sim.t_tick)
                prof.extra("kamera bekle", sim.t_wait)
                tf = sim.vehicle.get_transform()
                kmh = sim.speed() * 3.6
                now = time.time()

                if reason is None:
                    flow.step(dt)
                    for v in ref.step(dt):
                        hud.toast(f"-{v.penalty}  {v.text}", now)
                        mapview.mark(v.x, v.y)
                        print(f"[hakem] {v.t:6.1f}s  -{v.penalty:3d}  {v.text} {v.detail}")
                    for msg in flow.messages:
                        hud.toast(msg, now, HUD_GREEN)
                        print(f"[sinav] {msg}")
                    flow.messages.clear()
                    dev = course.update(tf.location)
                    if not ref.relaxed and flow.stage != "HAZIRLIK" and dev > 12 \
                            and course.rejoin(tf.location) > 12:
                        n0 = len(ref.violations)
                        ref._flag("rota_disi", cooldown=10.0)
                        if len(ref.violations) > n0:
                            hud.toast("-10  Sınav güzergâhından saptı", now)
                            mapview.mark(tf.location.x, tf.location.y)
                        try:
                            course.replan(tf.location)
                            mapview.set_route(course.points, course.checkpoints)
                            for v in ref.violations:
                                mapview.mark(v.x, v.y)
                        except RuntimeError:
                            pass
                    if sudden:
                        sudden.step()
                    if flow.slot is None and course.remaining() < 8 \
                            and tf.location.distance(course.end) < 10 and kmh < 1:
                        stopped_at_end += dt
                        if stopped_at_end > 1.0:
                            reason = "tamamlandı"
                    if flow.finished:
                        reason = "tamamlandı"
                    elif flow.failed:
                        reason = "park başarısız"
                    if ref.failed:
                        reason = "ağır ihlal"
                    elif ref.t > time_limit * 1.5:
                        reason = "süre bitti"
                    elif args.max_sure and ref.t > args.max_sure:
                        reason = "test süresi"
                    if reason:
                        end_t = time.time() + 3.0
                        set_blinker(sim.vehicle, 0)
                        print(f"[sinav] Bitti: {reason}")

                sensors.update(kmh, car.reverse)
                beeper.step(now, sensors.nearest(), sensors.active and (car.reverse or flow.stage == "PARK"))
                prof.mark("hakem")
                prof.frame()
                if args.ekran_kaydet and reason is None:
                    step = int(round(ref.t / dt))
                    if step % max(1, int(args.ekran_kaydet * args.fps)) == 0:
                        (ROOT / "data" / "ekran").mkdir(parents=True, exist_ok=True)
                        pygame.image.save(scr.surf, str(ROOT / "data" / "ekran" / f"kare_{step:05d}.jpg"))
                if os.environ.get("SDL_VIDEODRIVER") != "dummy":
                    clock.tick(args.fps)

            reason = reason or "yarıda bırakıldı"
            png = save_report(ref, course, mapview, driver.name, args.zorluk, reason,
                              ROOT / "data" / "karneler", scr, flow)
            print(f"[sinav] Sonuç: {'GEÇTİ' if ref.passed and reason == 'tamamlandı' else 'KALDI'}"
                  f" · {ref.score} puan · {len(ref.violations)} ihlal")
            print(f"[sinav] Karne: {png}")
            if os.environ.get("SDL_VIDEODRIVER") != "dummy":
                scr.surf.blit(pygame.image.load(str(png)), (0, 0))
                pygame.display.flip()
                waiting = True
                while waiting:
                    for e in pygame.event.get():
                        if e.type in (pygame.QUIT, pygame.KEYDOWN):
                            waiting = False
                    clock.tick(20)
        finally:
            try:
                ticker.shutdown(wait=True)
            except NameError:
                pass
            if bld_ids:
                sim.client.apply_batch([carla.command.DestroyActor(i) for i in bld_ids])
            flow.destroy()
            ref.destroy()
            if sudden:
                sudden.destroy()
            pygame.quit()


class Profiler:
    """PROFIL=1 ile her 100 karede bölüm bölüm ortalama süreyi yazar."""

    def __init__(self, on: bool):
        self.on, self.t, self.acc, self.n = on, time.perf_counter(), {}, 0

    def mark(self, name):
        if self.on:
            now = time.perf_counter()
            self.acc[name] = self.acc.get(name, 0.0) + now - self.t
            self.t = now

    def extra(self, name, v):
        if self.on:
            self.x = getattr(self, "x", {})
            self.x[name] = self.x.get(name, 0.0) + v

    def frame(self):
        if not self.on:
            return
        self.n += 1
        if self.n % 100 == 0:
            tot = sum(self.acc.values())
            print("[profil] " + " · ".join(f"{k} {v / self.n * 1000:.1f}" for k, v in self.acc.items())
                  + f" · toplam {tot / self.n * 1000:.1f} ms ({self.n / tot:.1f} fps)"
                  + "  [" + " · ".join(f"{k} {v / self.n * 1000:.1f}" for k, v in getattr(self, "x", {}).items()) + "]")


def jump_to_stage(stage: str, sim, course, flow, car, driver) -> None:
    """Aracı istenen aşamanın 60 m öncesine koyar, hazırlığı tamamlanmış sayar."""
    target = None
    if stage == "park" and flow.slot:
        target = flow.slot.route_cum - 60
    elif stage == "rampa" and flow.hill:
        target = course.cum[flow.hill[0]] - 60
    if target is None:
        print(f"[sinav] '{stage}' aşaması bu güzergâhta yok, baştan başlanıyor")
        return
    i = next(k for k, c in enumerate(course.cum) if c >= max(0.0, target))
    tf = course.route[i][0].transform
    sim.vehicle.set_transform(carla.Transform(tf.location + carla.Location(z=0.5), tf.rotation))
    sim.vehicle.set_target_velocity(carla.Vector3D())
    course.idx = i
    car.seatbelt = car.mirrors = car.engine = True
    car.handbrake = False
    flow.start_loc = tf.location
    flow.stage = "TRAFİK"
    flow.done_stages |= {"HAZIRLIK"}
    if stage == "park":
        flow.hill_state = "bitti"
        flow.done_stages |= {"RAMPA"}
    if hasattr(driver, "_prep_i"):
        driver._prep_i = len(driver.PREP)
    for _ in range(10):
        sim.tick()
    print(f"[sinav] '{stage}' aşamasından başlanıyor")


def _overlaps_road_any(world_map, b) -> bool:
    from otonom.terrain import _overlaps_road
    return _overlaps_road(world_map, b, 0.5)


if __name__ == "__main__":
    main()
