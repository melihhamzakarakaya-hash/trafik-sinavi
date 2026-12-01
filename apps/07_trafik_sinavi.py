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

Tuşlar (klavye sürücü): W/↑ gaz · S/↓ fren · A/D direksiyon · Space el freni
Z sol sinyal · C sağ sinyal · X sinyal kapat · R geri vites · ESC bitir
M mini harita · L şerit çizgileri (gerçek haritalarda açık) · N rota çizgisi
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
from otonom.exam.drivers import AutoDriver, KeyboardDriver, set_blinker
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


def draw_frame(scr: Screen, cam, ref: Referee, course: Course, driver, mapview: MapView,
               tf, show_map: bool, toasts: list, blink: int, t_now: float):
    scr.bgr(cam, (0, 0))
    v = ref.vehicle.get_velocity()
    kmh = math.hypot(v.x, v.y) * 3.6
    limit = ref.speed_limit()

    # sol üst: puan, hız, süre
    scr.panel((10, 10, 300, 150))
    col = (110, 230, 110) if ref.score >= PASS_SCORE and not ref.failed else (255, 90, 90)
    scr.text(f"Puan: {ref.score}", (22, 16), scr.f_big, col)
    over = kmh > limit + ref.tol
    scr.text(f"Hız: {kmh:4.0f} / {limit:.0f} km/h", (22, 62), scr.f_mid,
             (255, 90, 90) if over else (255, 255, 255))
    tl = f" / {ref.time_limit:.0f}" if ref.time_limit else ""
    scr.text(f"Süre: {ref.t:5.0f}{tl} sn", (22, 92))
    scr.text(f"{driver.name}  ·  ilerleme %{course.progress() * 100:.0f}", (22, 118), scr.f_small,
             (200, 200, 200))

    # üst orta: talimat
    instr, _, _ = course.next_instruction()
    r = scr.f_mid.size(instr)
    scr.panel((W // 2 - r[0] // 2 - 20, 12, r[0] + 40, 44))
    scr.text(instr, (W // 2, 34), scr.f_mid, (255, 220, 120), center=True)

    # sinyal okları
    on = int(t_now * 2.5) % 2 == 0
    for d, x in ((-1, W // 2 - 260), (1, W // 2 + 230)):
        c = (60, 230, 60) if blink == d and on else (70, 70, 70)
        pts = [(x, 34), (x + 30, 18), (x + 30, 50)] if d < 0 else [(x + 30, 34), (x, 18), (x, 50)]
        pygame.draw.polygon(scr.surf, c, pts)

    # sağ üst: mini harita
    if show_map:
        scr.bgr(mapview.inset(tf), (W - 270, 10))

    # alt: son ihlaller
    y = H - 50
    for msg, t0 in reversed(toasts[-4:]):
        if t_now - t0 > 5:
            continue
        w = scr.f_mid.size(msg)[0] + 30
        scr.panel((W // 2 - w // 2, y - 6, w, 36), 190)
        scr.text(msg, (W // 2, y + 12), scr.f_mid, (255, 110, 110), center=True)
        y -= 42
    if hasattr(driver, "state"):
        scr.text(f"Durum: {driver.state}", (22, H - 30), scr.f_small, (200, 200, 200))


def save_report(ref: Referee, course: Course, mapview: MapView, driver_name: str,
                level: int, reason: str, out_dir: Path, scr: Screen) -> Path:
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
    scr.text("İhlaller:" if ref.violations else "İhlal yok, tebrikler!", (x, 196), scr.f_mid)
    y = 230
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
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return png


def main():
    args = parse_args()
    if args.seed is not None:
        random.seed(args.seed)
    spec = CourseSpec.load(Path(args.parkur)) if args.parkur else None
    town, xodr = resolve_map(args, spec)
    lv = LEVELS[args.zorluk]
    cfg = SimConfig(host=args.host, port=args.port, town=town, xodr=xodr, fps=args.fps,
                    seed=args.seed, cam_width=W, cam_height=H, cam_fov=100)
    dt = 1.0 / args.fps

    with CarlaSession(cfg) as sim:
        sim.set_weather(lv["weather"])
        boxes, bld_ids = [], []
        if xodr and not args.binasiz:
            bjson = Path(xodr).with_name(Path(xodr).stem + "_binalar.json")
            if bjson.exists():
                proj = proj_from_xodr(sim.map.to_opendrive())
                dem = Path(xodr).with_name(Path(xodr).stem + "_yukseklik.npz")
                elev = Elevation(dem, proj) if dem.exists() else None
                boxes = building_boxes(bjson, proj, elev)
                bld_ids, boxes = spawn_buildings(sim.client, sim.world, boxes, sim.map)
        # Güzergâh
        if spec and spec.noktalar:
            course = Course(sim.map, course_locations(spec, sim.map), name=spec.ad)
        else:
            course = Course.random(sim.map, sim.spawn_points(), target_len=args.uzunluk)
        print(f"[sinav] {course.name}: {course.length:.0f} m, {len(course.maneuvers)} manevra")
        if xodr and not args.binasiz and not args.evsiz:
            houses = fill_houses(sim.map, boxes, near=course.points)
            h_ids, houses = spawn_buildings(sim.client, sim.world, houses)
            bld_ids += h_ids
            boxes += houses
        sim.vehicle.set_transform(course.start_transform)
        sim.vehicle.set_target_velocity(carla.Vector3D())
        if "Night" in lv["weather"]:
            sim.vehicle.set_light_state(carla.VehicleLightState(
                carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam))
        for _ in range(5):
            sim.tick()
        if lv["npc"]:
            sim._spawn_npcs(lv["npc"])
        if lv["walkers"]:
            try:
                sim._spawn_walkers(lv["walkers"])
            except RuntimeError as e:
                print(f"[sinav] yaya eklenemedi: {e}")

        limit = args.limit or (spec.hiz_limiti if spec else None)
        time_limit = args.sure or (spec.sure if spec else None) or (course.length / (22 / 3.6) + 60)
        ref = Referee(sim.world, sim.vehicle, speed_limit=limit, time_limit=time_limit)
        if args.surucu == "otonom":
            driver = AutoDriver(sim.world, sim.vehicle, course, ref, dt,
                                v_max_kmh=min(50, limit or 50))
        else:
            driver = KeyboardDriver(sim.vehicle)
        sudden = SuddenWalker(sim.world, course) if lv["sudden"] else None

        overlay = RoadOverlay(sim.map, W, H, cfg.cam_fov)
        show_lanes, show_route = bool(xodr), True
        mapview = MapView(sim.map)
        if boxes:
            mapview.add_buildings(boxes)
        mapview.set_route(course.points, course.checkpoints)
        scr = Screen()
        clock = pygame.time.Clock()
        toasts: list[tuple[str, float]] = []
        show_map, reason, end_t, stopped_at_end = True, None, None, 0.0
        print(f"[sinav] Zorluk {args.zorluk}: {lv['desc']} · süre sınırı {time_limit:.0f} sn")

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
                        driver.on_key(e.key)
                if reason and time.time() >= end_t:
                    break

                ctrl = driver.step(dt) if reason is None else carla.VehicleControl(brake=1.0)
                sim.vehicle.apply_control(ctrl)
                _, cam = sim.tick()
                sim.follow_spectator()
                tf = sim.vehicle.get_transform()

                if reason is None:
                    for v in ref.step(dt):
                        toasts.append((f"-{v.penalty}  {v.text}", time.time()))
                        mapview.mark(v.x, v.y)
                        print(f"[hakem] {v.t:6.1f}s  -{v.penalty:3d}  {v.text} {v.detail}")
                    dev = course.update(tf.location)
                    if dev > 12 and course.rejoin(tf.location) > 12:
                        ref._flag("rota_disi", cooldown=10.0)
                        if ref.violations[-1].code == "rota_disi" and ref.violations[-1].t == ref.t:
                            toasts.append(("-10  Sınav güzergâhından saptı", time.time()))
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
                    kmh = sim.speed() * 3.6
                    if course.remaining() < 8 and tf.location.distance(course.end) < 10 and kmh < 1:
                        stopped_at_end += dt
                        if stopped_at_end > 1.0:
                            reason = "tamamlandı"
                    if ref.failed:
                        reason = "ağır ihlal"
                    elif ref.t > time_limit * 1.5:
                        reason = "süre bitti"
                    elif args.max_sure and ref.t > args.max_sure:
                        reason = "test süresi"
                    if reason:
                        end_t = time.time() + 2.5
                        set_blinker(sim.vehicle, 0)
                        print(f"[sinav] Bitti: {reason}")

                cam_tf = sim.camera.get_transform()
                if show_lanes:
                    cam = overlay.draw_lanes(cam, cam_tf)
                if show_route and reason is None:
                    cam = overlay.draw_route(cam, cam_tf, course.points, course.idx)
                blink = getattr(driver, "blinker", 0)
                draw_frame(scr, cam, ref, course, driver, mapview, tf, show_map, toasts, blink,
                           time.time())
                if reason:
                    ok = ref.passed and reason == "tamamlandı"
                    scr.panel((W // 2 - 220, H // 2 - 50, 440, 100), 200)
                    scr.text(("GEÇTİ" if ok else "KALDI") + f"  ·  {ref.score} puan",
                             (W // 2, H // 2), scr.f_big,
                             (110, 230, 110) if ok else (255, 90, 90), center=True)
                pygame.display.flip()
                if args.ekran_kaydet and reason is None:
                    step = int(round(ref.t / dt))
                    if step % max(1, int(args.ekran_kaydet * args.fps)) == 0:
                        (ROOT / "data" / "ekran").mkdir(parents=True, exist_ok=True)
                        pygame.image.save(scr.surf, str(ROOT / "data" / "ekran" / f"kare_{step:05d}.jpg"))
                clock.tick(args.fps)

            reason = reason or "yarıda bırakıldı"
            png = save_report(ref, course, mapview, driver.name, args.zorluk, reason,
                              ROOT / "data" / "karneler", scr)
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
            if bld_ids:
                sim.client.apply_batch([carla.command.DestroyActor(i) for i in bld_ids])
            ref.destroy()
            if sudden:
                sudden.destroy()
            pygame.quit()


if __name__ == "__main__":
    main()
