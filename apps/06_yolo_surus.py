"""1.4c: Kamera tabanlı otonom sürüş. Kararları YOLO verir, simülatör bilgisi kullanılmaz.

  - Işık rengi, hız limiti, dur levhası, önümüzdeki yaya/araç: YOLO
  - Rota, Pure Pursuit, PID: 03_otonom_surus.py ile aynı

    python apps/06_yolo_surus.py --agirlik runs/detect/carla/weights/best.pt --npc 30 --yaya 40
    python apps/06_yolo_surus.py --town Town01 --hiz 50

Tuşlar: q/ESC çıkış · r rotayı çiz · v video kaydını aç/kapa
Ekranın sol üstünde, karşılaştırma için simülatörün gerçek ışık durumu da gösterilir.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import carla
import cv2

from otonom.cli import base_parser
from otonom.control.controllers import PurePursuit, SpeedController
from otonom.hud import draw_hud, steer_bar
from otonom.perception.autolabel import Label, draw_labels
from otonom.perception.detector import Detector
from otonom.planning.behavior import BehaviorPlanner
from otonom.planning.route import LaneRoute
from otonom.sim import CarlaSession, SimConfig

GT = {carla.TrafficLightState.Red: "kirmizi", carla.TrafficLightState.Yellow: "sari",
      carla.TrafficLightState.Green: "yesil"}


def main():
    p = base_parser(__doc__)
    p.add_argument("--agirlik", default=str(ROOT / "runs/detect/carla/weights/best.pt"))
    p.add_argument("--hiz", type=float, default=40.0, help="Azami hız (km/h)")
    p.add_argument("--yaya", type=int, default=0)
    p.add_argument("--conf", type=float, default=0.4)
    args = p.parse_args()

    cfg = SimConfig(host=args.host, port=args.port, town=args.town, fps=args.fps,
                    seed=args.seed, npc_vehicles=args.npc, npc_walkers=args.yaya)
    det = Detector(args.agirlik, conf=args.conf)
    writer = None

    with CarlaSession(cfg) as sim:
        dt = 1.0 / cfg.fps
        route = LaneRoute(sim.map, sim.vehicle)
        lateral = PurePursuit(sim.vehicle)
        longitudinal = SpeedController(dt)
        behavior = BehaviorPlanner(cfg.cam_width, cfg.cam_height, args.hiz, dt)
        draw_route = False
        t_last, fps = time.time(), 0.0

        while True:
            _, img = sim.tick()
            sim.follow_spectator()

            # --- Algılama
            t_det = time.time()
            dets = det(img)
            det_ms = (time.time() - t_det) * 1000

            # --- Planlama
            route.update()
            v = sim.speed()
            d_junc = route.distance_to_junction()
            v_ref = behavior.step(dets, v, d_junc)

            # --- Kontrol
            target = route.lookahead_point(lateral.lookahead(v))
            steer = lateral.step(target)
            throttle, brake = longitudinal.step(v_ref, v)
            sim.vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer,
                                                           brake=brake))

            # --- Görselleştirme
            if draw_route:
                route.draw(sim.world, life=2 * dt)
            gt = GT.get(sim.vehicle.get_traffic_light_state(), "-") \
                if sim.vehicle.is_at_traffic_light() else "-"
            now = time.time()
            fps = 0.9 * fps + 0.1 / max(1e-3, now - t_last)
            t_last = now
            vis = draw_labels(img, [Label(d.cls, d.box) for d in dets],
                              names=list(det.names.values()), scores=[d.conf for d in dets])
            vis = draw_hud(vis, [
                f"Durum: {behavior.state}",
                f"Hiz: {v * 3.6:5.1f} / {v_ref * 3.6:4.1f} km/h",
                f"Limit: {behavior.v_limit * 3.6:.0f} km/h",
                f"Isik (YOLO): {behavior.light}",
                f"Isik (gercek): {gt}",
                f"Kavsaga: {'-' if d_junc is None else f'{d_junc:.0f} m'}",
                f"YOLO: {det_ms:.0f} ms  FPS: {fps:.0f}",
            ])
            vis = steer_bar(vis, steer)
            cv2.imshow("YOLO ile Otonom Surus", vis)
            if writer is not None:
                writer.write(vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                draw_route = not draw_route
            if key == ord("v"):
                if writer is None:
                    path = ROOT / "data" / f"surus_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                             cfg.fps, (cfg.cam_width, cfg.cam_height))
                    print(f"[video] kayıt: {path}")
                else:
                    writer.release()
                    writer = None
                    print("[video] durduruldu")
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
