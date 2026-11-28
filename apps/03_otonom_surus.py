"""3. adım: Kendi yazdığımız kontrolcülerle otonom sürüş (CARLA otopilotu KAPALI).

  - Rota: harita waypoint'leri (kavşakta rastgele yön)
  - Direksiyon: Pure Pursuit
  - Hız: PID, virajdan önce yavaşlama
  - Kırmızı ışıkta durma (şimdilik simülatörden gelen gerçek bilgiyle;
    sonraki aşamada YOLO ile kameradan tespit edeceğiz)

    python apps/03_otonom_surus.py --hiz 40 --npc 30

Tuşlar: q/ESC çıkış · r rotayı simülatörde çiz · l şerit tespitini aç/kapa
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import carla
import cv2

from otonom.cli import base_parser, sim_config
from otonom.control.controllers import PurePursuit, SpeedController
from otonom.hud import draw_hud, steer_bar
from otonom.perception.lane import LaneDetector
from otonom.planning.route import LaneRoute
from otonom.sim import CarlaSession


def target_speed(v_max: float, curvature: float, red_light: bool) -> float:
    if red_light:
        return 0.0
    # Önümüzdeki yol ne kadar kıvrımlıysa o kadar yavaşla (min %35)
    factor = max(0.35, 1.0 - 0.45 * curvature)
    return v_max * factor


def main():
    p = base_parser(__doc__)
    p.add_argument("--hiz", type=float, default=35.0, help="Azami hız (km/h)")
    args = p.parse_args()

    with CarlaSession(sim_config(args)) as sim:
        dt = 1.0 / sim.cfg.fps
        route = LaneRoute(sim.map, sim.vehicle)
        lateral = PurePursuit(sim.vehicle)
        longitudinal = SpeedController(dt)
        lanes = LaneDetector(sim.cfg.cam_width, sim.cfg.cam_height)
        v_max = args.hiz / 3.6
        draw_route, show_lanes = False, True
        t0, n = time.time(), 0
        print(f"[surus] dingil mesafesi={lateral.wheelbase:.2f} m, "
              f"max direksiyon={lateral.max_steer * 57.3:.0f}°")

        while True:
            _, img = sim.tick()
            sim.follow_spectator()
            n += 1

            # --- Planlama
            route.update()
            v = sim.speed()
            red = (sim.vehicle.is_at_traffic_light() and
                   sim.vehicle.get_traffic_light_state() == carla.TrafficLightState.Red)
            v_ref = target_speed(v_max, route.upcoming_curvature(), red)

            # --- Kontrol
            target = route.lookahead_point(lateral.lookahead(v))
            steer = lateral.step(target)
            throttle, brake = longitudinal.step(v_ref, v)
            sim.vehicle.apply_control(carla.VehicleControl(
                throttle=throttle, steer=steer, brake=brake))

            # --- Görselleştirme
            if draw_route:
                route.draw(sim.world, life=2 * dt)
                sim.world.debug.draw_point(target + carla.Location(z=0.5), size=0.15,
                                           color=carla.Color(255, 0, 0), life_time=2 * dt)
            vis = img
            if show_lanes:
                vis = lanes.draw(img, lanes.detect(img))
            vis = draw_hud(vis, [f"Hiz: {v * 3.6:5.1f} / {v_ref * 3.6:4.1f} km/h",
                                 f"Gaz: {throttle:.2f}  Fren: {brake:.2f}",
                                 f"Direksiyon: {steer:+.2f}",
                                 f"Isik: {'KIRMIZI - DUR' if red else 'serbest'}",
                                 f"FPS: {n / (time.time() - t0):4.1f}"])
            vis = steer_bar(vis, steer)
            cv2.imshow("Otonom Surus", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("r"):
                draw_route = not draw_route
            if key == ord("l"):
                show_lanes = not show_lanes
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
