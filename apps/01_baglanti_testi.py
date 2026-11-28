"""1. adım: CARLA'ya bağlan, araç + kamera oluştur, otopilotla sür, görüntüyü göster.

Çalıştırma (CARLA açıkken):
    python apps/01_baglanti_testi.py
Çıkış: pencerede 'q' ya da ESC
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from otonom.cli import base_parser, sim_config
from otonom.hud import draw_hud
from otonom.sim import CarlaSession


def main():
    args = base_parser(__doc__).parse_args()
    with CarlaSession(sim_config(args)) as sim:
        sim.vehicle.set_autopilot(True, sim.cfg.tm_port)
        t0, n = time.time(), 0
        while True:
            _, img = sim.tick()
            sim.follow_spectator()
            n += 1
            fps = n / (time.time() - t0)
            img = draw_hud(img, [f"Harita: {sim.map.name.split('/')[-1]}",
                                 f"Hiz: {sim.speed() * 3.6:5.1f} km/h",
                                 f"FPS: {fps:4.1f}"])
            cv2.imshow("CARLA - Baglanti Testi", img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
