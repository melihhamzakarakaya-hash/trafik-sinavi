"""2. adım: Otopilot sürerken klasik görüntü işlemeyle şerit tespiti.

    python apps/02_serit_tespiti.py               # sadece izle
    python apps/02_serit_tespiti.py --kaydet      # kareleri data/frames/ altına kaydet

Tuşlar: q/ESC çıkış · e kenar görüntüsünü aç/kapa
Kaydedilen kareler ileride derin öğrenme modeli eğitmek için veri seti olacak.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from otonom.cli import base_parser, sim_config
from otonom.hud import draw_hud
from otonom.perception.lane import LaneDetector
from otonom.sim import CarlaSession


def main():
    p = base_parser(__doc__)
    p.add_argument("--kaydet", action="store_true", help="Kareleri diske kaydet")
    p.add_argument("--kayit-araligi", type=int, default=10, help="Her N karede bir kaydet")
    args = p.parse_args()

    out_dir = ROOT / "data" / "frames" / time.strftime("%Y%m%d_%H%M%S")
    if args.kaydet:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[kayit] {out_dir}")

    with CarlaSession(sim_config(args)) as sim:
        sim.vehicle.set_autopilot(True, sim.cfg.tm_port)
        det = LaneDetector(sim.cfg.cam_width, sim.cfg.cam_height)
        show_edges, saved = False, 0
        while True:
            frame, img = sim.tick()
            sim.follow_spectator()

            if args.kaydet and frame % args.kayit_araligi == 0:
                cv2.imwrite(str(out_dir / f"{frame:08d}.jpg"), img)
                saved += 1

            res = det.detect(img)
            vis = det.draw(img, res)
            off = "-" if res.offset is None else f"{res.offset:+.2f}"
            vis = draw_hud(vis, [f"Hiz: {sim.speed() * 3.6:5.1f} km/h",
                                 f"Sol serit: {'VAR' if res.left else 'YOK'}",
                                 f"Sag serit: {'VAR' if res.right else 'YOK'}",
                                 f"Yanal sapma: {off}",
                                 f"Kayit: {saved}" if args.kaydet else "Kayit: kapali"])
            cv2.imshow("Serit Tespiti", vis)
            if show_edges:
                cv2.imshow("Kenarlar (Canny + ROI)", res.debug_edges)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("e"):
                show_edges = not show_edges
                if not show_edges:
                    cv2.destroyWindow("Kenarlar (Canny + ROI)")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
