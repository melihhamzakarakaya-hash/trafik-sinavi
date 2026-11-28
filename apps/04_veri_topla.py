"""1.4a: YOLO için otomatik etiketli veri seti toplama.

Ego araç otopilotla şehirde dolaşır. Belirli aralıklarla RGB kare ve onun
otomatik YOLO etiketi kaydedilir. Haritalar ve hava durumu değiştirilerek
veri çeşitlendirilir.

    python apps/04_veri_topla.py --goster                        # önizleme
    python apps/04_veri_topla.py --kare 1500                     # harita başına 1500 kare
    python apps/04_veri_topla.py --haritalar Town01 Town03 --kare 500

Çıktı (YOLO formatı):
    data/carla_yolo/images/{train,val}/*.jpg
    data/carla_yolo/labels/{train,val}/*.txt
    data/carla_yolo/dataset.yaml
"""
import hashlib
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from otonom.hud import draw_hud
from otonom.perception.autolabel import CLASSES, AutoLabeler, draw_labels
from otonom.sim import WEATHER_PRESETS, CarlaSession, SimConfig, to_bgra

DEFAULT_TOWNS = ["Town01", "Town02", "Town03", "Town05", "Town10HD_Opt"]


def split_of(town: str, tick: int, val_ratio: float) -> str:
    # Ardışık kareler birbirine çok benzer. Rastgele bölersek val seti train'e
    # sızar. Bu yüzden 400 tick'lik (20 sn) blokları bütün olarak ayırıyoruz.
    h = int(hashlib.md5(f"{town}-{tick // 400}".encode()).hexdigest(), 16)
    return "val" if (h % 1000) / 1000 < val_ratio else "train"


def collect_town(town: str, args, out: Path, stats: Counter) -> bool:
    cfg = SimConfig(host=args.host, port=args.port, town=town, seed=args.seed,
                    npc_vehicles=args.npc, npc_walkers=args.yaya,
                    extra_cameras=["instance_segmentation"])
    with CarlaSession(cfg) as sim:
        sim.vehicle.set_autopilot(True, cfg.tm_port)
        sim.tm.ignore_lights_percentage(sim.vehicle, 0)
        sim.tm.vehicle_percentage_speed_difference(sim.vehicle, -10)   # biraz hızlı git
        labeler = AutoLabeler(sim.world, sim.vehicle, sim.cameras["instance_segmentation"],
                              cfg.cam_width, cfg.cam_height, cfg.cam_fov)
        town_short = town.replace("_Opt", "")
        saved, tick, stuck = 0, 0, 0
        t0 = time.time()
        sim.set_weather(random.choice(WEATHER_PRESETS))

        while saved < args.kare:
            frame, img = sim.tick()
            tick += 1
            sim.follow_spectator()
            v = sim.speed()

            # Hava durumunu düzenli aralıklarla değiştir
            if tick % args.hava_araligi == 0:
                w = random.choice(WEATHER_PRESETS)
                sim.set_weather(w)
                print(f"  [hava] {w}")

            # Trafikte kilitlendiyse rastgele başka bir yere ışınla
            stuck = stuck + 1 if v < 0.1 else 0
            if stuck > 600:
                sim.vehicle.set_transform(random.choice(sim.map.get_spawn_points()))
                stuck = 0
                print("  [kilit] araç ışınlandı")
                continue

            if tick % args.aralik:
                continue
            # Dururken (ışıkta beklerken) aynı kareyi tekrar tekrar kaydetme
            if v < 0.5 and tick % (args.aralik * 6):
                continue

            labels = labeler.label(to_bgra(sim.images["instance_segmentation"]))
            if not labels and random.random() > args.bos_orani:
                continue

            split = split_of(town_short, tick, args.val_orani)
            name = f"{town_short}_{frame:08d}"
            cv2.imwrite(str(out / "images" / split / f"{name}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            (out / "labels" / split / f"{name}.txt").write_text(
                "\n".join(lb.to_yolo(cfg.cam_width, cfg.cam_height) for lb in labels))
            saved += 1
            for lb in labels:
                stats[CLASSES[lb.cls]] += 1

            if saved % 100 == 0:
                rate = saved / (time.time() - t0)
                print(f"  {town_short}: {saved}/{args.kare} kare ({rate:.1f} kare/sn)")

            if args.goster:
                vis = draw_labels(img, labels)
                vis = draw_hud(vis, [f"{town_short}  kayit: {saved}/{args.kare}",
                                     f"etiket: {len(labels)}  hiz: {v * 3.6:.0f} km/h"])
                cv2.imshow("Veri Toplama", vis)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    return False
    return True


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=2000)
    p.add_argument("--haritalar", nargs="+", default=DEFAULT_TOWNS)
    p.add_argument("--kare", type=int, default=1000, help="Harita başına kaydedilecek kare")
    p.add_argument("--aralik", type=int, default=10, help="Her N tick'te bir kaydet (20 tick = 1 sn)")
    p.add_argument("--npc", type=int, default=40)
    p.add_argument("--yaya", type=int, default=60)
    p.add_argument("--hava-araligi", type=int, default=1200)
    p.add_argument("--val-orani", type=float, default=0.15)
    p.add_argument("--bos-orani", type=float, default=0.1,
                   help="Etiketsiz karelerin kaçta kaçı tutulsun (negatif örnek)")
    p.add_argument("--cikti", default=str(ROOT / "data" / "carla_yolo"))
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--goster", action="store_true", help="Etiketli önizleme penceresi")
    args = p.parse_args()

    out = Path(args.cikti)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "dataset.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n{names}\n")

    stats: Counter = Counter()
    for town in args.haritalar:
        print(f"\n=== {town} ===")
        if not collect_town(town, args, out, stats):
            break
    cv2.destroyAllWindows()

    n_train = len(list((out / "images" / "train").glob("*.jpg")))
    n_val = len(list((out / "images" / "val").glob("*.jpg")))
    print(f"\nToplam: train={n_train}, val={n_val}")
    print("Bu oturumdaki etiket dağılımı:")
    for c in CLASSES:
        print(f"  {c:14s} {stats[c]}")


if __name__ == "__main__":
    main()
