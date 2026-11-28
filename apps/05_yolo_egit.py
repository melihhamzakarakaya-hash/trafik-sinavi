"""1.4b: Toplanan CARLA veri setiyle YOLO eğitimi (RTX 4060).

    python apps/05_yolo_egit.py                       # varsayılan: küçük (s) model, 80 epoch
    python apps/05_yolo_egit.py --model yolo11n.pt --epoch 40   # hızlı deneme
    python apps/05_yolo_egit.py --devam runs/detect/carla/weights/last.pt

Sonuç: runs/detect/<ad>/weights/best.pt  (+ grafikler, karışıklık matrisi)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri", default=str(ROOT / "data" / "carla_yolo" / "dataset.yaml"))
    p.add_argument("--model", default="yolo11s.pt", help="Ön-eğitimli başlangıç ağırlığı")
    p.add_argument("--epoch", type=int, default=80)
    # Trafik ışıkları küçük nesneler: 640 yerine 800 piksel genişlik daha iyi sonuç verir
    p.add_argument("--imgsz", type=int, default=800)
    p.add_argument("--batch", type=int, default=12, help="8 GB VRAM için 12 güvenli")
    p.add_argument("--ad", default="carla")
    p.add_argument("--devam", default=None, help="Yarım kalan eğitimi last.pt'den sürdür")
    args = p.parse_args()

    from ultralytics import YOLO

    if args.devam:
        YOLO(args.devam).train(resume=True)
        return

    model = YOLO(args.model)
    model.train(
        data=args.veri,
        epochs=args.epoch,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        workers=6,
        project=str(ROOT / "runs" / "detect"),
        name=args.ad,
        exist_ok=True,
        patience=20,              # 20 epoch iyileşme olmazsa dur
        cos_lr=True,
        close_mosaic=10,
        # Veri artırma: renk değişimi faydalı. Yatay çevirme kapalı, çünkü sağdan
        # akan trafik ve levha yazıları (30/60/90) aynalanınca anlam değişir.
        fliplr=0.0,
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.4,
        plots=True,
    )
    metrics = model.val(data=args.veri, imgsz=args.imgsz, split="val")
    print("\nmAP50-95:", round(metrics.box.map, 4), " mAP50:", round(metrics.box.map50, 4))


if __name__ == "__main__":
    sys.exit(main())
