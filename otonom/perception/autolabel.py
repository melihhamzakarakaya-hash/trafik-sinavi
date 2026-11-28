"""CARLA'dan otomatik YOLO etiketi üretimi.

Kaynaklar:
- Instance segmentation kamerası: R kanalı = semantik etiket (CityScapes),
  G + B<<8 = nesne kimliği. Aktörlerde bu kimlik actor.id ile aynıdır
  (scripts/sign_probe.py ile doğrulandı).
- Araç / yaya / iki teker: piksel bloklarından 2B kutu (yalnızca görünen kısım).
- Levhalar: tag 8 blokları, kimliği bir levha aktörüyle eşleşiyorsa tipi
  aktörden alınır (dur, yol ver, hız 30/60/90).
- Trafik ışıkları: ışık kafası 3B kutuları kameraya izdüşürülür, rengi aktörün
  durumundan alınır. Işığın önünü mü yanını/arkasını mı gördüğümüzü, ışığın
  kontrol ettiği şeridin yönüyle kamera yönünü karşılaştırarak anlarız.
"""
from __future__ import annotations

from dataclasses import dataclass

import carla
import numpy as np

from otonom.perception.geometry import bbox_corners_world, box_2d, intrinsic_matrix, project_points

CLASSES = [
    "arac", "yaya", "iki_teker",
    "isik_kirmizi", "isik_sari", "isik_yesil",
    "dur", "yol_ver", "hiz_30", "hiz_60", "hiz_90",
]
CLS = {n: i for i, n in enumerate(CLASSES)}

# CARLA 0.9.14+ semantik etiketleri
TAG_TRAFFIC_LIGHT, TAG_TRAFFIC_SIGN = 7, 8
TAG_TO_CLASS = {12: "yaya", 14: "arac", 15: "arac", 16: "arac", 18: "iki_teker", 19: "iki_teker"}
SIGN_TYPES = {"traffic.stop": "dur", "traffic.yield": "yol_ver",
              "traffic.speed_limit.30": "hiz_30", "traffic.speed_limit.60": "hiz_60",
              "traffic.speed_limit.90": "hiz_90"}
TL_STATE = {carla.TrafficLightState.Red: "isik_kirmizi",
            carla.TrafficLightState.Yellow: "isik_sari",
            carla.TrafficLightState.Green: "isik_yesil"}


@dataclass
class Label:
    cls: int
    box: tuple[int, int, int, int]       # x1, y1, x2, y2 (piksel)

    def to_yolo(self, w: int, h: int) -> str:
        x1, y1, x2, y2 = self.box
        return (f"{self.cls} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")


class AutoLabeler:
    def __init__(self, world: carla.World, ego: carla.Vehicle, camera: carla.Sensor,
                 width: int, height: int, fov: float,
                 min_area: int = 120, min_h: int = 10, max_tl_dist: float = 70.0,
                 facing_cos: float = 0.7):
        self.world, self.ego, self.camera = world, ego, camera
        self.w, self.h = width, height
        self.K = intrinsic_matrix(width, height, fov)
        self.min_area, self.min_h = min_area, min_h
        self.max_tl_dist, self.facing_cos = max_tl_dist, facing_cos
        self.ego_id = ego.id & 0xFFFF
        m = world.get_map()

        # Levhalar: kimlik -> (sınıf, levhanın baktığı şeridin yön vektörü)
        self.signs: dict[int, tuple[str, np.ndarray]] = {}
        for a in world.get_actors().filter("traffic.*"):
            cls = SIGN_TYPES.get(a.type_id)
            if cls is None:
                continue
            tv = a.get_transform().transform(a.trigger_volume.location)
            self.signs[a.id & 0xFFFF] = (cls, _fwd(m.get_waypoint(tv).transform))

        # Işıklar: aktör, ışık kafası kutuları ve kontrol ettiği şerit yönleri (statik)
        self.lights = []
        for tl in world.get_actors().filter("traffic.traffic_light"):
            dirs = [_fwd(wp.transform) for wp in tl.get_stop_waypoints()]
            self.lights.append((tl, tl.get_light_boxes(), dirs))

    # ----------------------------------------------------------------------
    def label(self, inst_bgra: np.ndarray) -> list[Label]:
        tag = inst_bgra[:, :, 2]
        gid = inst_bgra[:, :, 1].astype(np.int32) | (inst_bgra[:, :, 0].astype(np.int32) << 8)
        key = (tag.astype(np.int32) << 16) | gid
        cam_tf = self.camera.get_transform()
        cam_fwd = _fwd(cam_tf)

        labels: list[Label] = []
        labels += self._blob_labels(tag, gid, key, cam_fwd)
        labels += self._light_labels(tag, gid, cam_tf, cam_fwd)
        return labels

    def _blob_labels(self, tag, gid, key, cam_fwd) -> list[Label]:
        wanted = np.isin(tag, list(TAG_TO_CLASS) + [TAG_TRAFFIC_SIGN])
        if not wanted.any():
            return []
        keys = key[wanted]
        ys, xs = np.nonzero(wanted)
        # Her kimlik için min/max koordinatları vektörel hesapla
        uniq, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
        x1 = np.full(len(uniq), self.w); y1 = np.full(len(uniq), self.h)
        x2 = np.zeros(len(uniq), int); y2 = np.zeros(len(uniq), int)
        np.minimum.at(x1, inv, xs); np.minimum.at(y1, inv, ys)
        np.maximum.at(x2, inv, xs); np.maximum.at(y2, inv, ys)

        out = []
        for k, n, a, b, c, d in zip(uniq, counts, x1, y1, x2, y2):
            t, i = int(k >> 16), int(k & 0xFFFF)
            if i == self.ego_id or n < self.min_area or (d - b) < self.min_h:
                continue
            if t == TAG_TRAFFIC_SIGN:
                sign = self.signs.get(i)
                # Bilinmeyen levha ya da levhanın arkası -> etiketleme
                if sign is None or np.dot(cam_fwd, sign[1]) < self.facing_cos:
                    continue
                cls = sign[0]
            else:
                cls = TAG_TO_CLASS[t]
            out.append(Label(CLS[cls], (int(a), int(b), int(c), int(d))))
        return out

    def _light_labels(self, tag, gid, cam_tf, cam_fwd) -> list[Label]:
        out = []
        cam_loc = cam_tf.location
        for tl, boxes, dirs in self.lights:
            if tl.get_location().distance(cam_loc) > self.max_tl_dist:
                continue
            if not dirs or max(np.dot(cam_fwd, d) for d in dirs) < self.facing_cos:
                continue                                    # ışığın önünü görmüyoruz
            cls = TL_STATE.get(tl.get_state())
            if cls is None:                                 # kapalı / bilinmiyor
                continue
            tl_id = tl.id & 0xFFFF
            for lb in boxes:
                uv, depth = project_points(bbox_corners_world(lb), cam_tf, self.K)
                box = box_2d(uv, depth, self.w, self.h)
                if box is None:
                    continue
                x1, y1, x2, y2 = box
                if (y2 - y1) < self.min_h or (x2 - x1) < 3:
                    continue
                # Örtüşme kontrolü: kutunun yeterli kısmı bu ışığın pikselleri mi?
                region = (tag[y1:y2 + 1, x1:x2 + 1] == TAG_TRAFFIC_LIGHT) & \
                         (gid[y1:y2 + 1, x1:x2 + 1] == tl_id)
                if region.mean() < 0.25:
                    continue
                out.append(Label(CLS[cls], box))
        return out


def _fwd(tf: carla.Transform) -> np.ndarray:
    """Yatay düzlemde birim ileri vektör."""
    f = tf.get_forward_vector()
    v = np.array([f.x, f.y])
    return v / (np.linalg.norm(v) + 1e-9)


COLORS = [(0, 200, 255), (255, 0, 255), (255, 200, 0), (0, 0, 255), (0, 220, 255),
          (0, 255, 0), (0, 0, 180), (180, 0, 180), (255, 255, 255), (200, 200, 200),
          (150, 150, 150)]


def draw_labels(img: np.ndarray, labels: list[Label], names=CLASSES,
                scores: list[float] | None = None) -> np.ndarray:
    import cv2
    out = img.copy()
    for j, lb in enumerate(labels):
        x1, y1, x2, y2 = lb.box
        c = COLORS[lb.cls % len(COLORS)]
        cv2.rectangle(out, (x1, y1), (x2, y2), c, 2)
        text = names[lb.cls] + (f" {scores[j]:.2f}" if scores else "")
        cv2.putText(out, text, (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1,
                    cv2.LINE_AA)
    return out
