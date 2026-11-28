"""Kamera geometrisi: 3B dünya noktalarını 2B görüntüye izdüşürme."""
from __future__ import annotations

import math

import carla
import numpy as np


def intrinsic_matrix(width: int, height: int, fov_deg: float) -> np.ndarray:
    """İğne deliği (pinhole) kamera iç parametre matrisi K."""
    f = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    return np.array([[f, 0, width / 2.0],
                     [0, f, height / 2.0],
                     [0, 0, 1.0]])


def project_points(points_world: np.ndarray, camera_tf: carla.Transform,
                   K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N,3) dünya noktaları -> (N,2) piksel koordinatı ve (N,) derinlik (m).

    Derinlik <= 0 olan noktalar kameranın arkasındadır.
    """
    world_to_cam = np.array(camera_tf.get_inverse_matrix())
    pts = np.c_[points_world, np.ones(len(points_world))].T          # (4,N)
    cam = world_to_cam @ pts                                          # UE: x ileri, y sağ, z yukarı
    # UE kamera ekseni -> standart görüntü ekseni (x sağ, y aşağı, z ileri)
    std = np.stack([cam[1], -cam[2], cam[0]])
    depth = std[2]
    uv = (K @ std)[:2] / np.where(np.abs(depth) < 1e-6, 1e-6, depth)
    return uv.T, depth


def bbox_corners_world(bb: carla.BoundingBox, tf: carla.Transform | None = None) -> np.ndarray:
    """BoundingBox'ın 8 köşesini dünya koordinatında (8,3) döndürür.

    `tf` verilirse kutu aktöre göre yereldir (actor.bounding_box); verilmezse
    kutu zaten dünya koordinatındadır (get_level_bbs, get_light_boxes).
    """
    verts = bb.get_world_vertices(tf if tf is not None else carla.Transform())
    return np.array([[v.x, v.y, v.z] for v in verts])


def box_2d(uv: np.ndarray, depth: np.ndarray, width: int, height: int,
           min_depth: float = 0.5) -> tuple[int, int, int, int] | None:
    """İzdüşürülmüş köşelerden görüntü içine kırpılmış 2B kutu (x1,y1,x2,y2)."""
    if np.any(depth < min_depth):
        return None
    x1, y1 = uv.min(axis=0)
    x2, y2 = uv.max(axis=0)
    if x2 < 0 or y2 < 0 or x1 >= width or y1 >= height:
        return None
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(width - 1, int(x2)), min(height - 1, int(y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2
