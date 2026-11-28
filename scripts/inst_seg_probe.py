"""Instance segmentation kodlamasını ve ışık kutusu izdüşümünü doğrulama betiği.

Aracı bir trafik ışığının durma çizgisine koyar, RGB + instance seg kaydeder,
piksel gruplarını ve yakındaki ışık/levha aktörlerinin id'lerini yazdırır.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import carla
import cv2
import numpy as np

from otonom.perception.geometry import (bbox_corners_world, box_2d, intrinsic_matrix,
                                        project_points)

W, H, FOV = 800, 450, 90
OUT = Path(__file__).resolve().parents[1] / "data" / "probe"
OUT.mkdir(parents=True, exist_ok=True)

client = carla.Client("localhost", 2000)
client.set_timeout(30)
world = client.get_world()
m = world.get_map()
s = world.get_settings()
orig = world.get_settings()
s.synchronous_mode, s.fixed_delta_seconds = True, 0.05
world.apply_settings(s)
actors = []
try:
    tls = world.get_actors().filter("traffic.traffic_light")
    signs = [a for a in world.get_actors() if a.type_id.startswith("traffic.")
             and a.type_id != "traffic.traffic_light"]
    print("Işık sayısı:", len(tls), "| Levha aktörleri:",
          sorted({a.type_id for a in signs}))
    tl = tls[0]
    wp = tl.get_stop_waypoints()[0]
    back = wp.previous(12.0)[0]
    tf = back.transform
    tf.location.z += 0.5
    bp = world.get_blueprint_library().find("vehicle.tesla.model3")
    ego = world.spawn_actor(bp, tf)
    actors.append(ego)
    cam_tf = carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5))
    q = {}
    for name in ("rgb", "instance_segmentation"):
        cbp = world.get_blueprint_library().find(f"sensor.camera.{name}")
        cbp.set_attribute("image_size_x", str(W))
        cbp.set_attribute("image_size_y", str(H))
        cbp.set_attribute("fov", str(FOV))
        c = world.spawn_actor(cbp, cam_tf, attach_to=ego)
        c.listen(lambda img, n=name: q.__setitem__(n, img))
        actors.append(c)
    for _ in range(30):
        world.tick()
    world.tick()
    rgb = np.frombuffer(q["rgb"].raw_data, np.uint8).reshape(H, W, 4)[:, :, :3].copy()
    inst = np.frombuffer(q["instance_segmentation"].raw_data, np.uint8).reshape(H, W, 4)
    cv2.imwrite(str(OUT / "rgb.png"), rgb)
    cv2.imwrite(str(OUT / "inst.png"), inst[:, :, :3])

    tag = inst[:, :, 2]                                       # BGRA: R = index 2
    gb = inst[:, :, 1].astype(np.int32) | (inst[:, :, 0].astype(np.int32) << 8)
    print("\nEtiket -> piksel sayısı:", {int(t): int((tag == t).sum()) for t in np.unique(tag)})
    for t in (7, 8, 12, 14):
        ids = np.unique(gb[tag == t])
        print(f"tag {t}: {len(ids)} instance, ilk id'ler: {ids[:10].tolist()}")

    print("\nIşık aktör id'leri (yakın):")
    loc = ego.get_location()
    near = sorted(tls, key=lambda a: a.get_location().distance(loc))[:4]
    K = intrinsic_matrix(W, H, FOV)
    cam = actors[1]
    vis = rgb.copy()
    for a in near:
        print(f"  id={a.id} (& 0xffff = {a.id & 0xffff}) state={a.state} "
              f"dist={a.get_location().distance(loc):.1f} m, "
              f"light_boxes={len(a.get_light_boxes())}")
        for lb in a.get_light_boxes():
            uv, d = project_points(bbox_corners_world(lb), cam.get_transform(), K)
            b = box_2d(uv, d, W, H)
            if b:
                cv2.rectangle(vis, b[:2], b[2:], (0, 0, 255), 2)
                frac = (tag[b[1]:b[3], b[0]:b[2]] == 7).mean()
                print(f"    kutu {b}, içindeki tag7 oranı={frac:.2f}")
    cv2.imwrite(str(OUT / "projection.png"), vis)
    print("\nKaydedildi:", OUT)
finally:
    client.apply_batch([carla.command.DestroyActor(a) for a in actors])
    world.apply_settings(orig)
