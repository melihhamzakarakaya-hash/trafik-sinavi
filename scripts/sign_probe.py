"""Levha aktörlerinin instance seg id'leriyle eşleşip eşleşmediğini test eder."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import carla, cv2, numpy as np
W, H, FOV = 800, 450, 90
OUT = Path(__file__).resolve().parents[1] / "data" / "probe"
client = carla.Client("localhost", 2000); client.set_timeout(60)
town = sys.argv[1] if len(sys.argv) > 1 else None
world = client.load_world(town) if town else client.get_world()
m = world.get_map(); orig = world.get_settings(); s = world.get_settings()
s.synchronous_mode, s.fixed_delta_seconds = True, 0.05; world.apply_settings(s)
actors = []
try:
    signs = [a for a in world.get_actors() if a.type_id.startswith("traffic.") and a.type_id != "traffic.traffic_light"]
    from collections import Counter
    print(m.name, Counter(a.type_id for a in signs))
    for typ in ("traffic.stop", "traffic.speed_limit"):
        cand = [a for a in signs if a.type_id.startswith(typ)]
        if not cand: continue
        a = cand[0]
        tv = a.get_transform().transform(a.trigger_volume.location)
        wp = m.get_waypoint(tv)
        tf = (wp.previous(10.0) or [wp])[0].transform; tf.location.z += 0.5
        ego = world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"), tf); actors.append(ego)
        q = {}
        cbp = world.get_blueprint_library().find("sensor.camera.instance_segmentation")
        for k, v in (("image_size_x", W), ("image_size_y", H), ("fov", FOV)): cbp.set_attribute(k, str(v))
        cam = world.spawn_actor(cbp, carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5)), attach_to=ego); actors.append(cam)
        rbp = world.get_blueprint_library().find("sensor.camera.rgb")
        for k, v in (("image_size_x", W), ("image_size_y", H), ("fov", FOV)): rbp.set_attribute(k, str(v))
        rc = world.spawn_actor(rbp, cam.get_transform() if False else carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5)), attach_to=ego); actors.append(rc)
        cam.listen(lambda i: q.__setitem__("i", i)); rc.listen(lambda i: q.__setitem__("r", i))
        for _ in range(20): world.tick()
        inst = np.frombuffer(q["i"].raw_data, np.uint8).reshape(H, W, 4)
        rgb = np.frombuffer(q["r"].raw_data, np.uint8).reshape(H, W, 4)[:, :, :3]
        tag = inst[:, :, 2]; gid = inst[:, :, 1].astype(int) | (inst[:, :, 0].astype(int) << 8)
        print(f"\n{a.type_id} id={a.id} konum={a.get_location()} bbox ext={a.bounding_box.extent}")
        for i in np.unique(gid[tag == 8]):
            ys, xs = np.where((tag == 8) & (gid == i))
            print(f"  tag8 inst {i}: {len(xs)} px, kutu=({xs.min()},{ys.min()},{xs.max()},{ys.max()})")
        cv2.imwrite(str(OUT / f"{typ.split('.')[1]}_rgb.png"), rgb)
        rc.stop(); cam.stop(); world.tick()
        for x in (rc, cam, ego): x.destroy()
        world.tick()
        actors.clear()
finally:
    client.apply_batch([carla.command.DestroyActor(a) for a in actors]); world.apply_settings(orig)
