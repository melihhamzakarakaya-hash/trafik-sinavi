"""CARLA bağlantısı, senkron mod, ego araç ve kamera yönetimi."""
from __future__ import annotations

import queue
import random
from dataclasses import dataclass

import carla
import numpy as np


@dataclass
class SimConfig:
    host: str = "localhost"
    port: int = 2000
    tm_port: int = 8000
    town: str | None = None          # None: açık olan haritayı kullan
    fps: int = 20                    # simülasyon adımı = 1/fps saniye
    vehicle: str = "vehicle.tesla.model3"
    cam_width: int = 800
    cam_height: int = 450
    cam_fov: int = 90
    seed: int | None = None
    npc_vehicles: int = 0            # trafiğe eklenecek NPC araç sayısı


class CarlaSession:
    """`with CarlaSession(cfg) as sim:` şeklinde kullanılır; çıkışta her şeyi temizler."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.actors: list[carla.Actor] = []
        self._cam_queue: queue.Queue = queue.Queue()
        self._orig_settings = None
        self.camera = None

    # ------------------------------------------------------------------ setup
    def __enter__(self) -> "CarlaSession":
        cfg = self.cfg
        if cfg.seed is not None:
            random.seed(cfg.seed)

        self.client = carla.Client(cfg.host, cfg.port)
        self.client.set_timeout(30.0)
        self.world = self.client.get_world()
        if cfg.town and not self.world.get_map().name.endswith(cfg.town):
            print(f"[sim] {cfg.town} yükleniyor...")
            self.world = self.client.load_world(cfg.town)
        self.map = self.world.get_map()

        # Senkron mod: simülasyon biz world.tick() deyince ilerler -> deterministik
        self._orig_settings = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / cfg.fps
        self.world.apply_settings(s)

        self.tm = self.client.get_trafficmanager(cfg.tm_port)
        self.tm.set_synchronous_mode(True)
        if cfg.seed is not None:
            self.tm.set_random_device_seed(cfg.seed)

        self.vehicle = self._spawn_ego()
        self.camera = self._attach_camera()
        if cfg.npc_vehicles:
            self._spawn_npcs(cfg.npc_vehicles)

        self.world.tick()
        print(f"[sim] Hazır: harita={self.map.name}, araç={self.vehicle.type_id}")
        return self

    def _spawn_ego(self) -> carla.Vehicle:
        bp = self.world.get_blueprint_library().find(self.cfg.vehicle)
        bp.set_attribute("role_name", "hero")
        points = self.map.get_spawn_points()
        random.shuffle(points)
        for sp in points:
            v = self.world.try_spawn_actor(bp, sp)
            if v is not None:
                self.actors.append(v)
                return v
        raise RuntimeError("Ego araç için boş spawn noktası bulunamadı")

    def _attach_camera(self) -> carla.Sensor:
        bp = self.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.cfg.cam_width))
        bp.set_attribute("image_size_y", str(self.cfg.cam_height))
        bp.set_attribute("fov", str(self.cfg.cam_fov))
        # Ön cama yakın, sürücü göz hizası
        tf = carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5))
        cam = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        cam.listen(self._cam_queue.put)
        self.actors.append(cam)
        return cam

    def _spawn_npcs(self, n: int) -> None:
        bps = [b for b in self.world.get_blueprint_library().filter("vehicle.*")
               if int(b.get_attribute("number_of_wheels")) == 4]
        points = self.map.get_spawn_points()
        random.shuffle(points)
        ego_loc = self.vehicle.get_location()
        count = 0
        for sp in points:
            if count >= n:
                break
            if sp.location.distance(ego_loc) < 15:
                continue
            v = self.world.try_spawn_actor(random.choice(bps), sp)
            if v:
                v.set_autopilot(True, self.cfg.tm_port)
                self.actors.append(v)
                count += 1
        print(f"[sim] {count} NPC araç eklendi")

    # ------------------------------------------------------------------- loop
    def tick(self, timeout: float = 5.0) -> tuple[int, np.ndarray]:
        """Simülasyonu bir adım ilerletir, o kareye ait BGR kamera görüntüsünü döndürür."""
        frame = self.world.tick()
        while True:
            img = self._cam_queue.get(timeout=timeout)
            if img.frame == frame:
                break
        arr = np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
        return frame, arr[:, :, :3].copy()   # BGRA -> BGR (OpenCV formatı)

    def speed(self) -> float:
        """Ego aracın hızı (m/s)."""
        v = self.vehicle.get_velocity()
        return float(np.sqrt(v.x ** 2 + v.y ** 2 + v.z ** 2))

    def follow_spectator(self) -> None:
        """Simülatör penceresindeki kamerayı aracın arkasına taşır."""
        tf = self.vehicle.get_transform()
        back = tf.transform(carla.Location(x=-8, z=4))
        self.world.get_spectator().set_transform(
            carla.Transform(back, carla.Rotation(pitch=-15, yaw=tf.rotation.yaw)))

    # ---------------------------------------------------------------- cleanup
    def __exit__(self, *exc) -> None:
        print("[sim] Temizleniyor...")
        try:
            if self.camera is not None:
                self.camera.stop()
        except Exception:
            pass
        self.client.apply_batch([carla.command.DestroyActor(a) for a in self.actors])
        if self._orig_settings is not None:
            self.world.apply_settings(self._orig_settings)
        try:
            self.tm.set_synchronous_mode(False)
        except Exception:
            pass
