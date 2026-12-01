"""CARLA bağlantısı, senkron mod, ego araç, kameralar ve trafik yönetimi."""
from __future__ import annotations

import queue
import random
from dataclasses import dataclass, field

import carla
import numpy as np

# Veri çeşitliliği için kullanılan hava durumu ön ayarları
WEATHER_PRESETS = [
    "ClearNoon", "CloudyNoon", "WetNoon", "WetCloudyNoon", "MidRainyNoon",
    "ClearSunset", "CloudySunset", "WetSunset", "SoftRainSunset", "ClearNight",
]


@dataclass
class SimConfig:
    host: str = "localhost"
    port: int = 2000
    tm_port: int = 8100               # 8000 sık kullanılan bir port, çakışmasın
    town: str | None = None          # None: açık olan haritayı kullan
    xodr: str | None = None          # OpenDRIVE dosyası (örn. OSM'den çevrilmiş gerçek yollar)
    spawn: carla.Transform | None = None   # ego aracın başlangıcı (None: rastgele)
    fps: int = 20                    # simülasyon adımı = 1/fps saniye
    vehicle: str = "vehicle.tesla.model3"
    cam_width: int = 800
    cam_height: int = 450
    cam_fov: int = 90
    seed: int | None = None
    npc_vehicles: int = 0            # trafiğe eklenecek NPC araç sayısı
    npc_walkers: int = 0             # kaldırımda yürüyen yaya sayısı
    pedestrians: bool = True         # OpenDRIVE haritasında yaya navigasyonu üretilsin mi
    # RGB'ye ek olarak aynı konuma takılacak kameralar, örn. ["instance_segmentation"]
    extra_cameras: list[str] = field(default_factory=list)


class CarlaSession:
    """`with CarlaSession(cfg) as sim:` şeklinde kullanılır; çıkışta her şeyi temizler."""

    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.actors: list[carla.Actor] = []
        self.walker_controllers: list[carla.Actor] = []
        self.cameras: dict[str, carla.Sensor] = {}
        self._queues: dict[str, queue.Queue] = {}
        self.images: dict[str, carla.Image] = {}      # son tick'in ham görüntüleri
        self._orig_settings = None
        self.camera = None

    # ------------------------------------------------------------------ setup
    def __enter__(self) -> "CarlaSession":
        cfg = self.cfg
        if cfg.seed is not None:
            random.seed(cfg.seed)

        self.client = carla.Client(cfg.host, cfg.port)
        self.client.set_timeout(60.0)
        self.world = self.client.get_world()
        if cfg.xodr:
            from otonom.osm import load_xodr_world
            print(f"[sim] {cfg.xodr} yükleniyor...")
            self.world = load_xodr_world(self.client, cfg.xodr, pedestrians=cfg.pedestrians)
        elif cfg.town and not self.world.get_map().name.endswith(cfg.town):
            print(f"[sim] {cfg.town} yükleniyor...")
            self.world = self.client.load_world(cfg.town)
        self.map = self.world.get_map()

        # Senkron mod: simülasyon biz world.tick() deyince ilerler -> deterministik
        self._orig_settings = self.world.get_settings()
        s = self.world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = 1.0 / cfg.fps
        self.world.apply_settings(s)

        self.tm = None                    # trafik yöneticisi yalnızca NPC eklenince açılır (her karede bekletir)

        self.vehicle = self._spawn_ego()
        self.camera = self._attach_camera("rgb")
        for name in cfg.extra_cameras:
            self._attach_camera(name)
        if cfg.npc_vehicles:
            self._spawn_npcs(cfg.npc_vehicles)
        if cfg.npc_walkers:
            self._spawn_walkers(cfg.npc_walkers)

        self.world.tick()
        print(f"[sim] Hazır: harita={self.map.name}, araç={self.vehicle.type_id}")
        return self

    def _spawn_ego(self) -> carla.Vehicle:
        bp = self.world.get_blueprint_library().find(self.cfg.vehicle)
        bp.set_attribute("role_name", "hero")
        points = self.spawn_points()
        random.shuffle(points)
        if self.cfg.spawn is not None:
            points.insert(0, self.cfg.spawn)
        for sp in points:
            v = self.world.try_spawn_actor(bp, sp)
            if v is not None:
                self.actors.append(v)
                return v
        raise RuntimeError("Ego araç için boş spawn noktası bulunamadı")

    def spawn_points(self) -> list[carla.Transform]:
        """Haritanın spawn noktaları; OSM'den üretilen haritalarda olmayabilir,
        o zaman şerit üzerindeki waypoint'lerden üretilir."""
        points = list(self.map.get_spawn_points())
        if not points:
            for wp in self.map.generate_waypoints(25.0):
                if wp.lane_type == carla.LaneType.Driving and not wp.is_junction:
                    tf = wp.transform
                    points.append(carla.Transform(tf.location + carla.Location(z=0.6),
                                                  tf.rotation))
        return points

    def _attach_camera(self, kind: str) -> carla.Sensor:
        bp = self.world.get_blueprint_library().find(f"sensor.camera.{kind}")
        bp.set_attribute("image_size_x", str(self.cfg.cam_width))
        bp.set_attribute("image_size_y", str(self.cfg.cam_height))
        bp.set_attribute("fov", str(self.cfg.cam_fov))
        _tune_rgb(bp)
        # Ön cama yakın, sürücü göz hizası. Tüm kameralar aynı konumda -> pikseller örtüşür
        tf = carla.Transform(carla.Location(x=1.5, z=1.5), carla.Rotation(pitch=-5))
        cam = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        q: queue.Queue = queue.Queue()
        cam.listen(q.put)
        self.actors.append(cam)
        self.cameras[kind] = cam
        self._queues[kind] = q
        return cam

    def attach_camera(self, name: str, kind: str, tf: carla.Transform, width: int, height: int,
                      fov: float) -> carla.Sensor:
        """Ek kamera (ör. geri görüş); tick() her karede görüntüsünü self.images[name]'e koyar."""
        bp = self.world.get_blueprint_library().find(f"sensor.camera.{kind}")
        _tune_rgb(bp)
        bp.set_attribute("image_size_x", str(width))
        bp.set_attribute("image_size_y", str(height))
        bp.set_attribute("fov", str(fov))
        cam = self.world.spawn_actor(bp, tf, attach_to=self.vehicle)
        q: queue.Queue = queue.Queue()
        cam.listen(q.put)
        self.actors.append(cam)
        self.cameras[name] = cam
        self._queues[name] = q
        return cam

    def detach_camera(self, name: str) -> None:
        cam = self.cameras.pop(name, None)
        self._queues.pop(name, None)
        self.images.pop(name, None)
        if cam is not None:
            try:
                cam.stop()
                cam.destroy()
            except RuntimeError:
                pass
            if cam in self.actors:
                self.actors.remove(cam)

    def _ensure_tm(self):
        if self.tm is None:
            self.tm = self.client.get_trafficmanager(self.cfg.tm_port)
            self.tm.set_synchronous_mode(True)
            if self.cfg.seed is not None:
                self.tm.set_random_device_seed(self.cfg.seed)
        return self.tm

    def _spawn_npcs(self, n: int, near=None, radius: float = 350.0) -> None:
        """n NPC araç; near (Location listesi) verilirse yalnızca onlara yakın noktalardan."""
        self._ensure_tm()
        bps = [b for b in self.world.get_blueprint_library().filter("vehicle.*")
               if int(b.get_attribute("number_of_wheels")) == 4]
        bikes = [b for b in self.world.get_blueprint_library().filter("vehicle.*")
                 if int(b.get_attribute("number_of_wheels")) == 2]
        points = self.spawn_points()
        if near:
            P = np.array([(p.x, p.y) for p in near[::5]])
            points = [sp for sp in points
                      if np.min(np.hypot(P[:, 0] - sp.location.x, P[:, 1] - sp.location.y)) < radius]
        random.shuffle(points)
        ego_loc = self.vehicle.get_location()
        count = 0
        for sp in points:
            if count >= n:
                break
            if sp.location.distance(ego_loc) < 15:
                continue
            pool = bikes if bikes and random.random() < 0.15 else bps
            v = self.world.try_spawn_actor(random.choice(pool), sp)
            if v:
                v.set_autopilot(True, self.cfg.tm_port)
                self.actors.append(v)
                count += 1
        print(f"[sim] {count} NPC araç eklendi")

    def _spawn_walkers(self, n: int) -> None:
        lib = self.world.get_blueprint_library()
        walker_bps = lib.filter("walker.pedestrian.*")
        ctrl_bp = lib.find("controller.ai.walker")
        walkers = []
        for _ in range(n * 2):                      # bazı noktalar dolu olabilir
            if len(walkers) >= n:
                break
            loc = self.world.get_random_location_from_navigation()
            if loc is None:
                continue
            bp = random.choice(walker_bps)
            if bp.has_attribute("is_invincible"):
                bp.set_attribute("is_invincible", "false")
            w = self.world.try_spawn_actor(bp, carla.Transform(loc + carla.Location(z=1)))
            if w:
                walkers.append(w)
        self.world.tick()
        for w in walkers:
            c = self.world.spawn_actor(ctrl_bp, carla.Transform(), attach_to=w)
            self.walker_controllers.append(c)
            self.actors.append(w)
        self.world.tick()
        self.world.set_pedestrians_cross_factor(0.2)   # %20'si yoldan karşıya geçer
        for c in self.walker_controllers:
            c.start()
            c.go_to_location(self.world.get_random_location_from_navigation())
            c.set_max_speed(1.0 + random.random() * 0.8)
        print(f"[sim] {len(walkers)} yaya eklendi")

    # ---------------------------------------------------------------- weather
    def set_weather(self, name: str) -> None:
        self.world.set_weather(getattr(carla.WeatherParameters, name))

    # ------------------------------------------------------------------- loop
    def tick(self, timeout: float = 10.0) -> tuple[int, np.ndarray]:
        """Simülasyonu bir adım ilerletir, o kareye ait BGR kamera görüntüsünü döndürür.

        Ek kameraların ham görüntüleri `self.images[ad]` içinde bulunur.
        """
        import time as _t
        t0 = _t.perf_counter()
        frame = self.world.tick()
        self.t_tick = _t.perf_counter() - t0
        for name, q in list(self._queues.items()):
            while True:
                try:
                    img = q.get(timeout=timeout if name == "rgb" else 2.0)
                except queue.Empty:            # yeni takılan kamera bu karede görüntü vermemiş olabilir
                    break
                if img.frame >= frame:
                    self.images[name] = img
                    break
        self.t_wait = _t.perf_counter() - t0 - self.t_tick
        return frame, to_bgra(self.images["rgb"])[:, :, :3].copy()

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
        for c in self.walker_controllers:
            try:
                c.stop()
            except Exception:
                pass
        for cam in self.cameras.values():
            try:
                cam.stop()
            except Exception:
                pass
        # Sensörler durduktan sonra senkron sil (sunucu silinmiş sensöre veri göndermesin)
        self.client.apply_batch_sync([carla.command.DestroyActor(a)
                                      for a in self.walker_controllers + self.actors], True)
        if self._orig_settings is not None:
            self.world.apply_settings(self._orig_settings)
        try:
            if self.tm is not None:
                self.tm.set_synchronous_mode(False)
        except Exception:
            pass


def _tune_rgb(bp) -> None:
    """RGB kamerada hareket bulanıklığı ve mercek parlaması kapalı, gama doğal."""
    if not bp.id.endswith(".rgb"):
        return
    for k, v in (("motion_blur_intensity", "0.0"), ("lens_flare_intensity", "0.0"),
                 ("chromatic_aberration_intensity", "0.0"), ("gamma", "2.2"),
                 ("bloom_intensity", "0.35")):
        if bp.has_attribute(k):
            bp.set_attribute(k, v)


def to_bgra(img: carla.Image) -> np.ndarray:
    """carla.Image -> (H, W, 4) uint8 BGRA dizisi."""
    return np.frombuffer(img.raw_data, dtype=np.uint8).reshape(img.height, img.width, 4)
