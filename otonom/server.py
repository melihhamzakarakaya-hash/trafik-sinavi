"""CARLA sunucusunu koddan başlatma, hazır olmasını bekleme ve kapatma."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import carla

ROOT = Path(__file__).resolve().parents[1]
START_SCRIPT = ROOT / "scripts" / "carla_baslat.sh"


def is_alive(host: str = "localhost", port: int = 2000, timeout: float = 5.0) -> bool:
    try:
        c = carla.Client(host, port)
        c.set_timeout(timeout)
        c.get_server_version()
        c.get_world()
        return True
    except RuntimeError:
        return False


def kill_server() -> None:
    """Çalışan tüm CARLA sunucularını kapatır."""
    subprocess.run(["pkill", "-TERM", "-f", "CarlaUE4-Linux-Shipping"], check=False)
    for _ in range(20):
        if subprocess.run(["pgrep", "-f", "CarlaUE4-Linux-Shipping"],
                          capture_output=True).returncode != 0:
            return
        time.sleep(0.5)
    subprocess.run(["pkill", "-KILL", "-f", "CarlaUE4-Linux-Shipping"], check=False)
    time.sleep(2)


def start_server(quality: str = "Low", wait: float = 180.0, log: Path | None = None) -> None:
    """Sunucuyu arka planda başlatır ve bağlantı kabul edene kadar bekler."""
    log = log or (ROOT / "data" / "carla_server.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "ab")
    subprocess.Popen([str(START_SCRIPT), quality], stdout=f, stderr=subprocess.STDOUT,
                     start_new_session=True)
    t0 = time.time()
    while time.time() - t0 < wait:
        time.sleep(3)
        if is_alive():
            time.sleep(3)                  # haritanın tam yüklenmesi için kısa pay
            return
    raise RuntimeError("CARLA sunucusu zamanında açılmadı")


def restart_server(quality: str = "Low") -> None:
    print("[sunucu] CARLA yeniden başlatılıyor...")
    kill_server()
    start_server(quality)
    print("[sunucu] hazır")
