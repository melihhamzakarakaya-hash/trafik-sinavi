"""Davranış katmanı: kameradan gelen tespitlere göre hedef hız ve sürüş durumu.

Bu katman simülatörün "gerçek" bilgisini KULLANMAZ. Işık rengi, levhalar ve
engeller tamamen YOLO tespitinden gelir. Haritadan sadece bir sonraki kavşağa
olan mesafe alınır, çünkü durma çizgisine göre yavaşlamak için gerekiyor.
(Gerçek araçta bu bilgi yarışma parkurunun haritasından gelir.)

Durumlar:
  SEYIR          normal sürüş
  ISIK_DUR       kırmızı/sarı ışık, durma çizgisine göre yavaşla
  DUR_LEVHASI    dur levhası: tam dur, bekle, sonra geç
  ENGEL          yolda yaya/araç, acil fren
"""
from __future__ import annotations

import math
from collections import deque

from otonom.perception.detector import Detection

LIGHTS = {"isik_kirmizi", "isik_sari", "isik_yesil"}
LIMITS = {"hiz_30": 30, "hiz_60": 60, "hiz_90": 90}


class BehaviorPlanner:
    def __init__(self, img_w: int, img_h: int, v_max_kmh: float, dt: float,
                 decel: float = 2.5, stop_margin: float = 4.0):
        self.w, self.h = img_w, img_h
        self.v_user = v_max_kmh / 3.6
        self.v_limit = self.v_user
        self.dt = dt
        self.decel = decel                       # konforlu yavaşlama (m/s²)
        self.stop_margin = stop_margin           # kavşak girişinden önce durma payı (m)
        self.light_hist: deque[str] = deque(maxlen=5)
        self.limit_hist: deque[int | None] = deque(maxlen=4)
        self.stop_sign_seen = 0                  # dur levhası görüldükten sonra sayaç
        self.stop_wait = 0.0
        self.stop_done = False
        self.state = "SEYIR"
        self.light = "-"

    # ------------------------------------------------------------------
    def _relevant_light(self, dets: list[Detection]) -> str:
        """Bizi ilgilendiren ışık: görüntünün orta-sağındaki en büyük (en yakın) ışık."""
        cands = [d for d in dets if d.name in LIGHTS and d.h >= 8
                 and 0.15 * self.w < d.cx < 0.95 * self.w]
        if not cands:
            return "yok"
        return max(cands, key=lambda d: d.h * d.conf).name

    def _stable_light(self) -> str:
        """Son 5 karede en az 3 kez görülen renk (titremeyi önler)."""
        for name in ("isik_kirmizi", "isik_sari", "isik_yesil"):
            if sum(1 for x in self.light_hist if x == name) >= 3:
                return name
        return "yok"

    def _stop_profile(self, dist: float | None) -> float:
        """Durma çizgisine kalan mesafeye göre izin verilen hız: v = sqrt(2·a·d)."""
        if dist is None:
            return self.v_limit
        d = max(0.0, dist - self.stop_margin)
        return min(self.v_limit, math.sqrt(2 * self.decel * d))

    def _obstacle(self, dets: list[Detection]) -> float | None:
        """Önümüzdeki koridorda yaya/araç var mı? Varsa izin verilen hız."""
        v = None
        for d in dets:
            if d.name not in ("yaya", "arac", "iki_teker"):
                continue
            bottom = d.box[3] / self.h                  # 1.0 = görüntünün altı = çok yakın
            # Yakınlaştıkça koridor genişler (perspektif)
            half = 0.08 + 0.25 * max(0.0, bottom - 0.5)
            if abs(d.cx / self.w - 0.5) > half:
                continue
            limit_bottom = 0.62 if d.name == "yaya" else 0.72
            if bottom > limit_bottom:
                return 0.0
            if bottom > limit_bottom - 0.08:
                v = self.v_limit * 0.4
        return v

    # ------------------------------------------------------------------
    def step(self, dets: list[Detection], speed: float, dist_junction: float | None) -> float:
        """Hedef hızı (m/s) döndürür ve self.state'i günceller."""
        # Hız limiti levhası: üst üste görülürse uygula
        lim = [LIMITS[d.name] for d in dets if d.name in LIMITS and d.conf > 0.55 and d.h >= 14]
        self.limit_hist.append(max(lim) if lim else None)
        if len(self.limit_hist) == self.limit_hist.maxlen and \
                len(set(self.limit_hist)) == 1 and self.limit_hist[0] is not None:
            self.v_limit = min(self.v_user, self.limit_hist[0] / 3.6)

        # Trafik ışığı
        self.light_hist.append(self._relevant_light(dets))
        self.light = self._stable_light()

        target = self.v_limit
        self.state = "SEYIR"

        if dist_junction is not None and self.light in ("isik_kirmizi", "isik_sari"):
            stop_dist = speed ** 2 / (2 * 6.0)           # sert frenle durma mesafesi
            # Sarıda durmaya mesafe yetmiyorsa geç (gerçek trafik kuralı)
            if not (self.light == "isik_sari" and dist_junction - self.stop_margin < stop_dist):
                target = min(target, self._stop_profile(dist_junction))
                self.state = "ISIK_DUR"

        # Dur levhası
        if any(d.name == "dur" and d.h >= 14 and d.conf > 0.5 for d in dets):
            if not self.stop_done:
                self.stop_sign_seen = 1
        if self.stop_sign_seen and not self.stop_done:
            if dist_junction is None:                    # kavşağa girdik ama durmadık
                self.stop_sign_seen = 0
            else:
                target = min(target, self._stop_profile(dist_junction))
                self.state = "DUR_LEVHASI"
                if speed < 0.2:
                    self.stop_wait += self.dt
                    if self.stop_wait > 2.0:             # 2 sn tam dur, sonra geç
                        self.stop_done = True
                        self.stop_wait = 0.0
        if dist_junction is None:                        # kavşak içi / sonrası: sıfırla
            self.stop_done = False
            self.stop_sign_seen = 0

        # Engel her şeyden önceliklidir
        v_obs = self._obstacle(dets)
        if v_obs is not None and v_obs < target:
            target = v_obs
            self.state = "ENGEL"

        # Durma çizgisinin dibinde sürünmeyi engelle
        if target < 0.6:
            target = 0.0
        return target
