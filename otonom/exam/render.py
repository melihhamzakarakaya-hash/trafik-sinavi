"""Görüntü güzelleştirici: OSM haritalarının çıplak yüzeylerini dokuyla boyar.

CARLA, OpenDRIVE'dan ürettiği yolu düz bej, zemin karolarını beyaz beton çizer.
Burada derinlik + anlamsal kamera ile her pikselin dünyadaki yeri bulunur ve
dünya koordinatına bağlı (araç ilerledikçe kaymayan) dokular basılır:

    yol          -> asfalt (ince taneli, lekeli)
    yol kenarı   -> bordür + kilit taşı kaldırım (yola uzaklık rasterinden)
    diğer zemin  -> Konya bozkırı: kuru çimen ve toprak

Motorun ışığı ve gölgeleri korunur: orijinal pikselin parlaklığı, o yüzeyin
güneşteki parlaklığına bölünüp dokuyla çarpılır. Uzak pikseller hafif pusa karışır.
"""
from __future__ import annotations

import math

import carla
import cv2
import numpy as np

SKY, GROUND, ROAD_TAGS = 11, 25, (0, 1, 11, 24)
FAR = 990.0


def _periodic_noise(n, sigma_px, rng):
    """n x n döşenebilir (kenarları birleşen) gürültü, [-1, 1]."""
    a = rng.standard_normal((n, n))
    fy = np.fft.fftfreq(n)[:, None]
    fx = np.fft.fftfreq(n)[None, :]
    k = np.exp(-2 * (math.pi * sigma_px) ** 2 * (fx ** 2 + fy ** 2))
    out = np.real(np.fft.ifft2(np.fft.fft2(a) * k))
    out -= out.mean()
    return out / (np.abs(out).max() + 1e-9)


def _textures(seed=3):
    rng = np.random.default_rng(seed)
    n = 512
    # asfalt: 0.04 m/piksel -> 20.5 m'lik karo
    grain = _periodic_noise(n, 0.7, rng)
    blot = _periodic_noise(n, 40, rng)
    patch = _periodic_noise(n, 110, rng)
    base = np.array([66, 64, 62], np.float32)               # BGR, koyu gri
    asph = base + grain[..., None] * 9 + blot[..., None] * 7 + patch[..., None] * 9
    # bozkır: 0.1 m/piksel -> 51 m
    low = _periodic_noise(n, 60, rng)
    mid = _periodic_noise(n, 9, rng)
    fine = _periodic_noise(n, 0.8, rng)
    grass = np.array([62, 112, 108], np.float32)            # kuru yeşil (BGR)
    soil = np.array([104, 136, 158], np.float32)            # tozlu toprak
    t = np.clip(0.5 + low * 0.9 + mid * 0.25, 0, 1)[..., None]
    steppe = grass * t + soil * (1 - t) + fine[..., None] * 14 + mid[..., None] * 6
    return asph.astype(np.float32), steppe.astype(np.float32)


class Beautifier:
    def __init__(self, world_map: carla.Map, width: int, height: int, fov: float,
                 area_pts=None, margin: float = 420.0, res: float = 0.5, share=None):
        self.w, self.h = width, height
        self.f = width / (2 * math.tan(math.radians(fov) / 2))
        self.ref_ground = 217.0
        self.haze = np.array([214, 206, 200], np.float32)
        self.last_road = np.zeros((height, width), np.uint8)
        x = np.arange(256, dtype=np.float32) / 255.0
        curve = x + 0.10 * np.sin(2 * math.pi * (x - 0.5)) * x * (1 - x) * 4      # hafif S-eğrisi
        self.lut = np.clip(curve * 255.0 * 1.02, 0, 255).astype(np.uint8)
        if share is not None:                 # başka bir kameranın rasterini ve dokularını kullan
            for k in ("asph", "steppe", "steppe_mean", "dist", "x0", "y0", "res", "Wr", "Hr"):
                setattr(self, k, getattr(share, k))
            return
        self.asph, self.steppe = _textures()
        self.steppe_mean = self.steppe.mean((0, 1)) * 0.95
        # ---- yola uzaklık rasteri (kaldırım/bordür için)
        lanes = []
        for a, _ in world_map.get_topology():
            wps = [a] + a.next_until_lane_end(1.0)
            lanes.append(wps)
        if area_pts:
            P = np.array([(p.x, p.y) for p in area_pts])
        else:
            P = np.array([(w.transform.location.x, w.transform.location.y) for l in lanes for w in l])
        self.x0, self.y0 = P.min(0) - margin
        x1, y1 = P.max(0) + margin
        self.res = res
        Wr, Hr = int((x1 - self.x0) / res) + 1, int((y1 - self.y0) / res) + 1
        mask = np.zeros((Hr, Wr), np.uint8)
        for wps in lanes:
            if len(wps) < 2:
                continue
            L, R = [], []
            for wp in wps:
                l, r = wp.transform.location, wp.transform.get_right_vector()
                hw = wp.lane_width / 2
                L.append(self._px(l.x - r.x * hw, l.y - r.y * hw))
                R.append(self._px(l.x + r.x * hw, l.y + r.y * hw))
            for i in range(len(L) - 1):
                quad = np.array([L[i], L[i + 1], R[i + 1], R[i]], np.int32)
                cv2.fillConvexPoly(mask, quad, 255)
        dist = cv2.distanceTransform(255 - mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
        inner = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) * res
        sdf = np.where(mask > 0, -inner, dist).astype(np.float32)   # yolun içinde negatif
        self.dist = cv2.GaussianBlur(sdf, (0, 0), 1.6)               # basamakları yumuşat
        self.Wr, self.Hr = Wr, Hr
        # sabit piksel ışınları
        u = np.arange(width, dtype=np.float32)
        v = np.arange(height, dtype=np.float32)
        self.ru = (u - width / 2) / self.f
        self.rv = -(v - height / 2) / self.f
        # güneşte yüzey parlaklıkları (ClearNoon'da ölçüldü)
        self.ref_ground = 217.0
        self.haze = np.array([214, 206, 200], np.float32)
        self.last_road = np.zeros((height, width), bool)

    def _px(self, x, y):
        return (int(round((x - self.x0) / self.res)), int(round((y - self.y0) / self.res)))

    def _sample_dist(self, x, y):
        fx = (x - self.x0) / self.res
        fy = (y - self.y0) / self.res
        ok = (fx >= 0) & (fy >= 0) & (fx < self.Wr - 1) & (fy < self.Hr - 1)
        out = np.full(len(x), 99.0, np.float32)
        if ok.any():
            fx, fy = fx[ok], fy[ok]
            i, j = fx.astype(np.int64), fy.astype(np.int64)
            tx, ty = fx - i, fy - j
            D = self.dist
            out[ok] = (D[j, i] * (1 - tx) * (1 - ty) + D[j, i + 1] * tx * (1 - ty)
                       + D[j + 1, i] * (1 - tx) * ty + D[j + 1, i + 1] * tx * ty)
        return out

    def process(self, bgr: np.ndarray, depth_img: carla.Image, seg_img: carla.Image,
                cam_tf: carla.Transform, k: int | None = None) -> np.ndarray:
        """Derinlik/etiket kameraları bgr'den küçük olabilir (ör. yarım çözünürlük);
        hesap o çözünürlükte yapılır, sonuç büyütülüp yalnızca yüzey piksellerine basılır."""
        H, W = self.h, self.w
        hs, ws = depth_img.height, depth_img.width
        k = W // ws
        rawd = np.frombuffer(depth_img.raw_data, np.uint8).reshape(hs, ws, 4)
        lab = np.frombuffer(seg_img.raw_data, np.uint8).reshape(hs, ws, 4)[..., 2]
        d = (rawd[..., 2].astype(np.float32) + rawd[..., 1].astype(np.float32) * 256.0
             + rawd[..., 0].astype(np.float32) * 65536.0) * (1000.0 / 16777215.0)
        small = bgr[::k, ::k] if k > 1 else bgr
        if not hasattr(self, "_ru") or self._ru.shape != (ws,):
            uu = np.arange(ws, dtype=np.float32) * k + (k - 1) / 2
            vv = np.arange(hs, dtype=np.float32) * k + (k - 1) / 2
            self._ru = ((uu - W / 2) / self.f)[None, :]
            self._rv = (-(vv - H / 2) / self.f)[:, None]
        ru, rv = self._ru, self._rv
        far = d >= FAR
        surf = ((lab == GROUND) | (lab == 1) | (lab == 24) | (lab == 0) | (lab == SKY)) & ~far
        M = np.array(cam_tf.get_matrix(), np.float32)
        # ışın yönünün dünya z bileşeni < 0 ise (ufkun altı) ve uzak/boşsa: uzak bozkır
        dir_z = M[2, 0] + M[2, 1] * ru + M[2, 2] * rv
        void = far & (lab == SKY) & (dir_z < -0.002)
        # yalnızca yüzey piksellerinde hesapla (düz dizin)
        idx = np.flatnonzero(surf)
        dflat = d.ravel()[idx]
        ruf = np.broadcast_to(ru, d.shape).ravel()[idx]
        rvf = np.broadcast_to(rv, d.shape).ravel()[idx]
        wx = dflat * (M[0, 0] + M[0, 1] * ruf + M[0, 2] * rvf) + M[0, 3]
        wy = dflat * (M[1, 0] + M[1, 1] * ruf + M[1, 2] * rvf) + M[1, 3]
        dist = self._sample_dist(wx, wy)
        isr = dist <= 0.0
        col = np.empty((len(idx), 3), np.float32)
        ri = np.flatnonzero(isr)
        col[ri] = self.asph[(wy[ri] * 25).astype(np.int32) & 511, (wx[ri] * 25).astype(np.int32) & 511]
        gi = np.flatnonzero(~isr)
        if len(gi):
            gx, gy, gd = wx[gi], wy[gi], dist[gi]
            c = self.steppe[(gy * 10).astype(np.int32) & 511, (gx * 10).astype(np.int32) & 511]
            pv = np.flatnonzero((gd > 0.3) & (gd < 2.95))
            if len(pv):
                bx, by = gx[pv], gy[pv]
                row = np.floor(by * 10)
                sh = 0.5 * (row % 2)
                cell = bx * 5 + sh
                fx = cell - np.floor(cell)
                fy = by * 10 - row
                h = (np.floor(cell) * 7.31 + row * 3.17) % 1.0
                pc = np.float32(150) + (h[:, None] - 0.5) * 18 + np.array([0, 6, 12], np.float32)
                # derzler uzakta incelir (titreşim/moiré olmasın)
                near = np.clip(1.0 - (dflat[gi][pv] - 7.0) / 10.0, 0.0, 1.0)
                pc *= (1.0 - np.where((fx < 0.08) | (fy < 0.12), 0.28, 0.0) * near)[:, None]
                # kaldırım -> çimen geçişi yumuşak (2.55-2.95 m)
                wgt = np.clip((2.95 - gd[pv]) / 0.4, 0.0, 1.0)[:, None]
                c[pv] = pc * wgt + c[pv] * (1 - wgt)
            c[gd <= 0.3] = 190.0
            col[gi] = c
        lumflat = (small.reshape(-1, 3)[idx].astype(np.float32) @ np.array([0.114, 0.587, 0.299], np.float32))
        self._n = getattr(self, "_n", 0) + 1
        if len(gi) and self._n % 8 == 1:      # güneşteki zemin parlaklığı: ışığa uyarlanır
            sub = lumflat[gi][::11]
            p90 = float(np.partition(sub, int(len(sub) * 0.9))[int(len(sub) * 0.9)]) if len(sub) > 20 else 217.0
            self.ref_ground = 0.7 * self.ref_ground + 0.3 * float(np.clip(p90, 150.0, 240.0))
        shade = np.clip(lumflat * (1.0 / self.ref_ground), 0.18, 1.15)
        col *= shade[:, None]
        if self._n % 8 == 1:
            skym = far & ~void
            self._sky_lum = float(np.median(small[skym][::13] @ np.array([0.114, 0.587, 0.299]))) if skym.any() else 200.0
        sky_lum = getattr(self, "_sky_lum", 200.0)
        haze = self.haze * float(np.clip(sky_lum / 215.0, 0.2, 1.05))
        fog = (dflat / (dflat + 650.0) * 0.8)[:, None]
        col = col * (1 - fog) + haze * fog
        canvas = small.copy()
        canvas.reshape(-1, 3)[idx] = np.clip(col, 0, 255).astype(np.uint8)
        road = np.zeros(d.shape, np.uint8)
        road.ravel()[idx[isr]] = 1
        # ufkun altındaki boşluk: uzak bozkır rengi, ufka doğru pusa karışır
        if void.any():
            far_ground = self.steppe_mean * float(np.clip(sky_lum / 215.0, 0.2, 1.0))
            vi = np.flatnonzero(void)
            t = np.clip(-np.broadcast_to(dir_z, d.shape).ravel()[vi] * 25.0, 0, 1)[:, None]
            canvas.reshape(-1, 3)[vi] = np.clip(haze * (1 - 0.45 * t) + far_ground * (0.45 * t), 0, 255).astype(np.uint8)
        paint = (surf | void).astype(np.uint8)
        if k > 1:
            up = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(paint, (W, H), interpolation=cv2.INTER_NEAREST)
            self.last_road = cv2.resize(road, (W, H), interpolation=cv2.INTER_NEAREST)
            out = bgr.copy()
            cv2.copyTo(up, mask, out)
        else:
            out = canvas
            self.last_road = road
        return cv2.LUT(out, self.lut) if self.lut is not None else out

    def _sample_grid(self, x, y):
        """Yola uzaklık rasterinden çift doğrusal örnekleme (2B diziler)."""
        fx = (x - self.x0) / self.res
        fy = (y - self.y0) / self.res
        i = np.clip(fx.astype(np.int32), 0, self.Wr - 2)
        j = np.clip(fy.astype(np.int32), 0, self.Hr - 2)
        tx = np.clip(fx - i, 0, 1)
        ty = np.clip(fy - j, 0, 1)
        D = self.dist
        out = (D[j, i] * (1 - tx) * (1 - ty) + D[j, i + 1] * tx * (1 - ty)
               + D[j + 1, i] * (1 - tx) * ty + D[j + 1, i + 1] * tx * ty)
        outside = (fx < 0) | (fy < 0) | (fx >= self.Wr - 1) | (fy >= self.Hr - 1)
        return np.where(outside, 99.0, out).astype(np.float32)
