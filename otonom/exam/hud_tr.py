"""Sınav ekranı (HUD): araç göstergesi gibi okunur, sürüşü kapatmaz.

  sol üst    puan halkası + sınav aşamaları
  üst orta   talimat kartı (büyük ok / dur / park / yokuş simgesi, mesafe çubuğu)
  sağ üst    yuvarlak mini harita (gidiş yönü yukarıda)
  alt orta   gösterge paneli: hız kadranı, hız sınırı levhası, vites, uyarı ışıkları
  alt sol    güzergâh ilerlemesi (rampa ve park işaretli) + süre
  alt sağ    geri görüş kamerası (geri viteste) ve park sensörü
  sağ        ceza kartları
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pygame
import pygame.gfxdraw

GLASS = (14, 16, 20, 190)
INK = (242, 242, 238)
MUTE = (165, 170, 178)
ORANGE = (255, 155, 40)
GREEN = (72, 205, 110)
RED = (236, 72, 78)
AMBER = (255, 196, 40)
BLUE = (60, 140, 255)
FONT_DIR = Path("/usr/share/fonts/google-noto")


def _font(name, size, bold=False):
    p = FONT_DIR / name
    if p.exists():
        return pygame.font.Font(str(p), size)
    return pygame.font.SysFont("notosans,dejavusans,liberationsans", size, bold=bold)


def rrect(surf, rect, color, r=14):
    """Yarı saydam, yuvarlak köşeli panel."""
    x, y, w, h = rect
    s = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(s, color, (0, 0, w, h), border_radius=r)
    surf.blit(s, (x, y))


def arc_poly(surf, center, r0, r1, a0, a1, color, steps=None):
    """Kalın, kenarı yumuşak yay (açı: derece, 0 = sağ, saat yönü artar)."""
    if a1 < a0:
        a0, a1 = a1, a0
    steps = steps or max(4, int(abs(a1 - a0) / 3))
    cx, cy = center
    outer = [(cx + r1 * math.cos(math.radians(a0 + (a1 - a0) * i / steps)),
              cy + r1 * math.sin(math.radians(a0 + (a1 - a0) * i / steps))) for i in range(steps + 1)]
    inner = [(cx + r0 * math.cos(math.radians(a1 - (a1 - a0) * i / steps)),
              cy + r0 * math.sin(math.radians(a1 - (a1 - a0) * i / steps))) for i in range(steps + 1)]
    pts = outer + inner
    if len(color) == 4:                     # yarı saydam: yalnızca yayın kutusu kadar yüzey
        x0, y0 = int(cx - r1 - 2), int(cy - r1 - 2)
        sz = int(2 * r1 + 4)
        s = pygame.Surface((sz, sz), pygame.SRCALPHA)
        local = [(px - x0, py - y0) for px, py in pts]
        pygame.gfxdraw.filled_polygon(s, local, color)
        pygame.gfxdraw.aapolygon(s, local, color)
        surf.blit(s, (x0, y0))
    else:
        pygame.gfxdraw.filled_polygon(surf, pts, color)
        pygame.gfxdraw.aapolygon(surf, pts, color)


def aacircle(surf, c, r, color, width=0):
    if width == 0:
        pygame.gfxdraw.filled_circle(surf, int(c[0]), int(c[1]), int(r), color)
        pygame.gfxdraw.aacircle(surf, int(c[0]), int(c[1]), int(r), color)
    else:
        arc_poly(surf, c, r - width, r, 0, 359.9, color, 90)


class Hud:
    def __init__(self, W, H):
        self.W, self.H = W, H
        self.f_num = _font("NotoSans-ExtraCondensedBlack.ttf", 64)
        self.f_big = _font("NotoSans-Bold.ttf", 28, True)
        self.f_mid = _font("NotoSans-SemiBold.ttf", 20, True)
        self.f = _font("NotoSans-Regular.ttf", 17)
        self.f_small = _font("NotoSans-SemiBold.ttf", 14, True)
        self.f_score = _font("NotoSans-ExtraCondensedBlack.ttf", 40)
        self.f_title = _font("NotoSans-ExtraCondensedBlack.ttf", 72)
        self.toasts: list[tuple[str, float, tuple]] = []

    # ------------------------------------------------------------ yardımcı
    def text(self, surf, s, pos, font, color=INK, anchor="tl"):
        img = font.render(s, True, color)
        r = img.get_rect()
        setattr(r, {"tl": "topleft", "c": "center", "tr": "topright", "ml": "midleft",
                    "mr": "midright", "mt": "midtop"}[anchor], pos)
        surf.blit(img, r)
        return r

    def toast(self, msg, t, color=RED):
        self.toasts.append((msg, t, color))

    # ------------------------------------------------------------ simgeler
    def icon(self, surf, kind, c, s=26, color=INK):
        x, y = c
        if kind in ("left", "right", "slight_left", "slight_right"):
            d = -1 if "left" in kind else 1
            pts = [(x - d * s * 0.55, y + s * 0.9), (x - d * s * 0.55, y - s * 0.05),
                   (x + d * s * 0.15, y - s * 0.05)]
            pygame.draw.lines(surf, color, False, [(int(a), int(b)) for a, b in pts], 7)
            head = [(x + d * s * 0.95, y - s * 0.05), (x + d * s * 0.15, y - s * 0.6),
                    (x + d * s * 0.15, y + s * 0.5)]
            pygame.gfxdraw.filled_polygon(surf, head, color)
            pygame.gfxdraw.aapolygon(surf, head, color)
        elif kind in ("straight", "go"):
            pygame.draw.line(surf, color, (x, y + s * 0.9), (x, y - s * 0.2), 7)
            head = [(x, y - s * 0.95), (x - s * 0.55, y - s * 0.15), (x + s * 0.55, y - s * 0.15)]
            pygame.gfxdraw.filled_polygon(surf, head, color)
            pygame.gfxdraw.aapolygon(surf, head, color)
        elif kind == "stop":
            pts = [(x + s * math.cos(math.radians(22.5 + 45 * i)), y + s * math.sin(math.radians(22.5 + 45 * i)))
                   for i in range(8)]
            pygame.gfxdraw.filled_polygon(surf, pts, RED)
            pygame.gfxdraw.aapolygon(surf, pts, RED)
            self.text(surf, "DUR", (x, y), self.f_small, INK, "c")
        elif kind == "park":
            r = pygame.Rect(0, 0, s * 1.7, s * 1.7)
            r.center = (x, y)
            pygame.draw.rect(surf, BLUE, r, border_radius=8)
            self.text(surf, "P", (x, y - 1), self.f_big, INK, "c")
        elif kind == "hill":
            tri = [(x - s, y + s * 0.7), (x + s, y + s * 0.7), (x + s, y - s * 0.7)]
            pygame.gfxdraw.filled_polygon(surf, tri, AMBER)
            pygame.gfxdraw.aapolygon(surf, tri, AMBER)
            pygame.draw.rect(surf, (30, 30, 30), (x - 2, y - 6, 18, 9), border_radius=3)
        elif kind == "check":
            pygame.draw.rect(surf, color, (x - s * 0.7, y - s * 0.7, s * 1.4, s * 1.4), 3, border_radius=6)
            pygame.draw.lines(surf, ORANGE, False, [(x - s * 0.4, y), (x - s * 0.1, y + s * 0.35),
                                                    (x + s * 0.5, y - s * 0.4)], 5)
        elif kind == "finish":
            for i in range(4):
                for j in range(3):
                    col = INK if (i + j) % 2 == 0 else (30, 30, 30)
                    pygame.draw.rect(surf, col, (x - s + i * s / 2, y - s * 0.75 + j * s / 2, s / 2, s / 2))

    # ------------------------------------------------------------ bölümler
    def score(self, surf, score, failed, passed_line, stage, done, stages):
        rrect(surf, (16, 16, 292, 112), GLASS)
        c = (72, 72)
        col = RED if failed or score < passed_line else GREEN
        arc_poly(surf, c, 34, 44, -90, 270, (255, 255, 255, 40))
        arc_poly(surf, c, 34, 44, -90, -90 + 360 * score / 100, col)
        self.text(surf, f"{score}", (c[0], c[1] - 2), self.f_score, INK, "c")
        self.text(surf, "puan", (c[0], c[1] + 22), self.f_small, MUTE, "c")
        x = 132
        self.text(surf, "Direksiyon sınavı", (x, 26), self.f_small, MUTE)
        y = 54
        for i, st in enumerate(stages):
            on = st == stage
            ok = st in done
            col = ORANGE if on else (GREEN if ok else (90, 95, 104))
            label = {"HAZIRLIK": "Hazırlık", "TRAFİK": "Trafik", "RAMPA": "Yokuş", "PARK": "Park"}[st]
            w = self.f_small.size(label)[0] + 18
            if x + w > 300:
                x, y = 132, y + 30
            r = pygame.Rect(x, y, w, 24)
            pygame.draw.rect(surf, col, r, 0 if on else 2, border_radius=12)
            self.text(surf, label, r.center, self.f_small, (20, 20, 20) if on else col, "c")
            x += w + 6

    def instruction(self, surf, text, kind, dist, max_dist=250):
        w = max(420, self.f_big.size(text)[0] + 120)
        x0 = self.W // 2 - w // 2
        rrect(surf, (x0, 16, w, 80), GLASS)
        box = pygame.Rect(x0 + 10, 26, 60, 60)
        pygame.draw.rect(surf, (36, 40, 48), box, border_radius=12)
        self.icon(surf, kind, box.center, 22)
        self.text(surf, text, (x0 + 84, 36), self.f_big, INK)
        if dist is not None:
            frac = max(0.0, min(1.0, 1 - dist / max_dist))
            bw = w - 100
            pygame.draw.rect(surf, (60, 64, 72), (x0 + 84, 76, bw, 6), border_radius=3)
            pygame.draw.rect(surf, ORANGE, (x0 + 84, 76, int(bw * frac), 6), border_radius=3)

    def minimap(self, surf, img_bgr, size=230):
        img = cv2.resize(img_bgr, (size, size))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        m = pygame.image.frombuffer(rgb.tobytes(), (size, size), "RGB").convert_alpha()
        mask = pygame.Surface((size, size), pygame.SRCALPHA)
        pygame.gfxdraw.filled_circle(mask, size // 2, size // 2, size // 2 - 1, (255, 255, 255, 255))
        m.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
        x, y = self.W - size - 16, 16
        surf.blit(m, (x, y))
        aacircle(surf, (x + size / 2, y + size / 2), size / 2 + 3, (20, 22, 26), 6)
        aacircle(surf, (x + size / 2, y + size / 2), size / 2 + 1, (255, 255, 255, 90), 2)

    def cluster(self, surf, kmh, limit, over, gear, car, blink_on, night):
        W, H = self.W, self.H
        cw, ch = 540, 150
        x0, y0 = W // 2 - cw // 2, H - ch - 14
        rrect(surf, (x0, y0, cw, ch), GLASS, 22)
        # hız kadranı
        c = (W // 2, y0 + 96)
        a0, a1 = 150, 390
        frac = min(1.0, kmh / 80)
        arc_poly(surf, c, 64, 74, a0, a1, (255, 255, 255, 70))
        arc_poly(surf, c, 64, 74, a0, a0 + (a1 - a0) * frac, RED if over else ORANGE)
        for v in range(0, 81, 10):
            a = math.radians(a0 + (a1 - a0) * v / 80)
            p0 = (c[0] + 56 * math.cos(a), c[1] + 56 * math.sin(a))
            p1 = (c[0] + 61 * math.cos(a), c[1] + 61 * math.sin(a))
            pygame.draw.aaline(surf, MUTE, p0, p1)
        self.text(surf, f"{kmh:.0f}", (c[0], c[1] - 10), self.f_num, RED if over else INK, "c")
        self.text(surf, "km/h", (c[0], c[1] + 30), self.f_small, MUTE, "c")
        # hız sınırı levhası
        sc = (x0 + cw - 70, y0 + 58)
        aacircle(surf, sc, 34, (255, 255, 255))
        aacircle(surf, sc, 34, (214, 32, 40), 7)
        self.text(surf, f"{limit:.0f}", sc, self.f_big, (20, 20, 20), "c")
        # vites
        self.text(surf, gear, (x0 + 70, y0 + 54), self.f_score, BLUE if gear == "R" else INK, "c")
        self.text(surf, "vites", (x0 + 70, y0 + 84), self.f_small, MUTE, "c")
        # sinyaller
        for d, xx in ((-1, c[0] - 108), (1, c[0] + 108)):
            on = car.blinker == d and blink_on
            col = GREEN if on else (70, 74, 82)
            yy = y0 + 22
            pts = [(xx + d * 14, yy), (xx - d * 2, yy - 11), (xx - d * 2, yy + 11)]
            pygame.gfxdraw.filled_polygon(surf, pts, col)
            pygame.draw.rect(surf, col, (xx - d * 2 - (10 if d > 0 else 0), yy - 4, 10, 8))
        # uyarı ışıkları: ikisi kadranın solunda, ikisi sağında
        lights = [("(P)", RED, car.handbrake), ("KEMER", RED, not car.seatbelt),
                  ("MOTOR", AMBER, not car.engine), ("FAR", GREEN, car.lights)]
        yy = y0 + ch - 34
        for i, (label, col, on) in enumerate(lights):
            w = self.f_small.size(label)[0] + 14
            if i < 2:
                x = c[0] - 92 - w - (0 if i == 1 else self.f_small.size("KEMER")[0] + 20)
            else:
                x = c[0] + 92 + (0 if i == 2 else self.f_small.size("MOTOR")[0] + 20)
            r = pygame.Rect(x, yy, w, 22)
            pygame.draw.rect(surf, col if on else (52, 56, 62), r, 0 if on else 1, border_radius=6)
            self.text(surf, label, r.center, self.f_small, (16, 16, 16) if on else (95, 100, 108), "c")

    def progress(self, surf, frac, marks, t, tlimit):
        x0, w, h = 16, 330, 66
        y0 = self.H - h - 14
        rrect(surf, (x0, y0, w, h), GLASS)
        bx, bw = x0 + 14, w - 28
        tl = f" / {int(tlimit // 60)}:{int(tlimit % 60):02d}" if tlimit else ""
        self.text(surf, f"{int(t // 60)}:{int(t % 60):02d}{tl}", (bx, y0 + 8), self.f_small, INK)
        self.text(surf, f"%{frac * 100:.0f}", (bx + bw, y0 + 8), self.f_small, MUTE, "tr")
        by = y0 + h - 16
        pygame.draw.rect(surf, (60, 64, 72), (bx, by, bw, 6), border_radius=3)
        pygame.draw.rect(surf, ORANGE, (bx, by, int(bw * min(1, frac)), 6), border_radius=3)
        for f, label, col in marks:
            mx = bx + int(bw * f)
            pygame.draw.circle(surf, col, (mx, by + 3), 6)
            lw = self.f_small.size(label)[0]
            self.text(surf, label, (min(max(mx, bx + lw // 2), bx + bw - lw // 2), by - 12), self.f_small, col, "c")

    def checklist(self, surf, items):
        x0, y0 = 16, 140
        h = 44 + len(items) * 34
        rrect(surf, (x0, y0, 300, h), GLASS)
        self.text(surf, "Araca bin: hazırlık", (x0 + 16, y0 + 12), self.f_mid, INK)
        y = y0 + 46
        for text, ok, key in items:
            r = pygame.Rect(x0 + 16, y, 22, 22)
            if ok:
                pygame.draw.rect(surf, GREEN, r, border_radius=6)
                pygame.draw.lines(surf, (16, 16, 16), False, [(r.x + 5, r.y + 11), (r.x + 9, r.y + 16),
                                                              (r.x + 17, r.y + 6)], 3)
            else:
                pygame.draw.rect(surf, MUTE, r, 2, border_radius=6)
            self.text(surf, text, (x0 + 48, y + 1), self.f, INK if not ok else MUTE)
            kw = self.f_small.size(key)[0] + 12
            kr = pygame.Rect(x0 + 300 - 16 - kw, y, kw, 22)
            pygame.draw.rect(surf, (50, 54, 62), kr, border_radius=5)
            self.text(surf, key, kr.center, self.f_small, INK, "c")
            y += 34

    def park_view(self, surf, rear_bgr, sensors):
        """Geri görüş kamerası + üstten araç ve sensör bölgeleri."""
        W, H = self.W, self.H
        pw, ph = 400, 225
        x0, y0 = W - pw - 16, 262
        if rear_bgr is not None:
            rgb = cv2.cvtColor(cv2.resize(rear_bgr, (pw, ph)), cv2.COLOR_BGR2RGB)
            img = pygame.image.frombuffer(rgb.tobytes(), (pw, ph), "RGB").convert_alpha()
            mask = pygame.Surface((pw, ph), pygame.SRCALPHA)
            pygame.draw.rect(mask, (255, 255, 255, 255), (0, 0, pw, ph), border_radius=16)
            img.blit(mask, (0, 0), special_flags=pygame.BLEND_RGBA_MIN)
            surf.blit(img, (x0, y0))
            pygame.draw.rect(surf, (20, 22, 26), (x0 - 2, y0 - 2, pw + 4, ph + 4), 4, border_radius=18)
            rrect(surf, (x0 + 10, y0 + 10, 118, 26), (0, 0, 0, 150), 8)
            self.text(surf, "Geri görüş", (x0 + 69, y0 + 23), self.f_small, INK, "c")
        if sensors is None or not sensors.active:
            return
        # üstten araç
        bx, by = (x0 - 120, y0 + 30) if rear_bgr is not None else (W - 126, y0 + 30)
        rrect(surf, (bx - 10, by - 10, 110, 176), GLASS)
        car = pygame.Rect(bx + 30, by + 44, 30, 70)
        pygame.draw.rect(surf, (210, 214, 220), car, border_radius=9)
        pygame.draw.rect(surf, (60, 66, 76), (car.x + 5, car.y + 14, 20, 14), border_radius=3)

        def zcol(d):
            if d < 0.35:
                return RED
            if d < 0.9:
                return AMBER
            if d < 1.6:
                return GREEN
            return (70, 74, 82)
        n = len(sensors.front)
        for side, vals, cy, a_mid in (("f", sensors.front, car.top, -90), ("r", sensors.rear, car.bottom, 90)):
            for i, d in enumerate(vals):
                k = i if side == "r" else n - 1 - i     # ön: soldan sağa ters
                a0 = a_mid - 50 + k * 100 / n
                for ring in range(3):
                    lit = d < (1.6, 0.9, 0.35)[ring]
                    r0 = 22 + ring * 10
                    col = zcol(d) if lit else (60, 64, 72)
                    arc_poly(surf, (car.centerx, cy), r0, r0 + 6, a0 + 2, a0 + 100 / n - 2, col, 6)
        near = sensors.nearest()
        if near < 1.6:
            self.text(surf, f"{near:.1f} m", (car.centerx, by + 150), self.f_small, zcol(near), "c")

    def toasts_draw(self, surf, now, y=150):
        """Ceza (kırmızı) ve bilgi (yeşil) kartları: sol kenarda, puanın altında."""
        keep = [t for t in self.toasts if now - t[1] <= 5]
        self.toasts = keep
        for msg, t0, col in keep[-4:]:
            age = now - t0
            w = self.f_mid.size(msg)[0] + 40
            x = 16 - int(max(0, 0.25 - age) * 1200)
            rrect(surf, (x, y, w, 40), (20, 20, 24, 215), 10)
            pygame.draw.rect(surf, col, (x, y, 6, 40), border_top_left_radius=10, border_bottom_left_radius=10)
            self.text(surf, msg, (x + 20, y + 20), self.f_mid, INK, "ml")
            y += 48

    def result(self, surf, ok, score, reason):
        rrect(surf, (self.W // 2 - 260, self.H // 2 - 90, 520, 180), (14, 16, 20, 225), 24)
        self.text(surf, "GEÇTİ" if ok else "KALDI", (self.W // 2, self.H // 2 - 26), self.f_title,
                  GREEN if ok else RED, "c")
        self.text(surf, f"{score} puan  ·  {reason}", (self.W // 2, self.H // 2 + 46), self.f_mid, INK, "c")
