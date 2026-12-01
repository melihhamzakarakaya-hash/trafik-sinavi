#!/usr/bin/env bash
# Ehliyet sınavını tek komutla başlatır: CARLA kapalıysa açar, hazır olunca sınavı açar.
#   ./scripts/sinav.sh                 # sen sür (Karatay parkuru)
#   ./scripts/sinav.sh --surucu otonom # otonom sürücüyü izle
#   ./scripts/sinav.sh --asama park    # yalnızca paralel park çalış
cd "$(dirname "$0")/.." || exit 1
PY=.venv/bin/python

if ! pgrep -f "[C]arlaUE4-Linux-Shipping" >/dev/null; then
    echo "CARLA açılıyor (ilk açılış 1-2 dakika sürebilir)..."
    nohup ./scripts/carla_baslat.sh Epic --offscreen >/tmp/carla_sunucu.log 2>&1 &
    until $PY -c "
import carla, sys
c = carla.Client('localhost', 2000); c.set_timeout(3)
try: c.get_world()
except RuntimeError: sys.exit(1)" 2>/dev/null; do
        if ! pgrep -f "[C]arlaUE4-Linux-Shipping" >/dev/null; then
            echo "CARLA açılamadı, günlük: /tmp/carla_sunucu.log"; exit 1
        fi
        sleep 3
    done
    echo "CARLA hazır."
fi

exec $PY apps/07_trafik_sinavi.py --parkur parkurlar/karatay_sinav.json "$@"
