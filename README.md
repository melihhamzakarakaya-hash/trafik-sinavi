# Otonom Araç – TEKNOFEST Robotaksi Hazırlık Projesi

CARLA simülatöründe görüntü işleme ve kontrol algoritmalarıyla otonom sürüş.

## Yol haritası

| Aşama | İçerik | Durum |
|---|---|---|
| 1.1 | CARLA kurulumu, bağlantı, kamera | ✅ `apps/01_baglanti_testi.py` |
| 1.2 | Klasik şerit tespiti (Canny + Hough) + veri kaydı | ✅ `apps/02_serit_tespiti.py` |
| 1.3 | Kendi kontrolcümüzle sürüş (Pure Pursuit + PID) | ✅ `apps/03_otonom_surus.py` |
| 1.4 | YOLO ile trafik levhası / ışık / yaya tespiti | ⏳ |
| 1.5 | Derin öğrenme ile şerit segmentasyonu | ⏳ |
| 1.6 | Görev durum makinesi (dur, dön, durağa yanaş, park) | ⏳ |
| 1.7 | Kamera tabanlı sürüş (simülatör bilgisi olmadan) | ⏳ |
| 1.8 | ROS 2 entegrasyonu | ⏳ |

## Kurulum

```bash
# Simülatör: ~/CARLA_0.9.16 (UE4, 8 GB)
# Python ortamı (CARLA istemcisi Python 3.10-3.12 ister)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Çalıştırma

İki terminal:

```bash
# Terminal 1 – simülatör
./scripts/carla_baslat.sh            # düşük kalite (önerilen)
./scripts/carla_baslat.sh Epic       # yüksek kalite

# Terminal 2 – kod
source .venv/bin/activate
python apps/01_baglanti_testi.py
python apps/02_serit_tespiti.py --kaydet
python apps/03_otonom_surus.py --hiz 40 --npc 30
python apps/03_otonom_surus.py --town Town05
```

Elle sürmek için CARLA'nın kendi örneği: `python ~/CARLA_0.9.16/PythonAPI/examples/manual_control.py`

## Proje yapısı

```
otonom/
  sim.py                 CARLA oturumu: senkron mod, ego araç, kamera, temizlik
  cli.py                 ortak komut satırı argümanları
  hud.py                 ekran üstü bilgi paneli
  perception/lane.py     klasik şerit tespiti
  planning/route.py      waypoint rota tamponu, koordinat dönüşümü
  control/controllers.py PID, hız kontrolcüsü, Pure Pursuit
apps/                    çalıştırılabilir adımlar
scripts/carla_baslat.sh  simülatörü NVIDIA GPU'da başlatır
data/                    kaydedilen kareler, veri setleri (git dışı)
```

## Temel kavramlar

- **Senkron mod:** Simülasyon yalnızca `world.tick()` çağrılınca bir adım (1/20 sn) ilerler. Böylece kod yavaş da olsa fizik ve sensörler tutarlı kalır.
- **Pure Pursuit:** Önde `Ld` metre ileride bir hedef nokta seçilir. Direksiyon açısı `δ = atan(2·L·sin α / Ld)` ile bulunur (L: dingil mesafesi, α: hedefin araca göre açısı). Hız arttıkça `Ld` büyür, böylece sürüş daha yumuşak olur.
- **PID:** Hedef hız ile gerçek hız arasındaki farka göre gaz veya fren verir.
- **CARLA koordinatları:** x ileri, y sağ, z yukarı (sol-el sistemi). Direksiyonda + değer sağa döner.
