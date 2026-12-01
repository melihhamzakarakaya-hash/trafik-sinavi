# Trafik Sınavı Simülatörü + Otonom Araç

> Bu klasör `~/Belgeler/goruntu` projesinin kopyası üzerine kuruldu (orijinal dokunulmadan duruyor).
> Yeni olan: **ehliyet sınavı simülatörü** ve **gerçek dünya haritası (OpenStreetMap) içe aktarma**.

## Trafik sınavı (yeni)

```bash
source .venv/bin/activate          # CARLA açık olmalı: ./scripts/carla_baslat.sh

# Sen sür (klavye), CARLA şehrinde rastgele güzergâh
python apps/07_trafik_sinavi.py --town Town05

# Otonom aracı sınava sok; zorluk 1-4 (4: gece + yağmur + trafik + aniden yola çıkan yaya)
python apps/07_trafik_sinavi.py --surucu otonom --zorluk 4
```

**Gerçek bir yerde sınav (ör. ehliyet sınav alanı):**

1. Google Haritalar'da alana sağ tıkla, en üstteki `enlem, boylam` sayısına tıkla (kopyalanır).
2. Yolları indir ve CARLA haritasına çevir:
   ```bash
   python scripts/osm_indir.py --merkez "39.9208, 32.8541" --yaricap 500 --ad sinav_alani
   ```
3. Güzergâhı yaz: `parkurlar/ornek_kizilay.json` dosyasını kopyala, `noktalar` listesine
   Google Haritalar'dan kopyaladığın noktaları sırayla koy (başlangıç → ara noktalar → bitiş).
4. `python apps/07_trafik_sinavi.py --parkur parkurlar/sinav_alani.json`

**Kurallar ve cezalar** (`otonom/exam/referee.py`): 100 puandan başlanır, 70 altı ya da ağır ihlal = KALDI.

| İhlal | Ceza |
|---|---|
| Kırmızı ışıkta geçmek · yayaya/araca çarpmak | sınav biter |
| Ters yön | −20 |
| Engele/kaldırıma çarpma | −20 |
| Süre aşımı | −15 |
| Yoldan çıkma · dur levhasında tam durmama · güzergâhtan sapma | −10 |
| Hız sınırı (+5 km/h tolerans, her 3 sn) · sinyalsiz dönüş | −5 |
| Düz şerit çizgisini geçme | −3 |
| Sinyalsiz şerit değiştirme | −2 |

Sınav sonunda `data/karneler/` altına karne (PNG + JSON) kaydedilir: harita üstünde güzergâh, gidilen yol ve ihlal yerleri.

**Tuşlar:** W/↑ gaz · S/↓ fren · A/D direksiyon · Space el freni · Z/C sol/sağ sinyal · X sinyal kapat ·
R geri vites · M mini harita · L şerit çizgileri · N rota çizgisi · ESC bitir

**Yokuşlar ve binalar** (`otonom/terrain.py`): `osm_indir.py` yolların yanında SRTM 30 m yükseklik
ızgarasını (`_yukseklik.npz`) ve OSM bina izlerini (`_binalar.json`) de indirir. Yükseklik her yolun
OpenDRIVE profiline işlenir, yani yokuşlar gerçek. Binalar kat sayısına göre (yoksa türüne göre tahmini)
yükseklikte, motorun küpleriyle örülmüş kutular olarak konur; çarpınca hakem ceza yazar. Mini harita da
binaları gösterir. İstemezsen `--yokussuz` / `--binasiz`.

**Otomatik evler:** OSM'de mahallelerin çoğu işaretlenmemiş (Karatay'da 1,5 km²'de yalnızca 129 bina var),
bu yüzden sokaklar boş kalıyordu. `terrain.fill_houses` güzergâhın 300 m çevresindeki yolların iki yakasına,
kaldırım payı bırakarak 15 m aralıkla 1–5 katlı ev kutuları dizer. Kavşak ağızlarına, yola ve gerçek OSM
binalarına taşan ev konmaz; yerleşim her çalıştırmada aynıdır. Kapatmak için `--evsiz`.

**Konya Karatay sınav alanı:** `parkurlar/karatay_sinav.json`, Kumköprü caddeleri arasında 2,1 km'lik bir tur
(11 dönüş, 10 kavşak geçişi, 50 km/h). Resmî sınav güzergâhı değil; alanın gerçek haritası üzerinde seçilmiş
bir deneme turu. Harita kaynak dosyaları depoda, `.xodr` ilk çalıştırmada üretilir.

    python apps/07_trafik_sinavi.py --parkur parkurlar/karatay_sinav.json               # sen sür
    python apps/07_trafik_sinavi.py --parkur parkurlar/karatay_sinav.json --surucu otonom

![Karatay parkuru](docs/harita.png)

**Gerçek haritaların sınırları:** Ağaç, kaldırım taşı, levha modeli yok; binalar ve otomatik evler düz kutu (çatı ve pencere yok).
Yollar arasındaki boş zemin düz kalır, eğim yalnızca yollarda. CARLA bu yollara
şerit çizgisi koymadığı için çizgiler ve rota kamera görüntüsünün üstüne çiziliyor (`otonom/exam/overlay.py`).
Trafik ışıkları OSM'deki bilgiye göre konur; eksikse `--tum-kavsak-isik` ile her kavşağa konabilir.

---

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
  osm.py                 OpenStreetMap indirme, OpenDRIVE'a çevirme, enlem/boylam <-> CARLA
  terrain.py             yükseklik verisi -> yol eğimi, OSM binaları -> CARLA'da kutular
  exam/course.py         sınav güzergâhı, ilerleme, "120 m sonra sola dön" talimatları
  exam/referee.py        hakem: kurallar ve puanlama
  exam/drivers.py        klavye sürücü ve otonom sınav sürücüsü
  exam/mapview.py        mini harita ve karne haritası
  exam/overlay.py        şerit çizgilerini ve rotayı kamera görüntüsüne çizme
parkurlar/               sınav güzergâhı dosyaları (JSON)
apps/                    çalıştırılabilir adımlar
scripts/carla_baslat.sh  simülatörü NVIDIA GPU'da başlatır
scripts/osm_indir.py     gerçek bölgenin yollarını indirir ve çevirir
data/                    kaydedilen kareler, veri setleri (git dışı)
```

## Temel kavramlar

- **Senkron mod:** Simülasyon yalnızca `world.tick()` çağrılınca bir adım (1/20 sn) ilerler. Böylece kod yavaş da olsa fizik ve sensörler tutarlı kalır.
- **Pure Pursuit:** Önde `Ld` metre ileride bir hedef nokta seçilir. Direksiyon açısı `δ = atan(2·L·sin α / Ld)` ile bulunur (L: dingil mesafesi, α: hedefin araca göre açısı). Hız arttıkça `Ld` büyür, böylece sürüş daha yumuşak olur.
- **PID:** Hedef hız ile gerçek hız arasındaki farka göre gaz veya fren verir.
- **CARLA koordinatları:** x ileri, y sağ, z yukarı (sol-el sistemi). Direksiyonda + değer sağa döner.
