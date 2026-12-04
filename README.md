# Trafik Sınavı Simülatörü + Otonom Araç

> Bu klasör `~/Belgeler/goruntu` projesinin kopyası üzerine kuruldu (orijinal dokunulmadan duruyor).
> Yeni olan: **ehliyet sınavı simülatörü** ve **gerçek dünya haritası (OpenStreetMap) içe aktarma**.

## İndir ve kur

**Gerekenler:** Linux (Ubuntu 22.04+ / Fedora), NVIDIA ekran kartı (en az 6 GB önerilir),
~20 GB boş disk, Python 3.10–3.12.

**1. Projeyi indir** (ikisinden biri):

```bash
git clone https://github.com/melihhamzakarakaya-hash/trafik-sinavi
cd trafik-sinavi
```

ya da git kullanmadan: [ZIP olarak indir](https://github.com/melihhamzakarakaya-hash/trafik-sinavi/archive/refs/heads/main.zip),
klasöre çıkar ve terminalde o klasöre gir.

**2. CARLA 0.9.16 simülatörünü indir** (yaklaşık 8 GB):
[github.com/carla-simulator/carla/releases/tag/0.9.16](https://github.com/carla-simulator/carla/releases/tag/0.9.16)
sayfasından Linux paketini (`CARLA_0.9.16.tar.gz`) indir ve ev klasörüne çıkar:

```bash
mkdir -p ~/CARLA_0.9.16
tar -xzf ~/İndirilenler/CARLA_0.9.16.tar.gz -C ~/CARLA_0.9.16   # Downloads ise ~/Downloads
```

Başka bir yere çıkardıysan yolunu belirt: `export CARLA_ROOT=/senin/yolun/CARLA_0.9.16`

**3. Python ortamını kur:**

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**4. Başlat:**

```bash
./scripts/sinav.sh
```

CARLA kapalıysa kendisi açar (ilk açılış 1-2 dakika), sonra alan/sürücü/zorluk seçim ekranı gelir.
Gerçek harita dosyaları (`.xodr`) ilk çalıştırmada `data/haritalar/` içindeki OSM verisinden otomatik üretilir.

## Trafik sınavı (yeni)

```bash
./scripts/sinav.sh                 # seçim ekranı: Konya Karatay / Meram / Selçuklu, sürücü, zorluk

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
| Düz şerit çizgisini geçme (kavşaktan uzakta, karşı şeride taşma) | −3 |
| Sinyalsiz şerit değiştirme | −2 |
| Kemersiz hareket · yokuşta durmama · yokuşta geri kaçırma · park yerine yerleşememe | −10 |
| Sinyalsiz kalkış · karanlıkta farsız sürüş · parkta fazla manevra · park ederken bordüre çıkma | −5 |
| Ayna ayarsız kalkış · el freni çekiliyken gaz | −3 |
| Park süresi (3 dk) aşımı | −15 |
| Park 3 denemede olmazsa · park ederken araca çarpma | sınav biter |

**Türkiye sınavı gibi aşamalar** (`otonom/exam/stages.py`):

1. **Hazırlık:** kemeri tak (K), aynaları ayarla (Y), motoru çalıştır (E), gece kısa farları yak (H),
   sol sinyal ver (Z), el frenini indir (Boşluk), kalk. Ekranda işaretlenen bir liste var.
2. **Trafik:** sınav güzergâhı, talimatlar ve hakem.
3. **Yokuşta kalkış:** güzergâhın en dik yokuşu yere sarı çizgilerle işaretlenir. Orada dur, el frenini çek,
   sonra geri kaçırmadan kalk (0,4 m'den fazla geri kaçmak ceza).
4. **Paralel park:** güzergâhın sonunda iki park etmiş aracın arasında 8 m'lik boşluk. Park edip el frenini
   çekince değerlendirilir: araç çizgilerin içinde ve 10°'den az açıyla olmalı. 3 hak var.

Tek bir aşamayı çalışmak için: `--asama park` ya da `--asama rampa` (araç aşamanın 60 m öncesinden başlar).
Kapatmak için `--parksiz` / `--rampasiz`.

**Park sistemleri** (`otonom/exam/parking.py`): ön ve arka tamponda 4'er bölgeli park sensörü (yaklaştıkça
hızlanan bip, 0,3 m altında sürekli ton) ve geri viteste geri görüş kamerası. Kameradaki yardımcı çizgiler
direksiyonla kıvrılır, 1 m ve 2 m mesafe çizgileri var (V ile gizlenir). Otonom sürücü paralel parkı da
kendisi yapar: aracın aks aralığını ve azami direksiyon açısını fizik verisinden okur, ilk yayda dönüş
yarıçapını ölçer, ikinci yayda direksiyonu kalan yanal mesafeye göre sürekli ayarlar.

Sınav sonunda `data/karneler/` altına karne (PNG + JSON) kaydedilir: harita üstünde güzergâh, gidilen yol ve ihlal yerleri.

**Tuşlar:** W/↑ gaz · S/↓ fren · A/D direksiyon · Boşluk el freni (çek/indir) · R geri vites (dururken) ·
K kemer · Y ayna · E motor · H far · Z/C sol/sağ sinyal (dönüş bitince kendiliğinden kapanır) · X sinyal kapat ·
M mini harita · L şerit çizgileri · N rota çizgisi · V geri görüş · ESC bitir

**Yokuşlar ve binalar** (`otonom/terrain.py`): `osm_indir.py` yolların yanında SRTM 30 m yükseklik
ızgarasını (`_yukseklik.npz`) ve OSM bina izlerini (`_binalar.json`) de indirir. Yükseklik her yolun
OpenDRIVE profiline işlenir, yani yokuşlar gerçek. Binalar kat sayısına göre (yoksa türüne göre tahmini)
yükseklikte, motorun küpleriyle örülmüş kutular olarak konur; çarpınca hakem ceza yazar. Mini harita da
binaları gösterir. İstemezsen `--yokussuz` / `--binasiz`.

**Gerçek görünüm** (`otonom/dress.py`, `otonom/exam/render.py`): OSM'de mahallelerin çoğu işaretlenmemiş
(Karatay'da 1,5 km²'de yalnızca 129 bina var). Güzergâhın çevresindeki yolların iki yakasına CARLA'nın kendi
ev ve apartman modelleri, ön cepheleri yola bakacak şekilde dizilir (Konya mahallesi gibi çoğu 4–6 katlı
apartman). OSM'deki gerçek bina izleri, ölçüsüne en uygun modelle doldurulur. Kaldırım hizasına ağaç,
bahçelere çalı konur. Yolların dışına arazinin eğimini izleyen zemin karoları döşenir.

CARLA, OSM yollarını düz bej, zemini beyaz çizer. Görüntü güzelleştirici, derinlik ve anlamsal kamerayla
her pikselin dünyadaki yerini bulur ve dünyaya bağlı dokular basar: yola asfalt, yol kenarına bordür ve
kilit taşı kaldırım, kalan zemine kuru çimen ve toprak. Motorun ışığı ve gölgeleri korunur. Yarım
çözünürlükte hesaplanır (kare başına ~33 ms). Zayıf makinede hepsini kapatmak için `--sade`,
yalnızca otomatik binaları kapatmak için `--evsiz`.

**Hız ve görüntü kalitesi:** Tek komutla başlatmak için `./scripts/sinav.sh` (CARLA kapalıysa Epic kalitede
açar). Bu laptopta (RTX 4060) Epic kalitede kare başına ~35 ms, yani gündüz ~28 fps, gece-yağmur-trafikte
~21 fps (simülasyon 20 fps'te koşar). Bunu sağlayanlar:

- Sonraki kare sunucuda çizilirken önceki kare işlenir (iş hattı, 1 karelik gecikme).
- Derinlik/etiket kameraları yarım çözünürlükte; geri görüş kameraları yalnızca geri viteste çalışır.
- Güzelleştirici yalnızca yüzey piksellerinde hesap yapar (~20 ms).
- Otonom sürücü ve park sensörü dünyadaki binlerce statik nesneyi taramaz, yalnızca araç ve yayaları.
- Trafik yöneticisi yalnızca NPC araç varsa açılır; gerçek haritada trafik güzergâh çevresinde (en çok 20 araç).
- Yaya olmayan zorlukta OpenDRIVE yüklerken yaya navigasyonu üretilmez. Sunucunun bunun için başlattığı
  `RecastBuilder` dakikalarca bir çekirdeği tam meşgul ediyordu, sunucu kapansa da kalıp portu tutabiliyor.
- RGB kamerada hareket bulanıklığı ve mercek efektleri kapalı; gündüz güneşi alçak (uzun gölgeler);
  görüntüye hafif kontrast eğrisi; ufkun altındaki boşluk uzak bozkır ve pusla dolar; gece çizgiler kısılır.

Nerede zaman harcandığını görmek için `PROFIL=1` ile çalıştır: her 100 karede bölüm bölüm süreleri yazar.

**Seçim ekranı:** `./scripts/sinav.sh` (ya da alan vermeden `python apps/07_trafik_sinavi.py`) açılışta
sınav alanını, sürücüyü (sen / otonom) ve zorluğu sordurur. `parkurlar/` içindeki her JSON bir kart olur, yanında
alanın OSM'den çizilmiş haritası ve parkur noktaları görünür. Tuşlar: Yukarı/Aşağı alan · S/O sürücü ·
1-4 zorluk · Enter başla. Fareyle de seçilir. `--parkur` verilirse ekran atlanır, `--secim` ile zorla açılır.
Karttaki yazılar parkur JSON'undaki `baslik`, `ilce`, `aciklama` alanlarından gelir.

**Konya sınav alanları** (hepsi 50 km/h, başladığı yerde biten tur; resmî sınav güzergâhı değil, alanın gerçek
haritası üzerinde `scripts/parkur_bul.py` ile seçilmiş deneme turları):

| Alan | Dosya | Yer | Tur |
|---|---|---|---|
| Karatay | `parkurlar/karatay_sinav.json` | Mengene / Kumköprü, Fetih Cd. çevresi | 2,1 km, 11 dönüş |
| Meram | `parkurlar/meram_sinav.json` | Karahüyük Mah., Acarlar Sk. çevresi | 2,1 km, 16 dönüş |
| Selçuklu | `parkurlar/selcuklu_sinav.json` | Yazır Mah., Elmalı Hamdi Hoca Cd. çevresi | 2,5 km, 15 dönüş |

Yerler harita kayıtları ve haberlerden bulundu ("Mengene Direksiyon Sınav Alanı" Moovit'te Selçuklu yazsa da
Karatay'ın Mengene Mahallesi'nde, yani Kumköprü alanının yanında). Harita kaynak dosyaları depoda, `.xodr` ilk
çalıştırmada üretilir.

**Yeni alan eklemek:**

    python scripts/osm_indir.py --merkez "37.8208, 32.4371" --yaricap 600 --ad meram_sinav
    python scripts/parkur_bul.py --osm data/haritalar/meram_sinav.osm \
        --ad "Konya Meram sınav alanı (Karahüyük turu)" --cikti parkurlar/meram_sinav.json

`parkur_bul.py` CARLA'da haritayı açar, merkeze yakın ~2 km'lik, bol dönüşlü, aynı yoldan iki kez geçmeyen
turlar dener ve en iyisini yazar. OSM'den üretilen bazı haritalarda bir yol parçasının sonu hiç gelmiyor,
CARLA'nın rota planlayıcısı orada sonsuz döngüde belleği bitiriyordu; `otonom/exam/course.py` içindeki
`SafeRoutePlanner` böyle parçaları atlar.

**Yokuşlu kavşaklar:** Yükseklik her yolun referans çizgisinde ölçülür ve şerit boyunca yana doğru sabit kalır.
Kavşakta bağlantı yollarının referans çizgileri birkaç metre arayla üst üste bindiği için yokuşta yüzeyler
arasında 30 cm'ye varan basamaklar oluşuyordu (araç "kaldırıma çarptı" cezası alıyordu). `terrain.add_elevation`
artık her kavşağı tek yükseklikte düz tutar ve çevresindeki 12 m'de araziye yumuşakça geçer (Meram'da en büyük
basamak 32 cm'den 7 cm'ye indi). Bedeli: kavşaklar arası kısa yollar biraz dikleşir (Selçuklu parkurunda en dik
yer %11,9). Otonom sürücü de keskin virajda daha yakına bakar (iç tarafı kesmez) ve virajdan çıkarken yola
hizalanmadan hızlanmaz.

    python apps/07_trafik_sinavi.py --parkur parkurlar/karatay_sinav.json               # sen sür
    python apps/07_trafik_sinavi.py --parkur parkurlar/karatay_sinav.json --surucu otonom

![Karatay parkuru](docs/harita.png)

**Gerçek haritaların sınırları:** Levha modeli yok. Cami gibi hazır modeli olmayan büyük OSM yapıları kutu
olarak kalır. Zemin karoları 16 m'lik düz parçalar, dik yerlerde kenarları belli olur. CARLA bu yollara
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
  exam/menu.py           açılıştaki alan / sürücü / zorluk seçim ekranı
parkurlar/               sınav güzergâhı dosyaları (JSON)
apps/                    çalıştırılabilir adımlar
scripts/carla_baslat.sh  simülatörü NVIDIA GPU'da başlatır
scripts/osm_indir.py     gerçek bölgenin yollarını indirir ve çevirir
scripts/parkur_bul.py    gerçek haritada sınav turu arar, parkur JSON'u yazar
data/                    kaydedilen kareler, veri setleri (git dışı)
```

## Temel kavramlar

- **Senkron mod:** Simülasyon yalnızca `world.tick()` çağrılınca bir adım (1/20 sn) ilerler. Böylece kod yavaş da olsa fizik ve sensörler tutarlı kalır.
- **Pure Pursuit:** Önde `Ld` metre ileride bir hedef nokta seçilir. Direksiyon açısı `δ = atan(2·L·sin α / Ld)` ile bulunur (L: dingil mesafesi, α: hedefin araca göre açısı). Hız arttıkça `Ld` büyür, böylece sürüş daha yumuşak olur.
- **PID:** Hedef hız ile gerçek hız arasındaki farka göre gaz veya fren verir.
- **CARLA koordinatları:** x ileri, y sağ, z yukarı (sol-el sistemi). Direksiyonda + değer sağa döner.
