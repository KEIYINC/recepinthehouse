# Recep Gesture App

Kisisel kullanim icin yerel Python tabanli bir gesture-to-image MVP'si.
Webcam acikken MediaPipe Holistic ile vucut pozu, sol el ve sag el landmarklari ayni anda okunur. Tanimli hareketlerden biri yeterince stabil gorulurse `assets/` klasorundeki eslesen gorsel veya GIF kamera goruntusunun uzerinde buyuk overlay olarak gosterilir.

## Python ve sanal ortam

Bu makinede kontrol edilen Python surumu:

```bash
python3 --version
```

Sonuc: `Python 3.10.5`

Bu surum MediaPipe icin uygundur. Onerilen sanal ortam yapisi:

```bash
cd /Users/macbook/Desktop/recep-gesture-app
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Calistirma

```bash
cd /Users/macbook/Desktop/recep-gesture-app
source .venv/bin/activate
python main.py
```

Uygulama acildiginda:

- Kamera goruntusu uzerinde pose ve hand landmarklari cizilir.
- `Gesture`, `Candidate`, `FPS`, `Q: quit`, `stable frames`, `cooldown` ve gesture debug degerleri gorunur.
- Cikmak icin `Q` tusuna basin.

macOS kamera izni sorarsa Terminal veya kullandiginiz terminal uygulamasi icin izni verin.

## Tanimli hareketler

Bu surumde dort hareket vardir:

- `OK_SIGN`: Bas parmak ve isaret parmagi birlesip halka/top isareti yapar. Varsayilan medya: `Recep İvedik top.png`
- `COVER_POSE`: Iki el duz/aciğa yakin halde ust uste gelir. Varsayilan medya: `recep ivedik kapak.png`
- `SIDE_FIST`: El yumruk olur, yandan/kapali sekilde gosterilir. Varsayilan medya: `Recep ivedik eczane.png`
- `ROOF_POSE`: Eller kafanin ustunde ucgen/cati sekli yapar. Varsayilan medya: `Recep Kafam.png`

`ROOF_POSE` icin temel kurallar:

- Iki el de gorunur olmalidir.
- Bilekler omuzlardan yukarida olmalidir.
- Isaret parmak uclari bas hizasinda veya daha yukarida olmalidir.
- Sol ve sag isaret parmak ucu birbirine yakin olmalidir.
- Bilekler birbirinden yeterince ayrik, parmak uclari bileklerden yukarida olmalidir.

Tum hareketlerde gesture tek frame ile tetiklenmez; varsayilan olarak `7` stabil frame gerekir. Tetikten sonra `3` saniye cooldown vardir.

Esikler `main.py` basindaki sabitlerden ayarlanabilir:

```python
STABLE_FRAME_TARGET = 7
COOLDOWN_SECONDS = 3.0
INDEX_TIP_MAX_DISTANCE = 0.115
OK_RING_MAX_SCALE_DISTANCE = 0.55
COVER_CENTER_MAX_SCALE_DISTANCE = 1.45
FIST_TIP_TO_PALM_MAX_SCALE_DISTANCE = 1.45
```

## Medya eslestirme

Uygulama internetten gorsel indirmez. Sadece `assets/` klasorundeki yerel dosyalari kullanir.

`gesture_media_map.json` icinde gesture -> medya adaylari bulunur:

```json
{
  "ROOF_POSE": [
    "Recep Kafam.jpg",
    "Recep Kafam.png"
  ],
  "OK_SIGN": [
    "Recep İvedik top.png"
  ],
  "COVER_POSE": [
    "recep ivedik kapak.png"
  ],
  "SIDE_FIST": [
    "Recep ivedik eczane.png"
  ]
}
```

Baska dosya kullanmak icin ilgili JSON listesinin basina istediginiz dosya adini ekleyin. Dosya `assets/` klasorunde olmalidir.

Desteklenen formatlar:

- PNG
- JPG / JPEG
- GIF

GIF dosyalari Pillow ile frame frame oynatilir. Herhangi bir GIF yukleme sorunu olursa uygulama cokmeden uyari basar.

## Hata toleransi

- Kamera acilamazsa uygulama acik ve net hata mesaji vererek kapanir.
- Landmark bulunamazsa uygulama cokmez; ekranda beklenen bilgi ve debug durumu gorunur.
- Medya dosyasi bulunamazsa uygulama cokmez; beklenen dosya adlarini ekranda ve terminalde gosterir.
- `Q` ile kamera serbest birakilir ve OpenCV pencereleri kapatilir.

## Sonraki adimlar

- `POINTING`: El landmarklarinda isaret parmagi acik, diger parmaklar kapali durumunu yeni `detect_pointing(...)` fonksiyonu ile ekleyin.
- Daha hassas `SIDE_FIST`: Bir kac ornek frame'den landmark mesafelerini kaydedip esikleri kisinin eline gore ayarlayin.
- Ozel hareket kaydetme modu: Belirli tusla landmark dizilerini JSON/CSV olarak kaydedin, sonra bu orneklerden ortalama mesafe/aci esikleri veya basit bir siniflandirici uretin.
