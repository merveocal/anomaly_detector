#  Endüstriyel Anomali Tespit Sistemi

Gerçek zamanlı kamera tabanlı endüstriyel hata ve anomali tespit masaüstü uygulaması.

---

##  Proje Yapısı

```
anomaly_detector/
├── main.py          → Uygulama başlangıç noktası
├── ui.py            → PyQt6 masaüstü arayüzü
├── detector.py      → Anomali tespit motorları
├── camera.py        → Kamera akış yönetimi
├── requirements.txt → Bağımlılıklar
└── logs/            → Tespit edilen anomali kayıtları (otomatik oluşur)
```

---

##  Kurulum

### 1. Python ortamı hazırla (önerilen: venv)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. Bağımlılıkları kur
```bash
pip install -r requirements.txt
```

### 3. Uygulamayı başlat
```bash
python main.py
```

---

##  Kullanım

### Adım 1 — Kamera Seçimi
- Sağ paneldeki "Kamera" açılır menüsünden bağlı kameranızı seçin
- Genellikle dizüstü kamera = Kamera 0, harici kamera = Kamera 1

### Adım 2 — Tespit Yöntemi
| Yöntem         | Açıklama                                         | İdeal Kullanım              |
|----------------|--------------------------------------------------|-----------------------------|
| İstatistiksel  | Z-score + MOG2 arka plan modeli                  | Genel amaçlı, leke, kir     |
| Kenar Tabanlı  | Canny kenar farkı analizi                        | Çatlak, kırık, yapısal hata |
| Kombine        | İkisinin ortalaması                              | Maksimum hassasiyet         |

### Adım 3 — Kalibrasyon (Önerilen)
1. ** BAŞLAT**'a basın
2. Kamera önüne **normal/kusursuz** bir ürün koyun
3. ** KALİBRE ET**'e basın — 30 kare normal örnek toplanır
4. Kalibrasyon sonrası sistem sapmaları anomali olarak işaretler

### Adım 4 — Eşik Ayarı
- Eşik düşük → Daha hassas (fazla tetikleme olabilir)
- Eşik yüksek → Sadece belirgin hatalar yakalanır
- Önerilen başlangıç: **0.35 – 0.45**

---

##  Çıktılar

- **Ekran**: Canlı görüntü üzerinde kırmızı bounding box ve ısı haritası
- **Log dosyası**: `logs/anomaly_log_TARIH.jsonl` — her anomali olayı JSON formatında
- **Görüntüler**: `logs/anomaly_KAREID_ZAMAN.jpg` — yakalanan hata görüntüleri

---

