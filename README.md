# Hayvan Barınağında Çıkış Sonucunun Tahmini – Veri Ön İşlemenin Etkisi

Veri Madenciliği dersi projesi (2026–2027 Güz).

Austin Animal Center'ın giriş ve çıkış kayıtlarıyla, bir hayvanın **barınağa giriş anında bilinen bilgilerinden** çıkış sonucunu (5 sınıf) tahmin ediyoruz. Asıl soru modelin kendisi değil, **veri ön işlemenin sonucu ne kadar değiştirdiği**. Bunu iki deneyle ölçüyoruz:

| Deney | İçerik |
|---|---|
| **Deney I** (baseline) | Yalnızca modelin çalışması için zorunlu düzenlemeler |
| **Deney II** | Kapsamlı veri ön işleme |

İki deneyde problem, model (Multinomial Logistic Regression), model parametreleri, değerlendirme protokolü ve test kayıtları aynıdır. Parametreler `src/ortak.py` içindedir.

## Sonuç (aynı 34.502 test kaydı)

| Metrik | Deney I | Deney II |
|---|---|---|
| Macro F1 | 0,4597 | 0,4764 |
| Balanced Accuracy | 0,4373 | 0,4543 |
| Accuracy | 0,6160 | 0,6312 |

İyileşme küçüktür ve büyük kısmı `Transfer` sınıfından gelir. `Other` sınıfı Deney II'de tanınmıyor. Adım adım ek deneyde belirgin sıçrama yaş ayrıklaştırmasında görülür. Ön işleme model sütun sayısını 3.390'dan 266'ya indirir.

## Veri seti

City of Austin açık veri portalı, 10/2013 – 05/2025 arası kayıtlar:

- Giriş: https://catalog.data.gov/dataset/austin-animal-center-intakes-10-01-2013-to-05-05-2025 (173.812 satır, 12 sütun)
- Çıkış: https://catalog.data.gov/dataset/austin-animal-center-outcomes-10-01-2013-to-05-05-2025 (173.775 satır, 12 sütun)

Giriş ve çıkış kayıtları bire-bir eşleştirilerek 172.551 "ziyaret" elde edilir. Çıkış sonucu boş olan 43 ziyaret atılır. Veri hayvan bazında 138.006 eğitim ve 34.502 test ziyaretine ayrılır (aynı hayvan iki tarafta yer almaz).

> **Veri bu depoda yoktur.** İndirilen dosyalar `data/raw/intakes.csv` ve `data/raw/outcomes.csv` adıyla konmalıdır. `data/processed/` altındaki dosyalar defterler çalıştırılınca üretilir.

## Ele alınan veri problemleri

Eksik değer (`Name`, hedef), gizli eksik değer (`Unknown`, `NULL`), negatif ve `0 years` yaş, birebir tekrar kayıtlar, çok yüksek kategori sayısı (cins 2.730, adres 59.369), tutarsız yazım (`Pit Bull/Boxer` – `Boxer/Pit Bull`), çarpık yaş dağılımı ve 84,5 kat sınıf dengesizliği.

Uygulanan yöntemler: mantık kontrolü ve doldurma, metin standartlaştırma, kavram hiyerarşisi, nadir kategori birleştirme, z-score ve diğer normalizasyonlar, ayrıklaştırma (eşit genişlik / eşit frekans / karar ağacı / ChiMerge), oversampling ve `class_weight` denemeleri, özellik seçimi (chi-square, ileri/geri seçim), SVD ve PCA, örnekleme, veri küpü ve **Haar DWT ile sıkıştırma gösterimi**.

Her yöntem aynı 5 gruplu çapraz doğrulamada denenmiş, yalnızca anlamlı iyileştirenler finale alınmıştır. Özellik seçimi ve SVD finale girmemiştir.

## Defterler

Sıra önemlidir; sonraki defterler öncekilerin ürettiği dosyaları okur.

| # | Defter (`notebooks/`) | İçerik |
|---|---|---|
| 1 | `01_data_discovery` | Dosyaları tanıma, eksik ve tekrar sayımı |
| 2 | `02_data_integration` | Giriş–çıkış eşleştirme → `visits_raw.csv` |
| 3 | `03_experiment1_baseline` | Eğitim–test ayrımı ve Deney I |
| 4 | `04_statistics` | İstatistiksel analiz (yalnız eğitim) |
| 5 | `05_visualization` | Grafikler |
| 6 | `06_similarity_distance` | Benzerlik ve uzaklık ölçüleri |
| 7 | `07_stage6a_cleaning_features` | Temizleme, özellik üretimi, hiyerarşi |
| 8 | `08_stage6b_transform_discretize_balance` | Normalizasyon, ayrıklaştırma, dengesizlik |
| 9 | `09_stage6c_reduction_final` | İndirgeme, final Deney II, ek deneyler |
| 10 | `10_dwt_gosterim` | Haar DWT ile günlük giriş serisinin sıkıştırılması (modele girmez) |

Defterlerin çıktıları kayıtlıdır; veri olmadan da okunabilir.

## Kurulum (Windows, Python 3.12)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Etkileşimli: `.venv\Scripts\python.exe -m jupyter lab` ile açıp defterleri yukarıdan aşağı çalıştırın (çekirdek: bu sanal ortam).

Komut satırından tek defter:

```powershell
$env:PYTHONIOENCODING = "utf-8"
.venv\Scripts\python.exe -m nbconvert --to notebook --execute --ExecutePreprocessor.timeout=14400 --inplace notebooks\09_stage6c_reduction_final.ipynb
```

- `python -m jupyter nbconvert` yerine `python -m nbconvert` kullanın.
- Defter 09 geliştirme bilgisayarında (12 fiziksel çekirdek, 16 GB RAM) yaklaşık 35 dakika sürdü. Bellek azsa diğer programları kapatın; paralel iş sayısı `src/indirgeme.py` içindeki `cv_coklu(n_jobs=4)`.
- BLAS iş parçacığı 3'e sabittir (`src/degerlendirme.py`). Başka bilgisayarda 4. ondalıkta fark olabilir; bu durumda defterdeki yeniden üretim kontrolleri (`assert`) durabilir.
- `requirements.txt` ile sıfırdan temiz kurulum ayrıca denenmedi.

## Klasör yapısı

```
notebooks/   01–10 defterleri (çıktılarıyla)
src/         ortak kod
  ortak.py           model parametreleri, metrikler
  ozellikler.py      yaş dönüşümü, ziyaret numarası
  onisleme.py        temizleme kuralları, Hazirlayici, pipeline_kur
  donusturme.py      normalizasyon, ayrıklaştırma, düzleştirme
  degerlendirme.py   gruplu çapraz doğrulama
  indirgeme.py       özellik seçimi, SVD, test değerlendirmesi, bootstrap
  uzaklik.py         benzerlik/uzaklık formülleri
  grafikler.py       çizim fonksiyonları
figures/     grafikler
results/     özet sonuç tabloları (satır düzeyinde veri içeren dosyalar yüklenmedi)
araclar/     defter ve tablo üreten yardımcı betikler
data/        (depoda yok) raw/ ve processed/
```

## Önemli sonuç tabloları (`results/`)

| Dosya | İçerik |
|---|---|
| `final_1_deney1_vs_deney2.csv` | Deney I – Deney II genel metrikler |
| `final_2_ablation.csv` | Adım adım ek deney (CV ve test) |
| `final_3_sinif_bazinda.csv` | Sınıf bazında precision, recall, F1, AUC |
| `final_4_ek_deneyler.csv`, `final_4b_ek_deneyler_sinif.csv` | Oversampling, class_weight, has_name |
| `final_5_veri_kalitesi_once_sonra.csv` | Veri kalitesi öncesi / sonrası |
| `dwt_oran_rmse.csv` | Haar DWT: tutulan katsayı oranına göre RMSE |

`araclar/final_tablolar.py` bu tabloları mevcut sonuçlardan derler.

## Kullanılan kütüphaneler

| Kütüphane | Sürüm | Görevi |
|---|---|---|
| pandas | 3.1.1 | Tablo işlemleri |
| numpy | 2.5.5 | Sayısal hesap |
| scikit-learn | 1.9.1 | Model, pipeline, ön işleme, metrikler |
| imbalanced-learn | 0.14.2 | Over/under sampling |
| scipy | 1.18.1 | İstatistik testleri |
| matplotlib | 3.11.2 | Grafikler |
| seaborn | 0.13.2 | Isı haritaları |
| gower | 0.1.2 | Gower uzaklığı |
| wordcloud | 1.9.6 | Tag cloud |
| PyWavelets | 1.8.0 | Haar DWT |
| jupyter | 1.1.1 | Defterler (nbconvert, nbformat dahil) |

## Sızıntıya karşı önlemler

- Çıkış anına ait sütunlar girdi değildir.
- Veriden öğrenen her adım pipeline içinde, yalnızca eğitim (katı) satırlarıyla fit edilir (kontrol: defter 09, bölüm 0b).
- Aynı hayvan hem eğitimde hem testte yoktur.
- Final seçimler `results/stage6c_final_config_locked.json` dosyasına yazıldıktan sonra test değerlendirilmiştir.

## Sınırlılıklar

- Yalnızca eşleşen ziyaretler modeldedir.
- Cins, renk ve ismin giriş anındaki değer olduğu doğrulanamamıştır; bu yüzden isim bilgisi (`has_name`) ana modele alınmamış, yalnızca ek deneyde denenmiştir (+0,031 Macro F1, olası sızıntı).
- CV değerleri seçim katlarında ölçüldüğü için hafif iyimser olabilir; tarafsız karşılaştırma test kümesidir.
- Tek train–test ayrımı vardır ve zamana göre değildir.
- DWT gösterimi yalnızca bir sıkıştırma örneğidir, modele girmez.
