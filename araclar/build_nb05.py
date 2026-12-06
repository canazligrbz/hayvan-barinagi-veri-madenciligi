import sys, json, os
import nbformat as nbf

# yorumlar grafikler görüldükten sonra ayrı bir dosyadan eklenir
yorum_yolu = sys.argv[2] if len(sys.argv) > 2 else None
YORUM = json.load(open(yorum_yolu, encoding="utf-8")) if yorum_yolu and os.path.exists(yorum_yolu) else {}

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
def yorum(anahtar):
    if anahtar in YORUM:
        md(YORUM[anahtar])

md("""
# Aşama 4 – Veri Görselleştirme

- **Dağılım ve ilişki grafikleri yalnızca eğitim verisiyle** (138.006 ziyaret) çizilir.
- **Eksik değer ve veri kalitesi grafikleri bütün ham veriyle** çizilir.
- Çizim fonksiyonları `src/grafikler.py` içinde; Deney II'de "öncesi/sonrası" için yeniden kullanılacak.
- Bu aşamada veri değiştirilmez. Titreşim (jitter), 0–1 ölçekleme ve logaritma **yalnızca çizim içindir**.
""")

md("""
## 0. Hazırlık
Eğitim verisini kayıtlı ayrımdan alıp sayısal özellikleri `src/ozellikler.py` ile türetiyoruz.

**Kontrol:** Türetilen değerlerin ortalama ve medyanı Aşama 3 özet tablosuyla aynı mı?
""")
code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
import grafikler as g
from ortak import SINIFLAR, RANDOM_STATE
from ozellikler import sayisal_ozellikler_ekle, cramers_v_matrisi, yas_gune_cevir

RAW, PROCESSED, RESULTS, FIGURES = KOK/"data"/"raw", KOK/"data"/"processed", KOK/"results", KOK/"figures"
F = lambda ad: FIGURES / f"stage4_{ad}.png"
print("Python:", sys.executable)

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
train = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == "train", "visit_id"])]
train = sayisal_ozellikler_ekle(train, RAW / "intakes.csv")
SAYISAL = ["age_days", "intake_hour", "intake_month", "intake_weekday", "visit_number"]

ozet = pd.read_csv(RESULTS / "stage3_numeric_summary.csv").set_index("ozellik")
assert np.allclose(train[SAYISAL].mean(), ozet.loc[SAYISAL, "mean"], atol=1e-3)
assert np.allclose(train[SAYISAL].median(), ozet.loc[SAYISAL, "median"])
print("Eğitim:", len(train), "ziyaret. Aşama 3 ile tutarlı.")
""")

md("""
---
# A. Temel Grafikler
## A1. Hedef sınıf dağılımı (Bar Chart)
Konu: Bar Chart / Imbalanced Data.
""")
code("""g.sinif_dagilimi(train["target"], "Hedef sınıf dağılımı (eğitim)", F("01_target_distribution"))""")
yorum("A1")

md("""
## A2. Yaş histogramı
Solda ham gün değeri, sağda `log10(1 + gün)`. Logaritmada negatif değer tanımsız olacağı için 6 negatif yaş yalnızca log panelinde çıkarılır.

Konu: Histogram / Skewness.
""")
code("""
yas = train["age_days"]
yas_log = np.log10(1 + yas[yas >= 0])
print("Log panelinde çıkarılan negatif yaş:", int((yas < 0).sum()))
paneller = [(yas, "Ham yaş", "age_days (gün)"), (yas_log, "Log dönüşümlü yaş", "log10(1 + age_days)")]
g.histogramlar(paneller, "Giriş yaşı dağılımı (eğitim)", F("02_age_histogram"))
""")
yorum("A2")

md("""
## A3. Yaş kutu grafiği (Boxplot)
Konu: Boxplot / Five-Number Summary / Outliers.
""")
code("""g.kutu_grafikleri(paneller, "Giriş yaşı – boxplot (eğitim)", F("03_age_boxplot"))""")
yorum("A3")

md("""
## A4. Yaş quantile plot
Değerler küçükten büyüğe sıralanıp `f = (i − 0,5) / n` karşısında çizilir.

Konu: Quantile Plot.
""")
code("""g.quantile_grafikleri(paneller, "Giriş yaşı – quantile plot (eğitim)", F("04_age_quantile_plot"))""")
yorum("A4")

md("""
## A5. Yaş Q-Q plot (normal dağılıma karşı)
Konu: Q-Q Plot / Normal Distribution.
""")
code("""g.qq_grafikleri(paneller, "Giriş yaşı – normal dağılıma karşı Q-Q plot (eğitim)", F("05_age_qq_plot"))""")
yorum("A5")

md("""
## A6. Scatter plot
Yaşa karşı giriş saati ve ziyaret numarası. 138 bin nokta üst üste bineceği için sınıf oranlarını koruyan örneklem kullanıyoruz.

Konu: Scatter Plot.
""")
code("""g.sacilim(train, [("age_days", "intake_hour"), ("age_days", "visit_number")], "target", "Saçılım grafikleri", F("06_scatter"))""")
yorum("A6")

md("""
## A7. Scatter plot matrix
Konu: Scatter Plot Matrix.
""")
code("""g.sacilim_matrisi(train, SAYISAL, "target", "Sayısal özellikler – scatter plot matrix", F("07_scatter_matrix"))""")
yorum("A7")

md("""
## A8. Isı haritaları: kategorik ilişki ve sayısal korelasyon
6 kategorik girdi ve hedef için düzeltilmiş Cramér's V; sayısallar için Pearson ve Spearman.
`found_location` Aşama 3'teki seyreklik tuzağı nedeniyle matrise alınmadı.

Konu: Heatmap / Correlation Matrix / Redundancy.
""")
code("""
V = cramers_v_matrisi(train, ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color", "target"])
g.isi_haritalari([(V, "Düzeltilmiş Cramér's V (0–1)")], "Kategorik değişkenler arası ilişki (eğitim)", F("08_cramers_v_heatmap"))
""")
yorum("A8a")
code("""
g.isi_haritalari([(train[SAYISAL].corr("pearson"), "Pearson"), (train[SAYISAL].corr("spearman"), "Spearman")],
                 "Sayısal korelasyon matrisleri (eğitim)", F("09_numeric_correlation_heatmap"), vmin=-1, vmax=1, cmap="RdBu_r")
""")
yorum("A8b")

md("""
## A9. Eksik ve gizli eksik değerler (BÜTÜN ham veri)
Gerçek boş hücre, `NULL`, `Unknown` ve yaş sütunlarında `0 years` oranları.

- `0 years` bir **gizli eksik adayıdır**; eksik olduğu kanıtlanmış değildir.
- İsimdeki `Nan` gerçek bir ad olabileceğinden sayılmıyor. Daha uzun metin içinde geçen "unknown" da sayılmıyor.

Konu: Missing Values Visualization.
""")
code("""
TURLER = ["gerçek boş", "NULL", "Unknown", "0 years"]

def eksik_tablosu(dosya):
    ham = pd.read_csv(RAW / dosya, dtype=str, keep_default_na=False)
    satirlar = {}
    for s in ham.columns:
        t = ham[s].str.strip()
        oran = {"gerçek boş": (t == "").mean(), "NULL": (t == "NULL").mean(), "Unknown": (t == "Unknown").mean(),
                "0 years": (t == "0 years").mean() if s.startswith("Age") else 0.0}
        if sum(oran.values()) > 0:
            satirlar[s] = {k: v * 100 for k, v in oran.items()}
    adet = {s: {k: int(round(v / 100 * len(ham))) for k, v in d.items()} for s, d in satirlar.items()}
    return pd.DataFrame(satirlar).T[TURLER], pd.DataFrame(adet).T[TURLER], ham

e_in, a_in, ham_in = eksik_tablosu("intakes.csv")
e_out, a_out, ham_out = eksik_tablosu("outcomes.csv")
print("Intakes (adet)"); print(a_in.to_string()); print("\\nOutcomes (adet)"); print(a_out.to_string())
pd.concat({"Intakes": a_in, "Outcomes": a_out}, names=["tablo", "sutun"]).to_csv(RESULTS / "stage4_missing_counts.csv", encoding="utf-8-sig")
g.eksik_deger_grafigi([(e_in, "Intakes"), (e_out, "Outcomes")], "Eksik ve gizli eksik değer adayları (bütün ham veri)", F("10_missing_values"))
""")
yorum("A9")

md("""
## A10. Veri kalitesi sorunları (BÜTÜN veri)
Aşama 0–1'de bulunan sorunları tek grafikte gösteriyoruz. Sayılar yeniden koddan hesaplanıyor.

Büyüklükler çok farklı olduğu için eksen **logaritmik**.
""")
code("""
ozet1 = pd.read_csv(RESULTS / "stage1_summary.csv").set_index("olcu")["deger"]
um_out = pd.read_csv(RESULTS / "stage1_unmatched_outcomes.csv")
dogum = pd.to_datetime(ham_out["Date of Birth"]); cikis = pd.to_datetime(ham_out["DateTime"].str[:19]).dt.normalize()
yas_ham = yas_gune_cevir(ham_in["Age upon Intake"].replace("", np.nan))
kalite = pd.Series({
    "Birebir fazla kopya – girişler": ham_in.duplicated().sum(),
    "Birebir fazla kopya – çıkışlar": ham_out.duplicated().sum(),
    "Eşleşmeyen giriş": ozet1["eşleşmeyen giriş"],
    "Giriş kaydı hiç olmayan çıkış": (um_out.neden == "hayvanın hiç giriş kaydı yok").sum(),
    "İlk girişinden önce görünen çıkış": (um_out.neden == "ilk girişinden önce görünen çıkış").sum(),
    "Saati 00:00 olan çıkış": (pd.to_datetime(ham_out["DateTime"].str[:19]).dt.strftime("%H:%M:%S") == "00:00:00").sum(),
    "Sırası belirsiz ziyaret": ozet1["sırası belirsiz ziyaret"],
    "Doğum tarihi > çıkış tarihi": (dogum > cikis).sum(),
    "Negatif giriş yaşı": (yas_ham < 0).sum(),
    "'0 years' giriş yaşı": (ham_in["Age upon Intake"] == "0 years").sum(),
})
print(kalite.to_string())
kalite.rename("adet").rename_axis("sorun").to_csv(RESULTS / "stage4_quality_issue_counts.csv", encoding="utf-8-sig")
g.adet_cubuklari(kalite, "Veri kalitesi sorunları (bütün veri)", F("11_data_quality_issues"))
""")
yorum("A10")

md("""
## A11. Giriş tipine ve hayvan türüne göre sonuç (yığılmış bar chart)
Her satır %100; kategori yanında `n` yazıyor. Küçük `n` satırları dikkatli yorumlanmalı.

Konu: Stacked Bar Chart / Özellik–hedef ilişkisi.
""")
code("""g.yigilmis_sonuc(train, "intake_type", "target", "Giriş tipine göre sonuç dağılımı (eğitim)", F("12_outcome_by_intake_type"))""")
yorum("A11a")
code("""g.yigilmis_sonuc(train, "animal_type", "target", "Hayvan türüne göre sonuç dağılımı (eğitim)", F("13_outcome_by_animal_type"))""")
yorum("A11b")

md("""
---
# B. İleri Düzey Grafikler
## B1. Parallel Coordinates
Her dikey eksen bir sayısal özellik, her çizgi bir ziyaret, renk sonuç sınıfı.
Solda her sınıftan **eşit sayıda** örnek (nadir sınıf görünsün diye); sağda sınıf ortalamaları. Birden çok sayısal boyutu aynı anda gösterir.

Konu: Geometric Projection Visualization – Parallel Coordinates.
""")
code("""g.paralel_koordinat(train, SAYISAL, "target", "Parallel coordinates – sayısal özellikler (eğitim)", F("14_parallel_coordinates"))
print(train.groupby("target")[SAYISAL].mean().reindex(SINIFLAR).round(3).to_string())""")
yorum("B1")

md("""
## B2. Tree-map: animal_type → intake_type → outcome
Alan ziyaret sayısıyla orantılı. Dış siyah çerçeve hayvan türü, beyaz çerçeve giriş tipi, renkli dilimler sonuç.
Yöntem: *slice-and-dice* (dikdörtgeni uzun kenarı boyunca orantılı bölme). Veri doğal bir hiyerarşi oluşturuyor.

Konu: Hierarchical Visualization – Tree-Map.
""")
code("""g.treemap(train, "animal_type", "intake_type", "target", "Tree-map: hayvan türü → giriş tipi → sonuç (eğitim)", F("15_treemap"))
agac = train.groupby(["animal_type", "intake_type", "target"]).size().rename("ziyaret").reset_index()
agac.to_csv(RESULTS / "stage4_treemap_counts.csv", index=False, encoding="utf-8-sig")""")
yorum("B2")

md("""
## B3. Tag Cloud – cins ve renk
Yazı büyüklüğü sıklıkla ilişkili; en sık 80 değer. Konum ve renk **anlam taşımaz**.
Her cins/renk metni bölünmeden tek etiket olarak kullanılır. Çok kategorili iki sütunda baskın değerleri hızlıca gösterir. Kesin karşılaştırma için Aşama 3'teki sıklık tabloları kullanılmalıdır.

Konu: Tag Cloud.
""")
code("""g.kelime_bulutlari([(train["breed"].value_counts(), "Cins (breed)"), (train["color"].value_counts(), "Renk (color)")],
                   "Tag cloud (eğitim, en sık 80 değer)", F("16_tag_cloud"))""")
yorum("B3")

md("""
## B4. Pixel-Oriented Visualization
Her pencere bir özellik, her piksel bir ziyaret. Ziyaretler **yaşa göre** küçükten büyüğe, satır satır (soldan sağa, yukarıdan aşağı) dizilir. Bütün pencerelerde aynı konum aynı ziyarettir.

- Yaş renk ölçeği logaritmik (negatif ve 0 değerleri yalnızca renkte 1 olarak gösterilir).
- Ziyaret numarasında 4 ve üzeri aynı renk. 138 bin kaydın tamamını, hiçbirini örneklemeden gösterebilir; yaşla birlikte değişen desenler aranır.

Konu: Pixel-Oriented Visualization.
""")
code("""
cinsiyet_renk = {"Intact Male": "#56B4E9", "Intact Female": "#F0E442", "Neutered Male": "#0072B2", "Spayed Female": "#E69F00", "Unknown": "#000000"}
tur_renk = {"Dog": "#0072B2", "Cat": "#E69F00", "Other": "#D55E00", "Bird": "#009E73", "Livestock": "#CC79A7"}
g.piksel_gorsellestirme(train.fillna({"sex_upon_intake": "Unknown"}), "age_days",
    [("age_days", "age_days (sıralama özelliği)", None), ("intake_hour", "intake_hour", 23), ("visit_number", "visit_number (üst sınır 4)", 4)],
    [("target", "Sonuç sınıfı", g.SINIF_RENKLERI), ("animal_type", "Hayvan türü", tur_renk), ("sex_upon_intake", "Cinsiyet", cinsiyet_renk)],
    "Pixel-oriented: ziyaretler yaşa göre sıralı (eğitim)", F("17_pixel_oriented"))
# desenin sayısal karşılığı: yaşa göre sıralı verinin 10 eşit diliminde sınıf oranları
d = train.sort_values(["age_days", "visit_id"]).reset_index(drop=True)
d["dilim"] = np.arange(len(d)) * 10 // len(d) + 1
dil = (pd.crosstab(d.dilim, d.target, normalize="index") * 100).reindex(columns=SINIFLAR).round(1)
dil.insert(0, "yas_max_gun", d.groupby("dilim").age_days.max()); dil.insert(0, "yas_min_gun", d.groupby("dilim").age_days.min())
print(dil.to_string()); dil.to_csv(RESULTS / "stage4_age_decile_outcomes.csv", encoding="utf-8-sig")
""")
yorum("B4")

md("""
## B5. Chernoff Faces – sınıf profilleri
Her sonuç sınıfının **ortalama profili** için bir yüz. Her yüz parçası bir özelliğe bağlı.
Her özellik 5 sınıf arasında min–max ile 0–1'e çekilir: en düşük sınıfta en küçük, en yükseğinde en büyük parça. Bu **küçük farkları da büyük gösterir**; bu yüzden gerçek değerler tabloda veriliyor.

Saat, ay ve gün döngüsel olduğu için yüzlere konmadı. Az sayıda nesneyi (5 sınıf) birçok özellikle birlikte karşılaştırmak için uygundur.

Konu: Icon-Based Visualization – Chernoff Faces.
""")
code("""
profil = pd.DataFrame({
    "yas_ort": train.groupby("target").age_days.mean(),
    "ziyaret_no_ort": train.groupby("target").visit_number.mean(),
    "kopek_%": train.animal_type.eq("Dog").groupby(train.target).mean() * 100,
    "stray_%": train.intake_type.eq("Stray").groupby(train.target).mean() * 100,
    "normal_durum_%": train.intake_condition.eq("Normal").groupby(train.target).mean() * 100,
    "unknown_cinsiyet_%": train.sex_upon_intake.eq("Unknown").groupby(train.target).mean() * 100,
    "kisir_%": train.sex_upon_intake.isin(["Neutered Male", "Spayed Female"]).groupby(train.target).mean() * 100,
}).reindex(SINIFLAR)
print(profil.round(2).to_string()); profil.to_csv(RESULTS / "stage4_class_profiles.csv", encoding="utf-8-sig")
esleme = {
    "yuz_genisligi": ("yas_ort", "Yüz genişliği: ortalama yaş"),
    "kulak_boyu": ("ziyaret_no_ort", "Kulak boyu: ortalama ziyaret numarası"),
    "goz_boyu": ("kopek_%", "Göz büyüklüğü: köpek oranı"),
    "agiz_genisligi": ("stray_%", "Ağız genişliği: sokaktan gelen (Stray) oranı"),
    "gulumseme": ("normal_durum_%", "Ağız eğrisi (gülme): 'Normal' durum oranı"),
    "kas_egimi": ("unknown_cinsiyet_%", "Kaş eğimi: 'Unknown' cinsiyet oranı"),
    "burun_boyu": ("kisir_%", "Burun uzunluğu: kısırlaştırılmış oranı"),
}
g.chernoff_yuzleri(profil, esleme, "Chernoff yüzleri: sonuç sınıflarının ortalama profili (eğitim)", F("18_chernoff_faces"))
""")
yorum("B5")
yorum("SON")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı; yorum sayısı:", len(YORUM))
