import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Aşama 3 – Verinin Tanınması ve İstatistiksel Analiz

**Kapsam:** Bütün istatistikler **yalnızca eğitim verisinde** hesaplanır. Böylece test verisine bakarak ön işleme kararı vermeyiz.
(Ham veri kalitesi sayımları – eksik, tekrar, gizli eksik – Aşama 0–1'de bütün veride yapıldı.)

Bu aşamada türetilen sayısal özellikler **yalnızca istatistik içindir**; modele girmiyor ve veri değiştirilmiyor.
""")

md("""
## 1. Kütüphaneler ve eğitim verisi
Birleşik veriyi okuyup kayıtlı ayrımdaki **train** satırlarını alıyoruz. İki deneyle aynı ayrımı kullanmak için.

Konu: Data Understanding.
""")
code("""
import sys, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
from ortak import SINIFLAR

PROCESSED, RESULTS, RAW = KOK / "data" / "processed", KOK / "results", KOK / "data" / "raw"
pd.set_option("display.width", 200); pd.set_option("display.max_columns", None)
print("Python:", sys.executable)

def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
egitim_id = ayrim.loc[ayrim.split == "train", "visit_id"]
train = veri[veri.visit_id.isin(egitim_id)].copy()
assert len(train) == len(egitim_id) and train.target.notna().all()
print("Eğitim ziyareti:", len(train), "| benzersiz hayvan:", train.animal_id.nunique())
""")

md("""
## 2. Öznitelik türleri (Attribute Types)
Her sütunun ölçme düzeyini ve modeldeki rolünü yazıyoruz. Türü veriden otomatik çıkarmıyoruz; **anlamına göre biz belirliyoruz**.

| Tür | Anlamı |
|---|---|
| Nominal | Sırasız kategori |
| Binary | İki değerli (simetrik: iki değer eşit önemli; asimetrik: biri daha bilgilendirici) |
| Ordinal | Sıralı, aralıkları eşit olmayabilir |
| Interval | Farklar anlamlı, gerçek sıfır yok |
| Ratio | Gerçek sıfır var, oranlar anlamlı |

Konu: Attribute Types.
""")
code("""
turler = [
 ("visit_id","nominal (kimlik)","teknik"), ("intake_row_id","nominal (kimlik)","teknik"), ("outcome_row_id","nominal (kimlik)","yasak"),
 ("eslesme_yontemi","binary","yasak"), ("sira_belirsiz","binary (asimetrik)","yasak"), ("belirsizlik_nedeni","nominal","yasak"),
 ("animal_id","nominal (kimlik)","yalnızca gruplama"), ("name","nominal","giriş (olası sızıntı)"),
 ("intake_datetime","interval","giriş"), ("intake_monthyear","interval (ay düzeyi; fazlalık)","giriş"),
 ("found_location","nominal (serbest metin)","giriş"), ("intake_type","nominal","giriş"),
 ("intake_condition","nominal","giriş"), ("animal_type","nominal","giriş"),
 ("sex_upon_intake","nominal (cinsiyet + kısırlık bileşik)","giriş"),
 ("age_upon_intake","metin; sayıya çevrilince ratio","giriş"), ("breed","nominal (yüksek kardinalite)","giriş"),
 ("color","nominal (yüksek kardinalite)","giriş"), ("giris_birebir_tekrar","binary (asimetrik)","teknik"),
 ("giris_saati_00","binary (asimetrik)","teknik"), ("outcome_date_of_birth","interval","yasak"),
 ("outcome_name","nominal","yasak"), ("outcome_datetime","interval","yasak"), ("outcome_monthyear","interval","yasak"),
 ("outcome_type","nominal","yasak (hedefin ham hali)"), ("outcome_subtype","nominal","yasak"),
 ("outcome_animal_type","nominal","yasak"), ("outcome_sex","nominal","yasak"), ("outcome_age","metin","yasak"),
 ("outcome_breed","nominal","yasak"), ("outcome_color","nominal","yasak"), ("cikis_birebir_tekrar","binary (asimetrik)","yasak"),
 ("cikis_saat_yok","binary (asimetrik)","yasak"), ("target","nominal (5 sınıf)","HEDEF")]
turler = pd.DataFrame(turler, columns=["sutun","oznitelik_turu","rol"])
assert set(turler.sutun) == set(veri.columns), set(veri.columns) ^ set(turler.sutun)

turetilen = pd.DataFrame([
 ("age_days","ratio (sürekli kabul edilir; kaba ölçülmüş)","giriş anında bilinir"),
 ("intake_hour","interval, döngüsel (23 ile 0 komşu)","giriş anında bilinir"),
 ("intake_month","interval, döngüsel (12 ile 1 komşu)","giriş anında bilinir"),
 ("intake_weekday","ordinal, döngüsel (0=Pazartesi)","giriş anında bilinir"),
 ("visit_number","ratio, kesikli","giriş anında bilinir (yalnızca ÖNCEKİ girişler)"),
 ("total_visits","ratio, kesikli","GELECEĞİ içerir: yalnızca betimleme, modele GİREMEZ")],
 columns=["sutun","oznitelik_turu","rol"])
tum_turler = pd.concat([turler, turetilen], ignore_index=True)
kaydet(tum_turler, "stage3_attribute_types.csv")
print(tum_turler.to_string(index=False))
""")

md("""
### Yorum
- **Bulgu:** Neredeyse bütün ham girişler nominal; cins ve renk çok kategorili. `sex_upon_intake` iki bilgiyi birlikte tutuyor.
- **İşaret ettiği veri problemi:** Karma veri türleri; bileşik özellik.
- **Aşama 6 adımı:** Türe uygun encoding; cinsiyet ve kısırlığı ayırma.
""")

md("""
## 3. Yaşı güne çevirme ve denetimi
`age_upon_intake` metnini (`"2 years"`) güne çeviriyoruz: gün=1, hafta=7, ay=30, yıl=365 (yaklaşık katsayılar).

Desen: isteğe bağlı eksi işareti + tam sayı + birim. Desene uymayan değer **NaN** olur ve sayılır. Negatif değerler burada **düzeltilmez**.

Konu: Data Transformation / Data Auditing.
""")
code("""
KATSAYI = {"day": 1, "week": 7, "month": 30, "year": 365}
parca = train["age_upon_intake"].str.strip().str.extract(r"^(-?\\d+)\\s+(day|week|month|year)s?$")
train["yas_sayi"] = pd.to_numeric(parca[0])
train["yas_birim"] = parca[1]
train["age_days"] = train["yas_sayi"] * train["yas_birim"].map(KATSAYI)

cevrilemeyen = train.loc[train.age_days.isna(), "age_upon_intake"]
denetim = pd.DataFrame([
    ("toplam", len(train)), ("çevrilebilen", int(train.age_days.notna().sum())),
    ("çevrilemeyen", len(cevrilemeyen)), ("negatif", int((train.age_days < 0).sum())),
    ("sıfır", int((train.age_days == 0).sum())), ("benzersiz metin değeri", train.age_upon_intake.nunique()),
    ("benzersiz gün değeri", train.age_days.nunique()), ("20 yıldan büyük", int((train.age_days > 20*365).sum()))],
    columns=["olcu","deger"])
denetim["oran_%"] = np.where(denetim.olcu.str.startswith("benzersiz"), np.nan, (denetim.deger / len(train) * 100).round(3))
print(denetim.to_string(index=False))
kaydet(denetim, "stage3_age_audit.csv")
if len(cevrilemeyen):
    print("Çevrilemeyen değerler:", cevrilemeyen.value_counts(dropna=False).to_dict())
for baslik, maske in [("Negatif", train.age_days < 0), ("Sıfır", train.age_days == 0)]:
    print(f"{baslik} değerlerin metinleri:", train.loc[maske, "age_upon_intake"].value_counts().to_dict())
""")

md("""
### Yorum
- **Bulgu:** 138.006 yaş metninin tamamı güne çevrildi. 6 negatif ve 969 `0 years` değeri var; 12 kayıt 20 yıldan büyük (en büyük 30 yıl).
- **İşaret ettiği veri problemi:** Hatalı veri (negatif). `0 years` yaşın bilinmemesi mi yoksa 1 yaşından küçük mü, veriden anlaşılamıyor. 20 yıl üstü değerler tür bilgisiyle birlikte incelenmeli.
- **Aşama 6 adımı:** Negatifleri eksik say; `0 years` için eksik sayma / olduğu gibi bırakma seçeneklerini karşılaştır; doldurma yöntemlerini yalnızca eğitimde öğren.
""")

md("""
## 4. Yaşta yuvarlama yığılmaları (Heaping)
Yaşın hangi birimle yazıldığını ve hangi değerlerde yığıldığını sayıyoruz. Yaşlar çoğunlukla tahmini ve yuvarlanmış girilir. Bu, sayısal değeri **gürültülü ve kaba** yapar ve ayrıklaştırma kararlarını etkiler.

Konu: Noisy Data.
""")
code("""
birim = train.yas_birim.value_counts()
print(pd.DataFrame({"adet": birim, "oran_%": (birim / len(train) * 100).round(2)}).to_string())
print()
for b in ["day", "week", "month", "year"]:
    s = train.loc[train.yas_birim == b, "yas_sayi"].value_counts().sort_index()
    print(f"--- {b} ---"); print({int(k): int(v) for k, v in s.items()})
print()
sik = train.age_upon_intake.value_counts().head(12)
print("En sık 12 yaş metni:")
print(pd.DataFrame({"adet": sik, "oran_%": (sik / len(train) * 100).round(2)}).to_string())

def say(metin): return int((train.age_upon_intake == metin).sum())
yigilma = pd.DataFrame([(m, say(m)) for m in
    ["10 months","11 months","12 months","1 year","23 months","24 months","2 years","1 month","2 months","3 weeks","4 weeks","5 weeks"]],
    columns=["yas_metni","adet"])
print(); print(yigilma.to_string(index=False))
yil_orani = (train.yas_birim == "year").mean() * 100
bir_iki = train.age_days.isin([365, 730]).mean() * 100
print(f"\\nYalnızca tam yıl olarak yazılan: %{yil_orani:.2f} | tam 1 veya 2 yıl: %{bir_iki:.2f}")
kaydet(train.groupby(["yas_birim","yas_sayi"]).size().rename("adet").reset_index(), "stage3_age_heaping.csv")
""")

md("""
### Yorum
- **Bulgu:** Kayıtların %54,99'u tam yılla yazılmış, %32,45'i tam 1 veya 2 yıl. `12 months`, `23 months`, `24 months` hiç yok; ay birimi 11'de bitiyor. `4 weeks` 5.043 iken `5 weeks` 349; `1 month` 14.518.
- **İşaret ettiği veri problemi:** Yuvarlama yığılması ve karışık çözünürlük (gürültülü veri). Gün cinsinden değer göründüğü kadar hassas değil.
- **Aşama 6 adımı:** Equal-width ve equal-frequency binning, bin ile düzleştirme. Yığılma yüzünden equal-frequency sınırları aynı değere denk gelebilir.
""")

md("""
## 5. Diğer sayısal özellikleri türetme
Giriş saati, ay, haftanın günü ve ziyaret sayılarını üretiyoruz.

İki ziyaret sayısı var:
- `visit_number`: bu giriş dahil, hayvanın **o ana kadarki** giriş sayısı. Ham giriş tablosundaki farklı giriş zamanlarından hesaplanır. Giriş anında bilinir. (Ekim 2013 öncesi ziyaretler görünmez.)
- `total_visits`: eğitimde hayvanın **toplam** eşleşmiş ziyaret sayısı. Gelecekteki ziyaretleri de saydığı için **model girdisi olamaz**; yalnızca betimleme.

Konu: Feature Generation / Data Leakage.
""")
code("""
ham = pd.read_csv(RAW / "intakes.csv", usecols=["Animal ID", "DateTime"])
ham["intake_datetime"] = pd.to_datetime(ham.DateTime, format="%m/%d/%Y %I:%M:%S %p")
sira = (ham.rename(columns={"Animal ID": "animal_id"})[["animal_id", "intake_datetime"]]
        .drop_duplicates().sort_values(["animal_id", "intake_datetime"]))
sira["visit_number"] = sira.groupby("animal_id").cumcount() + 1
train = train.merge(sira, on=["animal_id", "intake_datetime"], how="left", validate="many_to_one")
assert train.visit_number.notna().all()

train["intake_hour"] = train.intake_datetime.dt.hour
train["intake_month"] = train.intake_datetime.dt.month
train["intake_weekday"] = train.intake_datetime.dt.day_of_week
train["total_visits"] = train.groupby("animal_id")["visit_id"].transform("size")
SAYISAL = ["age_days", "intake_hour", "intake_month", "intake_weekday", "visit_number"]
print(train[SAYISAL + ["total_visits"]].head().to_string(index=False))
""")

md("""
## 6. Merkezi eğilim ve yayılım ölçüleri
Her sayısal özellik için istatistikleri hesaplıyoruz.

- **Ağırlıklı ortalama:** her ziyarete `1 / hayvanın toplam ziyaret sayısı` ağırlığı veriyoruz; böylece çok gelen hayvanlar sonucu daha fazla etkilemiyor, **her hayvan eşit** sayılıyor. (Bu ağırlık yalnızca betimleme içindir.)
- **Kırpılmış ortalama:** en küçük %10 ve en büyük %10 atılır.
- **Ortalama mutlak sapma:** `mean(|x − ortalama|)`.
- **Varyans / standart sapma:** örneklem formülü (n−1).
- `age_days_gecerli`: negatif yaşlar hariç (yalnızca karşılaştırma; veri değişmiyor).
- Saat, ay ve gün **döngüsel** olduğu için aritmetik ortalamaları dikkatli yorumlanmalı.

Konu: Statistical Analysis – Central Tendency and Dispersion.
""")
code("""
agirlik = 1 / train["total_visits"]

def ozet(x, w):
    maske = x.notna(); x, w = x[maske].astype(float), w[maske]
    q1, q2, q3 = x.quantile([0.25, 0.5, 0.75])
    mod = x.mode()
    return {"n": len(x), "mean": x.mean(), "weighted_mean": np.average(x, weights=w),
            "trimmed_mean_10%": stats.trim_mean(x, 0.10), "median": q2, "mode": mod.iloc[0],
            "mode_frekansi": int((x == mod.iloc[0]).sum()), "variance": x.var(), "std": x.std(),
            "mean_abs_dev": (x - x.mean()).abs().mean(), "min": x.min(), "Q1": q1, "Q2": q2, "Q3": q3,
            "max": x.max(), "IQR": q3 - q1, "skewness": stats.skew(x, bias=False)}

seriler = {s: train[s] for s in SAYISAL}
seriler["age_days_gecerli"] = train.age_days.where(train.age_days >= 0)
seriler["total_visits"] = train.total_visits
ozet_tablo = pd.DataFrame({ad: ozet(s, agirlik) for ad, s in seriler.items()}).T
kaydet(ozet_tablo.round(4), "stage3_numeric_statistics.csv", index=True)
print(ozet_tablo.T.astype(float).round(3).to_string())
""")

md("""
### Yorum
- **Bulgu:** Yaşta ortalama (706 gün) medyanın (365) yaklaşık iki katı, kırpılmış ortalama 470 gün; çarpıklık 2,44. Ağırlıklı ortalama (677) düz ortalamadan küçük: çok ziyaretli hayvanlar yaş ortalamasını yükseltiyor. Ziyaret numarasının medyanı ve modu 1. Saat, ay ve gün döngüsel olduğundan ortalamaları dikkatli yorumlanmalı.
- **İşaret ettiği veri problemi:** Sağa çarpık dağılım, uç değerlerin ortalamaya etkisi; aynı hayvanın tekrarlayan gözlemleri.
- **Aşama 6 adımı:** Medyan tabanlı doldurmayı ortalama ile karşılaştır; çarpıklığa dayanıklı ölçekleme/dönüşümü değerlendir; gruplu ayrımı koru.
""")

md("""
## 7. Beş sayı özeti ve IQR ile aykırı değer sayımı
Min, Q1, medyan, Q3, max tablosu ve `Q1 − 1,5·IQR` / `Q3 + 1,5·IQR` sınırları dışındaki kayıt sayısı. Karşılaştırma için |z| > 3 sayımı da veriliyor. **Hiçbir kaydı silmiyoruz.**

IQR'a göre "aykırı" olmak **hatalı** olmak demek değildir.

Konu: Five-Number Summary / Outlier Detection.
""")
code("""
satirlar = []
for ad in SAYISAL:
    x = train[ad].dropna().astype(float)
    q1, q3 = x.quantile([0.25, 0.75]); iqr = q3 - q1
    alt, ust = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    z = (x - x.mean()) / x.std()
    iqr_n = int(((x < alt) | (x > ust)).sum()); z_n = int((z.abs() > 3).sum())
    satirlar.append((ad, x.min(), q1, x.median(), q3, x.max(), alt, ust, iqr_n, round(iqr_n/len(x)*100, 2), z_n, round(z_n/len(x)*100, 2)))
bes = pd.DataFrame(satirlar, columns=["ozellik","min","Q1","median","Q3","max","iqr_alt","iqr_ust",
                                      "iqr_aykiri","iqr_%","z3_aykiri","z3_%"])
print(bes.to_string(index=False))
kaydet(bes, "stage3_five_number_outliers.csv")
""")

md("""
### Yorum
- **Bulgu:** Yaşta IQR 17.879 (%12,96), z>3 ise 3.325 (%2,41) kayıt işaretliyor; iki yöntem çok farklı. `visit_number` için IQR = 0 olduğundan 1'den büyük her değer aykırı çıkıyor: bu **yöntemin yapay sonucu**. Saatteki IQR aykırıları gece yarısına yakın / çok erken girişler.
- **İşaret ettiği veri problemi:** Yaşta uç değerler; IQR kuralı çarpık veya yığılmış dağılımlarda çok sayıda kayıt işaretliyor.
- **Aşama 6 adımı:** İşaretlenen kayıtları otomatik silme. Geçersiz (negatif) değerleri düzelt; kırpmanın etkisini ek deneyle ölç. `visit_number` aykırıları temizlenmeyecek.
""")

md("""
## 8. Normal dağılım analizi
Çarpıklık, fazla basıklık (excess kurtosis; normalde 0) ve D'Agostino–Pearson normallik testi.

**Dikkat:** Örneklem çok büyük olduğunda test, küçük sapmalarda bile normalliği reddeder. Bu yüzden p-değerinden çok çarpıklık, basıklık ve Aşama 4'teki Q-Q grafiği yorumlanmalı. Aynı hayvanın birden fazla ziyareti olduğu için gözlemler tam bağımsız da değildir.

Konu: Normal Distribution / Skewness.
""")
code("""
satirlar = []
for ad in SAYISAL:
    x = train[ad].dropna().astype(float)
    k2, p = stats.normaltest(x)
    satirlar.append((ad, stats.skew(x, bias=False), stats.kurtosis(x, bias=False), k2, "<1e-300" if p < 1e-300 else f"{p:.3g}"))
normallik = pd.DataFrame(satirlar, columns=["ozellik","skewness","excess_kurtosis","normaltest_K2","p"])
print(normallik.round(3).to_string(index=False))
kaydet(normallik, "stage3_normality.csv")
""")

md("""
### Yorum
- **Bulgu:** Yaş (çarpıklık 2,44; fazla basıklık 6,64) ve ziyaret numarası (5,84; 56,17) normalden çok uzak. Ay ve gün döngüsel/kesikli olduğundan onlar için normallik beklentisi anlamlı değil. Büyük örneklemde p tek başına yorumlanmadı.
- **İşaret ettiği veri problemi:** Normal olmayan, çarpık dağılımlar; z-score eşiğinin olağan yorumu normale yakın veri varsayar.
- **Aşama 6 adımı:** z-score sonuçlarını dikkatli yorumla; Q-Q grafiği (Aşama 4); min-max, z-score ve decimal scaling karşılaştırması.
""")

md("""
## 9. Kovaryans ve korelasyon matrisleri
Kovaryans, Pearson (doğrusal ilişki) ve Spearman (sıraya dayalı tekdüze ilişki; çarpıklığa daha dayanıklı) matrisleri.

Kovaryansın büyüklüğü **ölçeğe bağlıdır** (yaş gün cinsinden olduğu için büyük sayılar çıkar); ilişkinin gücü için korelasyona bakılır. `total_visits` gelecek bilgisi içerdiğinden matrise alınmadı.

Konu: Covariance / Correlation Analysis.
""")
code("""
kov = train[SAYISAL].cov(); pear = train[SAYISAL].corr("pearson"); spear = train[SAYISAL].corr("spearman")
for ad, m, dosya in [("KOVARYANS", kov, "covariance"), ("PEARSON", pear, "correlation_pearson"), ("SPEARMAN", spear, "correlation_spearman")]:
    print(f"--- {ad} ---"); print(m.round(3).to_string()); print()
    kaydet(m.round(6), f"stage3_{dosya}_matrix.csv", index=True)

def en_guclu(m):
    ust = m.where(np.triu(np.ones(m.shape, dtype=bool), 1)).stack()
    cift = ust.abs().idxmax()
    return cift, ust[cift]
for ad, m in [("Pearson", pear), ("Spearman", spear)]:
    cift, r = en_guclu(m); print(f"En güçlü {ad} ilişkisi: {cift} = {r:.3f}")
olcek = (train[SAYISAL].max() - train[SAYISAL].min())
print("\\nDeğer aralıkları (max - min):"); print(olcek.to_string())
""")

md("""
### Yorum
- **Bulgu:** En güçlü doğrusal ilişki bile zayıf (yaş – ziyaret numarası: Pearson 0,125; Spearman 0,205). Yaşın kovaryansları ölçeği yüzünden büyük görünüyor.
- **İşaret ettiği veri problemi:** Farklı ölçekler. Sayısal özellikler arasında güçlü fazlalık bulgusu yok.
- **Aşama 6 adımı:** Ölçekleme gerekli. Sayısallar zayıf ilişkili olduğundan PCA'nın bunları az bileşende toplaması beklenmez; etkisi ek deneyle ölçülecek.
""")

md("""
## 10. Ki-kare testi ve Cramér's V (kategorik özellik – hedef)

- **Ki-kare:** H0 = "özellik ile hedef bağımsız". Gözlenen sayılar bağımsızlıkta beklenenden ne kadar uzak?
- **Cramér's V:** İlişkinin gücü, 0 (yok) – 1 (tam).
- **Düzeltilmiş V (Bergsma):** Çok kategorili değişkenlerde V'nin yukarı yönlü yanlılığını azaltır.

**Geçerlilik koşulu:** Beklenen frekansı 5'ten küçük hücre oranı yüksekse (yaygın kural: %20'den fazlaysa) ki-kare p-değeri **güvenilir değildir**. Bu oranı her değişken için yazdırıyoruz.

Büyük örneklemde p neredeyse her zaman çok küçüktür; asıl karşılaştırma V ile yapılır. Tekrar gelen hayvanlar bağımsızlık varsayımını da tam sağlamaz.

Saat, ay, gün ve ziyaret numarası burada kategori olarak ele alınıyor.

Konu: Chi-Square Test / Cramér's V.
""")
code("""
def kikare(x, y):
    tablo = pd.crosstab(x, y)
    chi2, p, dof, beklenen = stats.chi2_contingency(tablo, correction=False)
    n = tablo.values.sum(); r, k = tablo.shape
    v = np.sqrt(chi2 / (n * (min(r, k) - 1)))
    phi2 = max(0, chi2 / n - (r - 1) * (k - 1) / (n - 1))
    rd, kd = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    vd = np.sqrt(phi2 / (min(rd, kd) - 1))
    return {"n": int(n), "kategori": r, "chi2": chi2, "dof": dof, "p": "<1e-300" if p < 1e-300 else f"{p:.3g}",
            "cramers_v": v, "cramers_v_duzeltilmis": vd, "beklenen<5_hucre_%": (beklenen < 5).mean() * 100}

KATEGORIK = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color",
             "found_location", "intake_hour", "intake_month", "intake_weekday", "visit_number"]
ki = pd.DataFrame([{"ozellik": s, **kikare(train[s], train.target)} for s in KATEGORIK])
ki["p_guvenilir_mi"] = np.where(ki["beklenen<5_hucre_%"] > 20, "HAYIR", "evet")
ki = ki.sort_values("cramers_v_duzeltilmis", ascending=False)
print(ki.round(4).to_string(index=False))
kaydet(ki, "stage3_chi_square_cramers_v.csv")
""")

md("""
### Yorum
- **Bulgu:** p-değeri koşulu sağlananlarda en güçlü ilişki `intake_type` (V≈0,38), sonra `animal_type` (0,33) ve `sex_upon_intake` (0,31). `found_location`, `breed`, `color`, `intake_condition` ve `visit_number` için beklenen<5 hücre oranı %20'yi aşıyor: **ki-kare p-değerleri güvenilir değil**. Haftanın günü ilişkisi çok zayıf (0,02) ama p yine çok küçük: büyük örneklem etkisi.
- **İşaret ettiği veri problemi:** Seyrek kontenjans tabloları (yüksek kardinalite); zayıf ilişkili özellik adayları.
- **Aşama 6 adımı:** Nadir kategorileri birleştir; chi-square tabanlı seçimi eğitim verisinde uygula. Düşük V tek başına eleme gerekçesi değil.
""")

md("""
## 11. Duyarlılık kontrolü: nadir kategoriler birleştirilirse
Yalnızca **bu test için**, 50'den az görülen kategorileri tek grupta toplayıp breed, color ve found_location ilişkisini yeniden ölçüyoruz. Veri değişmiyor; 50 eşiği keyfi bir analiz seçimidir ve Aşama 6'nın kararı değildir. Yüksek V'nin ne kadarının çok sayıda küçük kategoriden kaynaklandığını görmek.
""")
code("""
satirlar = []
for s in ["breed", "color", "found_location"]:
    sayim = train[s].map(train[s].value_counts())
    gruplu = train[s].where(sayim >= 50, "__NADIR__")
    satirlar.append({"ozellik": s, **kikare(gruplu, train.target),
                     "nadir_gruba_giren_kayit_%": (sayim < 50).mean() * 100})
duyarlilik = pd.DataFrame(satirlar)
print(duyarlilik.round(4).to_string(index=False))
kaydet(duyarlilik, "stage3_chi_square_rare_grouped.csv")
""")

md("""
### Yorum
- **Bulgu:** Nadir değerler gruplanınca `breed` (0,389 → 0,383) ve `color` (0,239 → 0,233) çok az değişiyor; `found_location` ise **0,458 → 0,071** düşüyor (kayıtların %74,6'sı nadir gruba giriyor). Gruplu tablolarda da breed ve found_location için beklenen<5 oranı hâlâ %20'nin biraz üstünde.
- **İşaret ettiği veri problemi:** `found_location` ham V değerinin büyük bölümü **seyreklikten kaynaklanan yapay yükseklik** gibi görünüyor; Bergsma düzeltmesi bunu gidermiyor. (Gruplama bir miktar gerçek bilgiyi de silmiş olabilir.)
- **Aşama 6 adımı:** `found_location` ham haliyle kullanılmayacak; üst düzeye gruplama değerlendirilecek. Sunumda ham V 'en güçlü özellik' diye sunulmamalı.
""")

md("""
## 12. Kategorilere göre sınıf oranları
Ana kategorik özelliklerde her kategorinin hedef dağılımını (satır yüzdesi) gösteriyoruz. Cramér's V ilişkinin gücünü söyler, **yönünü** söylemez. Küçük `n` değerli satırların yüzdeleri güvenilmezdir.
""")
code("""
for s in ["animal_type", "intake_type", "intake_condition", "sex_upon_intake"]:
    oran = (pd.crosstab(train[s], train.target, normalize="index") * 100).reindex(columns=SINIFLAR).round(1)
    oran.insert(0, "n", train[s].value_counts())
    oran = oran.sort_values("n", ascending=False)
    print(f"--- {s} ---"); print(oran.to_string()); print()
    kaydet(oran, f"stage3_target_by_{s}.csv", index=True)
""")

md("""
### Yorum
- **Bulgu:** `Wildlife` girişlerinin %89,7'si Euthanasia/Died. `Unknown` cinsiyetlilerde Euthanasia/Died %50,2, Adoption %2,3. `Public Assist` girişlerinde Return to Owner %62,4. Köpeklerde Return to Owner %25,1, kedilerde %4,6. `Agonal`, `Panleuk` gibi kategorilerde n çok küçük.
- **İşaret ettiği veri problemi:** `Unknown` cinsiyet sonuçla güçlü ilişkili: rastgele eksik gibi görünmüyor. Nadir giriş durumlarında oranlar güvenilmez.
- **Aşama 6 adımı:** `Unknown` değerini doğrudan mod ile doldurmak bilgi kaybettirebilir: doldurma ile ayrı kategori/eksik göstergesini karşılaştır. Nadir durumları birleştirmeyi değerlendir.
""")

md("""
## 13. Yüksek kardinalite: breed, color, found_location
Benzersiz değer sayısı, en sık 20 değerin verideki payı, tek kez geçen değer sayısı ve bu değerlerin kapsadığı kayıt oranı.

Ayrıca yazımdan hangi üst gruplamaların çıkarılabileceğini görmek için `Mix` ve `/` içeren değerleri sayıyoruz.

Konu: High-Dimensional Data / Concept Hierarchy.
""")
code("""
satirlar = []
for s in ["breed", "color", "found_location"]:
    v = train[s].value_counts()
    satirlar.append((s, len(v), v.head(20).sum() / len(train) * 100, int((v == 1).sum()), (v == 1).sum() / len(v) * 100,
                     (v == 1).sum() / len(train) * 100, int((v < 10).sum()), v[v < 10].sum() / len(train) * 100))
    kaydet(v.head(20).rename("adet").rename_axis(s).reset_index(), f"stage3_top20_{s}.csv")
kard = pd.DataFrame(satirlar, columns=["ozellik","benzersiz","top20_pay_%","tek_kez_gecen","tek_kez_deger_%",
                                       "tek_kez_kayit_%","10dan_az_deger","10dan_az_kayit_%"])
print(kard.round(2).to_string(index=False))
kaydet(kard, "stage3_cardinality.csv")
print()
for s in ["breed", "color"]:
    print(f"--- {s}: en sık 20 ---"); print(train[s].value_counts().head(20).to_string()); print()
print("breed 'Mix' ile biten kayıt %:", round(train.breed.str.endswith(" Mix").mean()*100, 2))
print("breed '/' içeren kayıt %     :", round(train.breed.str.contains("/", regex=False).mean()*100, 2))
print("color '/' içeren kayıt %     :", round(train.color.str.contains("/", regex=False).mean()*100, 2))
""")

md("""
### Yorum
- **Bulgu:** breed 2.730 değer (tek kez geçen 1.062), color 624 (155), found_location 59.369 (42.865). En sık 20 cins verinin %66,3'ü. Kayıtların %60,6'sında cins `Mix` ile bitiyor; renklerin %52,9'u `/` içeriyor.
- **İşaret ettiği veri problemi:** Yüksek boyut ve seyrek kategoriler.
- **Aşama 6 adımı:** Concept hierarchy; `is_mix`, ana cins, ana renk, renk sayısı özellikleri; nadir kategori gruplama.
""")

md("""
## 14. Girdiler arası ilişki (fazlalık analizi)
Kategorik girdi çiftleri arasında düzeltilmiş Cramér's V. İki girdi neredeyse aynı bilgiyi taşıyorsa biri **fazlalık (redundant)** olabilir.
Ayrıca her cinsin tek bir hayvan türüne ait olup olmadığını sayıyoruz: öyleyse `animal_type`, `breed`'den çıkarılabilir.

Konu: Redundant Features.
""")
code("""
girdiler = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color"]
iliski = pd.DataFrame(1.0, index=girdiler, columns=girdiler)
for i, a in enumerate(girdiler):
    for b in girdiler[i+1:]:
        iliski.loc[a, b] = iliski.loc[b, a] = kikare(train[a], train[b])["cramers_v_duzeltilmis"]
print(iliski.round(3).to_string())
kaydet(iliski.round(6), "stage3_input_association_cramers_v.csv", index=True)

tur_sayisi = train.groupby("breed")["animal_type"].nunique()
cok_turlu = tur_sayisi[tur_sayisi > 1]
print()
print("Birden fazla hayvan türüyle görülen cins:", len(cok_turlu), "/", len(tur_sayisi),
      "| bu cinslerdeki kayıt:", int(train.breed.isin(cok_turlu.index).sum()))
if len(cok_turlu):
    print(train[train.breed.isin(cok_turlu.index)].groupby(["breed","animal_type"]).size().head(20).to_string())
""")

md("""
### Yorum
- **Bulgu:** `animal_type`–`breed` düzeltilmiş V = 0,990. 2.730 cinsin yalnızca 4'ü (61 kayıt) birden fazla türle görülüyor (ör. Himalayan, Rex, Polish).
- **İşaret ettiği veri problemi:** `animal_type` bilgisi neredeyse tamamen `breed` içinde: fazlalık adayı.
- **Aşama 6 adımı:** Cinsler gruplanınca bu ilişki kaybolabilir; `animal_type` baştan atılmayacak, gruplamadan sonra yeniden değerlendirilecek.
""")

md("""
## 15. Bulgular → veri problemi → Aşama 6 çözümü
Her bulguyu işaret ettiği veri problemine ve **planlanan** ön işleme adımına bağlıyoruz. Sayılar yukarıdaki hesaplardan otomatik yazılır.

Bunlar plandır; işe yarayıp yaramadığı Aşama 6'da eğitim verisi içindeki doğrulamayla ölçülecek.
""")
code("""
o = ozet_tablo
K = kard.set_index("ozellik"); V = ki.set_index("ozellik")
sinif = train.target.value_counts()
unk_sex = (train.sex_upon_intake == "Unknown").mean() * 100
bulgular = [
 ("Yaş metin olarak tutuluyor", f"{train.age_upon_intake.nunique()} farklı metin; 4 farklı birim",
  "Uygun olmayan veri tipi / farklı birimler", "Güne çevirme (birim dönüştürme)"),
 ("Geçersiz yaşlar", f"negatif: {(train.age_days<0).sum()}, sıfır: {(train.age_days==0).sum()}, çevrilemeyen: {train.age_days.isna().sum()}",
  "Hatalı / belirsiz veri girişi", "Negatifleri eksik say; sıfırın anlamını değerlendir; doldurma yöntemlerini karşılaştır"),
 ("Yaşta yığılma", f"%{(train.yas_birim=='year').mean()*100:.1f} tam yıl olarak yazılmış; tam 1 veya 2 yıl %{train.age_days.isin([365,730]).mean()*100:.1f}",
  "Gürültülü / kaba ölçülmüş veri", "Binning (equal-width / equal-frequency) ve düzleştirmeyi karşılaştır"),
 ("Yaş sağa çarpık", f"mean {o.loc['age_days','mean']:.0f} gün, median {o.loc['age_days','median']:.0f} gün, skew {o.loc['age_days','skewness']:.2f}",
  "Çarpık dağılım ve uç değerler", "IQR/z-score ile incele; dönüşüm ve ölçeklemeyi karşılaştır"),
 ("Yaşta IQR aykırıları", f"{int(bes.set_index('ozellik').loc['age_days','iqr_aykiri'])} kayıt (%{bes.set_index('ozellik').loc['age_days','iqr_%']})",
  "Aykırı değer (yaşlı hayvanlar gerçek olabilir)", "Silmeden önce geçerliliğini değerlendir"),
 ("Sayısal ölçekler farklı", "; ".join(f"{s}: {train[s].min():.0f}–{train[s].max():.0f}" for s in SAYISAL),
  "Farklı ölçekler", "Min-max, z-score, decimal scaling karşılaştırması"),
 ("Saat/ay/gün döngüsel", "uç değerler gerçekte komşu",
  "Gösterim sorunu: sayısal uzaklık yanıltıcı", "Kategorik gruplama veya sin/cos dönüşümünü değerlendir"),
 ("Sayısallar arası korelasyon", f"en büyük |Pearson| = {abs(en_guclu(pear)[1]):.3f}",
  "Güçlü doğrusal fazlalık bulgusu yok (ilişkiler zayıf)", "PCA'yı ek deney olarak ölç; kazanç beklentisini sınırlı tut"),
 ("Cins yüksek kardinalite", f"{int(K.loc['breed','benzersiz'])} değer; top20 %{K.loc['breed','top20_pay_%']:.1f}; tek kez {int(K.loc['breed','tek_kez_gecen'])}",
  "Yüksek boyut / seyrek kategoriler", "Concept hierarchy, nadir kategori gruplama, özellik seçimi"),
 ("Renk yüksek kardinalite", f"{int(K.loc['color','benzersiz'])} değer; top20 %{K.loc['color','top20_pay_%']:.1f}; tek kez {int(K.loc['color','tek_kez_gecen'])}",
  "Yüksek boyut / seyrek kategoriler", "Ana renk, renk sayısı, concept hierarchy"),
 ("Adres serbest metin", f"{int(K.loc['found_location','benzersiz'])} değer; tek kez {int(K.loc['found_location','tek_kez_gecen'])}",
  "Yüksek kardinalite (yazım tutarsızlığı ayrıca incelenmeli)", "Yazım standardizasyonu ve şehir düzeyine gruplama"),
 ("Bilinmeyen cinsiyet", f"%{unk_sex:.2f} 'Unknown'",
  "Gizli eksik değer", "Eksik gösterge / mod / tahmin tabanlı doldurmayı karşılaştır; 'Unknown' bilgi taşıyor olabilir"),
 ("Bileşik cinsiyet sütunu", "cinsiyet ve kısırlık durumu tek metinde",
  "Birden fazla bilgi tek özellikte", "İki ayrı özelliğe böl (feature construction)"),
 ("animal_type ile breed ilişkisi", f"düzeltilmiş V = {iliski.loc['animal_type','breed']:.3f}; birden fazla türle görülen cins: {len(cok_turlu)}",
  "Fazlalık oluşturan özellik adayı", "Redundancy analizi ve özellik seçimi"),
 ("Hedefle ilişki sıralaması", "; ".join(f"{r.ozellik}: {r.cramers_v_duzeltilmis:.2f}" for r in ki.itertuples() if r.ozellik != "found_location") + " (found_location ayrı satırda)",
  "Zayıf ilişkili özellikler olabilir (ilişkisiz demek değil)", "Chi-square tabanlı seçim, forward/backward selection"),
 ("found_location ham V değeri yanıltıcı", f"ham düzeltilmiş V {V.loc['found_location','cramers_v_duzeltilmis']:.2f} -> nadirler gruplanınca {duyarlilik.set_index('ozellik').loc['found_location','cramers_v_duzeltilmis']:.2f}",
  "Büyük ölçüde seyreklikten kaynaklanan yüksek ilişki", "Ham haliyle kullanma; üst düzeye gruplamayı değerlendir"),
 ("visit_number IQR aykırıları yapay", f"IQR = {o.loc['visit_number','IQR']:.0f}; işaretlenen {int(bes.set_index('ozellik').loc['visit_number','iqr_aykiri'])} kayıt",
  "Yöntemin yığılmış veride yanıltıcı işaretlemesi (tekrar ziyaretler)", "Aykırı olarak temizleme"),
 ("Sınıf dengesizliği (train)", f"{sinif.idxmax()} {sinif.max()} / {sinif.idxmin()} {sinif.min()} = {sinif.max()/sinif.min():.1f} kat",
  "Imbalanced data", "class_weight='balanced' ek deneyi; ana metrik Macro F1 ve Balanced Accuracy"),
]
bulgular = pd.DataFrame(bulgular, columns=["bulgu","kanit","veri_problemi","asama6_adimi"])
kaydet(bulgular, "stage3_findings_problems_solutions.csv")
for r in bulgular.itertuples():
    print(f"• {r.bulgu}\\n    kanıt  : {r.kanit}\\n    problem: {r.veri_problemi}\\n    Aşama 6: {r.asama6_adimi}")
""")

md("""
## 16. Sayısal özellikler – tek özet tablo
5 sayısal özelliğin bütün ölçülerini tek tabloda topluyoruz (eğitim verisi).

**Ağırlıklı ortalamada ağırlık:** her ziyaret için `w = 1 / (o hayvanın eğitimdeki toplam ziyaret sayısı)`. Düz ortalamada 14 kez gelen bir hayvan, bir kez gelen hayvandan 14 kat fazla etkili olur. Bu ağırlıkla **her hayvanın toplam ağırlığı 1** olur; yani sonuç "ortalama ziyaret" yerine "ortalama hayvan"ı anlatır.
Toplam ziyaret sayısı gelecek bilgisi içerdiği için bu ağırlık **yalnızca betimlemede** kullanılır, modelde kullanılmaz.

`age_days` ham dönüşüm değeridir (6 negatif dahil).

Konu: Mean, Weighted Mean, Trimmed Mean, Dispersion, Five-Number Summary, Skewness.
""")
code("""
SUTUNLAR = ["mean", "weighted_mean", "trimmed_mean_10%", "median", "mode", "variance", "std", "mean_abs_dev",
            "min", "Q1", "Q2", "Q3", "max", "IQR", "skewness"]
toplu = ozet_tablo.loc[SAYISAL, ["n"] + SUTUNLAR].astype(float).rename(columns={"Q2": "Q2_medyan"})
toplu["five_number_summary (min | Q1 | medyan | Q3 | max)"] = [
    " | ".join(f"{toplu.loc[s, k]:g}" for k in ["min", "Q1", "median", "Q3", "max"]) for s in toplu.index]
toplu["weighted_mean_agirligi"] = "1 / hayvanın eğitimdeki toplam ziyaret sayısı (her hayvan eşit ağırlıkta)"
kaydet(toplu.round(4).rename_axis("ozellik"), "stage3_numeric_summary.csv", index=True)
print(toplu.drop(columns="weighted_mean_agirligi").T.to_string())
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı")
