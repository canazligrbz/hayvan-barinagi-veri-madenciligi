import sys, json, os
import nbformat as nbf

yorum_yolu = sys.argv[2] if len(sys.argv) > 2 else None
YORUM = json.load(open(yorum_yolu, encoding="utf-8")) if yorum_yolu and os.path.exists(yorum_yolu) else {}

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))
def yorum(a):
    if a in YORUM:
        md(YORUM[a])

md("""
# Aşama 6A – Temizleme, Özellik Üretimi, Kavram Hiyerarşisi

## Seçim protokolü
- **Yalnızca eğitim verisi** (138.006 ziyaret). **Test verisi bu defterde hiç kullanılmaz.**
- `animal_id`'ye göre gruplu **5 katlı StratifiedGroupKFold** (`random_state=42`). Bütün seçenekler **aynı katları** kullanır.
- Veriden öğrenen her işlem (nadir kategori listesi, doldurma değeri, sınırlama eşiği, encoder, ölçekleyici) Pipeline içinde, yalnızca o katın eğitim kısmından öğrenilir.
- Model parametreleri Deney I ile **aynı**.
- Ana ölçüt **Macro F1**, yanında Balanced Accuracy; CV ortalaması ± standart sapma.

## Karar kuralı (sonuçlar görülmeden önce yazıldı)
1. `fark = aday ortalaması − mevcut ortalama` (Macro F1). `|fark| ≤ max(std_mevcut, std_aday)` ise **"fark yok"**.
2. "Fark yok" durumunda önceden belirlenen tercih:

| Karar | "Fark yok" ise | Gerekçe |
|---|---|---|
| Belirsiz 483 ziyaret | Çıkarma | Gereksiz veri silme |
| Ana cins: alfabetik / özgün sıra | Alfabetik | İstenen tanım |
| Cinsiyet Unknown | Ayrı kategori | Bilgiyi yok etme |
| `0 years` | "1 yaşından küçük" | Kayıtlı değeri atma |
| Yaş doldurma | Medyan | Çarpıklığa dayanıklı ve basit |
| Yaş aykırıları | Olduğu gibi | Gereksiz değiştirme |
| Zaman gösterimi | sin/cos | Döngüselliği az sütunla korur |
| İstenen yeni özellikler (şehir, zaman, ziyaret no, renk sayısı...) | Tut | Eleme 6C'deki özellik seçiminin işi |
| Fazlalık adayı | Çıkar | Aynı bilgiyi taşıyan sütun gereksiz |

3. **Hata düzeltmeleri** (geçersiz yaş, metin standartlaştırma) ve istenen **kavram hiyerarşisi** CV sonucundan bağımsız uygulanır; CV yalnızca etkisini raporlar.

## Geçici ölçekleme
Normalizasyon karşılaştırması 6B'nin konusu. 6A boyunca bütün sürekli sayısallara **sabit z-score** uygulanır (ölçeksiz yaş, optimizasyonu ve L2 cezasını bozup karşılaştırmaları karıştırırdı). 6B bu seçimi yeniden sınayacak.

**Not:** Adımlar sırayla ve açgözlü (greedy) ilerler: her adım önceki kararların üzerine kurulur. Farklı sıra farklı sonuç verebilir.
""")

md("""
## 0. Hazırlık
Eğitim satırlarını alıyor, veriden öğrenmeyen kuralları (`temel_ozellikler`) uyguluyor ve 5 katı oluşturuyoruz.

`visit_number` yalnızca **o ana kadarki** girişlerden hesaplanır.

Konu: Cross-Validation / Data Leakage önleme.
""")
code("""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
import grafikler as g
from ortak import SINIFLAR, MODEL_PARAMETRELERI
from ozellikler import ziyaret_numarasi_ekle, cramers_v_matrisi, cramers_v_duzeltilmis
from onisleme import temel_ozellikler, Hazirlayici, pipeline_kur, NADIR_ESIK, YAS_UST_SINIR_GUN
from degerlendirme import katlari_olustur, cv_degerlendir, ozetle
from sklearn.base import clone

RAW, PROCESSED, RESULTS, FIGURES = KOK/"data"/"raw", KOK/"data"/"processed", KOK/"results", KOK/"figures"
pd.set_option("display.width", 230); pd.set_option("display.max_columns", None)
print("Python:", sys.executable)
print("Model parametreleri:", MODEL_PARAMETRELERI)

def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
egitim = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == "train", "visit_id"])].reset_index(drop=True)
del veri      # test satırları bu defterde kullanılmasın
egitim = ziyaret_numarasi_ekle(egitim, RAW / "intakes.csv")

X = temel_ozellikler(egitim)
# Deney I'in ham sütunları (karşılaştırma referansı için)
y = egitim["target"]
gruplar = egitim["animal_id"]
belirsiz = egitim["sira_belirsiz"].to_numpy(bool)
katlar = katlari_olustur(X, y, gruplar)
print("Eğitim:", len(X), "| hayvan:", gruplar.nunique(), "| belirsiz ziyaret:", belirsiz.sum())
print("Kat boyutları (doğrulama):", [len(d) for _, d in katlar])
""")

code("""
tum_katlar, tum_ozet, kararlar = [], [], []

def calistir(adim, ad, pipe, cikar=None):
    t = cv_degerlendir(pipe, X, y, katlar, egitimden_cikar=cikar)
    t.insert(0, "secenek", ad); t.insert(0, "adim", adim)
    tum_katlar.append(t)
    o = {"adim": adim, "secenek": ad, **ozetle(t), "_kat": t.macro_f1.to_numpy(), "_ba": t.balanced_accuracy.to_numpy()}
    tum_ozet.append(o)
    return o

def karsilastir(adim, mevcut, adaylar):
    \"\"\"Her adayı 'mevcut' ile karşılaştırıp tabloyu yazar.\"\"\"
    satirlar = []
    for a in [mevcut] + adaylar:
        fark = a["macro_f1_ort"] - mevcut["macro_f1_ort"]
        esik = max(a["macro_f1_std"], mevcut["macro_f1_std"])
        f_kat = a["_kat"] - mevcut["_kat"]
        karar = "(karşılaştırma tabanı)" if a is mevcut else ("fark yok" if abs(fark) <= esik else ("daha iyi" if fark > 0 else "daha kötü"))
        satirlar.append({"secenek": a["secenek"],
                         "macro_f1": f"{a['macro_f1_ort']:.4f} ± {a['macro_f1_std']:.4f}",
                         "bal_acc": f"{a['bal_acc_ort']:.4f} ± {a['bal_acc_std']:.4f}",
                         "fark_macro_f1": round(fark, 4), "esik_std": round(esik, 4), "sonuc": karar,
                         "bilgi_artan_kat": "-" if a is mevcut else f"{int((f_kat > 0).sum())}/5",
                         "sutun": a["sutun_sayisi"], "max_iter": a["max_iterasyon"], "yakinsadi": a["hepsi_yakinsadi"]})
    t = pd.DataFrame(satirlar)
    print(t.to_string(index=False))
    kaydet(t, f"stage6a_cv_{adim}.csv")
    return t

def sec(mevcut, adaylar, tercih):
    \"\"\"Karar kuralı: en yüksek ortalamalı seçenek, tercih edilenden std'den fazla iyiyse o; değilse tercih.\"\"\"
    hepsi = {a["secenek"]: a for a in [mevcut] + adaylar}
    t = hepsi[tercih]
    en = max(hepsi.values(), key=lambda a: a["macro_f1_ort"])
    if en["macro_f1_ort"] - t["macro_f1_ort"] > max(en["macro_f1_std"], t["macro_f1_std"]):
        return en, "CV'de standart sapmadan büyük üstünlük"
    digerleri = [a for a in hepsi.values() if a is not t]
    if all(t["macro_f1_ort"] - a["macro_f1_ort"] > max(a["macro_f1_std"], t["macro_f1_std"]) for a in digerleri):
        return t, "CV'de de diğer seçenek(ler)den standart sapmadan fazla iyi"
    return t, "daha iyi olduğu gösterilen aday yok → önceden belirlenen tercih"

def karar_yaz(adim, secilen, neden):
    kararlar.append({"adim": adim, "secilen": secilen["secenek"] if isinstance(secilen, dict) else secilen, "neden": neden,
                     "macro_f1": round(secilen["macro_f1_ort"], 4) if isinstance(secilen, dict) else np.nan})
    print(f"\\nKARAR [{adim}]: {kararlar[-1]['secilen']}  ({neden})")
""")
code("""
# her seçenek ayrı ve açık tanımlanır
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from ortak import model_olustur

DENEY1_GIRDILER = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color"]
def deney1_pipeline():
    return Pipeline([("sutunlar", ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"), DENEY1_GIRDILER)], sparse_threshold=1.0)),
                     ("lr", model_olustur())])
""")

md("""
## 1. Referans ve sırası belirsiz 483 ziyaret
Önce Deney I yapılandırmasının CV sonucunu (referans) ölçüyoruz. Sonra sırası belirsiz ziyaretleri **yalnızca eğitim katlarından** çıkarıyoruz; doğrulama katları aynı kalıyor (adil karşılaştırma).

Konu: Data Cleaning / Data Auditing.
""")
code("""
ref = calistir("01_belirsiz", "referans (Deney I girdileri, tümü)", deney1_pipeline())
cikarili = calistir("01_belirsiz", "belirsizler eğitim katlarından çıkarıldı", deney1_pipeline(), cikar=belirsiz)
karsilastir("01_belirsiz", ref, [cikarili])
secilen, neden = sec(ref, [cikarili], "referans (Deney I girdileri, tümü)")
karar_yaz("01 belirsiz ziyaretler", secilen, neden)
CIKAR = belirsiz if secilen is cikarili else None
""")
yorum("01")

md("""
## 2. Tutarsızlık düzeltme: cins ve renk yazımı
küçük harf → boşluk temizliği → `/` parçalarını alfabetik sıralama → `Mix` bilgisini `is_mix` özelliğine taşıma.

Bu satır bazında bir kuraldır; veriden bir şey öğrenmez. Benzersiz değer sayıları adım adım gösterilir.

Konu: Inconsistent Data / Data Value Conflict Resolution.
""")
code("""
from onisleme import metin_temizle, parcalar
cb, rn = metin_temizle(egitim.breed), metin_temizle(egitim.color)
adimlar = pd.DataFrame([
    ("0 ham", egitim.breed.nunique(), egitim.color.nunique()),
    ("1 küçük harf + boşluk temizliği", cb.nunique(), rn.nunique()),
    ("2 'mix' ifadesini ayırma (is_mix)", cb.map(lambda m: "/".join(parcalar(m))).nunique(), rn.nunique()),
    ("3 '/' parçalarını alfabetik sıralama", X.cins_std.nunique(), X.renk_std.nunique())],
    columns=["adim", "benzersiz_cins", "benzersiz_renk"])
print(adimlar.to_string(index=False)); kaydet(adimlar, "stage6a_text_standardization_counts.csv")
print("\\nBirleşen yazım örnekleri:")
ornek = pd.DataFrame({"ham": egitim.breed, "std": X.cins_std})
for std in ["boxer/pit bull", "labrador retriever"]:
    print(f"  {std!r}: {ornek.loc[ornek['std'] == std, 'ham'].value_counts().to_dict()}")
print("is_mix = 1 oranı: %", round(X.is_mix.mean() * 100, 2))

std1 = calistir("02_metin", "standart cins + renk + is_mix",
    pipeline_kur(["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "cins_std", "renk_std"], ikili=["is_mix"]), cikar=CIKAR)
karsilastir("02_metin", secilen, [std1])
karar_yaz("02 metin standartlaştırma", std1, "hata düzeltmesi: CV'den bağımsız uygulanır")
""")
yorum("02")

md("""
## 3. Kavram hiyerarşisi: cins ve renk
- cins → **ana cins** (ilk parça) → eğitim katında **50'den az** görülenler `other dog / other cat / ...`
- renk → **ana renk** (ilk parça)

**Bir ikilem:** Parçalar alfabetik sıralandığı için "ilk parça" kayıttaki ilk yazılan cins değil, alfabede önce gelendir. Bu yüzden **özgün sıradaki ilk parça** ile de karşılaştırıyoruz.

Nadir cins listesi her katta yalnızca o katın eğitim kısmından öğrenilir.

Konu: Concept Hierarchy Generation.
""")
code("""
print("Alfabetik ve özgün sıra ana cinsi farklı olan kayıt:", int((X.ana_cins_alfabetik != X.ana_cins_ozgun_sira).sum()),
      f"(%{(X.ana_cins_alfabetik != X.ana_cins_ozgun_sira).mean()*100:.2f})")
print("Alfabetik ve özgün sıra ana rengi farklı olan kayıt:", int((X.ana_renk_alfabetik != X.ana_renk_ozgun_sira).sum()),
      f"(%{(X.ana_renk_alfabetik != X.ana_renk_ozgun_sira).mean()*100:.2f})")
TABAN = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake"]
h_alf = calistir("03_hiyerarsi", "hiyerarşi, alfabetik ilk parça",
    pipeline_kur(TABAN + ["cins_grubu", "ana_renk_alfabetik"], ikili=["is_mix"]), cikar=CIKAR)
h_ozg = calistir("03_hiyerarsi", "hiyerarşi, özgün sıradaki ilk parça",
    pipeline_kur(TABAN + ["cins_grubu", "ana_renk_ozgun_sira"], ikili=["is_mix"], ana_cins="ana_cins_ozgun_sira"), cikar=CIKAR)
karsilastir("03_hiyerarsi", std1, [h_alf, h_ozg])
# hiyerarşi uygulanır; yalnızca alfabetik / özgün seçimi yapılır
h_sec, neden = sec(h_alf, [h_ozg], "hiyerarşi, alfabetik ilk parça")
karar_yaz("03 cins/renk hiyerarşisi", h_sec, "hiyerarşi istenen adım; sıra seçimi: " + neden)
ozgun = h_sec is h_ozg
ANA_CINS = "ana_cins_ozgun_sira" if ozgun else "ana_cins_alfabetik"
ANA_RENK = "ana_renk_ozgun_sira" if ozgun else "ana_renk_alfabetik"
""")
yorum("03")

md("""
## 4. Kavram hiyerarşisi: found_location → şehir/ilçe → eyalet
`"7201 Levander Loop in Austin (TX)"` metninden `" in "` sonrasını alıyoruz.

**Otomatik hiyerarşi kuralı:** En çok farklı değere sahip öznitelik hiyerarşinin **en alt** düzeyine, en az farklı değere sahip olan **en üstüne** konur.

Şehir düzeyinde 50'den az görülenler `other location` olur (eğitim katından öğrenilir).

Konu: Concept Hierarchy Generation (automatic, based on distinct values).
""")
code("""
eyalet = X.sehir.str.extract(r"\\(([a-z]{2})\\)")[0].fillna("(eyalet yazılmamış)")
duzeyler = pd.Series({"tam adres (found_location)": egitim.found_location.nunique(), "şehir/ilçe": X.sehir.nunique(), "eyalet": eyalet.nunique()})
print("Otomatik hiyerarşi (alt → üst, azalan benzersiz değer sayısı):")
print(duzeyler.sort_values(ascending=False).to_string())
sv = X.sehir.value_counts()
print("\\nEn sık 10 şehir/ilçe:"); print(sv.head(10).to_string())
print(f"50'den az görülen şehir değeri: {(sv < NADIR_ESIK).sum()} ({sv[sv < NADIR_ESIK].sum()} kayıt)")
print("' in ' içermeyen kayıt: %", round((~egitim.found_location.str.contains(' in ', regex=False)).mean()*100, 2))
print("Eyalet dağılımı:", eyalet.value_counts().head(5).to_dict())
kaydet(duzeyler.rename("benzersiz").rename_axis("duzey").reset_index(), "stage6a_location_hierarchy.csv")

kat1 = TABAN + ["cins_grubu", ANA_RENK]
yer = calistir("04_sehir", "+ şehir grubu", pipeline_kur(kat1 + ["sehir_grubu"], ikili=["is_mix"], ana_cins=ANA_CINS), cikar=CIKAR)
karsilastir("04_sehir", h_sec, [yer])
yer_cok_kotu = (h_sec["macro_f1_ort"] - yer["macro_f1_ort"]) > max(h_sec["macro_f1_std"], yer["macro_f1_std"])
m4 = h_sec if yer_cok_kotu else yer
karar_yaz("04 şehir özelliği", m4, "standart sapmadan fazla kötüleştirdi" if yer_cok_kotu else "kötüleştirmiyor → tutulur (eleme 6C'de)")
KAT = kat1 + ([] if yer_cok_kotu else ["sehir_grubu"])
""")
yorum("04")

md("""
## 5. Hiyerarşinin boyuta etkisi
Her özellik için önce/sonra benzersiz değer sayısı ve one-hot sütun sayısı (eğitimin tamamında öğrenilerek).

Konu: Data Reduction / High-Dimensional Data.
""")
code("""
h = Hazirlayici(ana_cins=ANA_CINS).fit(X)
Xh = h.transform(X)
boyut = pd.DataFrame([
    ("breed → cins grubu", egitim.breed.nunique(), X.cins_std.nunique(), X[ANA_CINS].nunique(), Xh.cins_grubu.nunique()),
    ("color → ana renk", egitim.color.nunique(), X.renk_std.nunique(), X[ANA_RENK].nunique(), X[ANA_RENK].nunique()),
    ("found_location → şehir grubu", egitim.found_location.nunique(), np.nan, X.sehir.nunique(), Xh.sehir_grubu.nunique())],
    columns=["ozellik", "ham", "metin_standart", "ust_duzey", "nadirler_birlesince_(onehot_sutun)"])
print(boyut.to_string(index=False)); kaydet(boyut, "stage6a_hierarchy_dimensions.csv")
print("'other ...' gruplarına giren kayıt:")
diger = Xh.cins_grubu[Xh.cins_grubu.str.startswith("other ")].value_counts()
print(diger.to_string(), "\\ntoplam %", round(diger.sum()/len(Xh)*100, 2))
g.adet_cubuklari(pd.Series({"cins – ham": egitim.breed.nunique(), "cins – metin standart": X.cins_std.nunique(), "cins – grup": Xh.cins_grubu.nunique(),
    "renk – ham": egitim.color.nunique(), "renk – metin standart": X.renk_std.nunique(), "renk – ana renk": X[ANA_RENK].nunique(),
    "adres – ham": egitim.found_location.nunique(), "adres – şehir": X.sehir.nunique(), "adres – şehir grubu": Xh.sehir_grubu.nunique()}),
    "Benzersiz değer sayısı: ön işleme öncesi ve sonrası (eğitim)", FIGURES / "stage6a_01_cardinality_before_after.png")
""")
yorum("05")

md("""
## 6. Cinsiyet: iki özelliğe bölme ve Unknown
`sex_upon_intake` → `cinsiyet` (male/female/unknown) + `kisirlik` (intact/neutered/unknown). Sonra `unknown`'u **ayrı kategori** bırakmak ile **mod ile doldurmayı** karşılaştırıyoruz.

Konu: Feature Construction / Mode Imputation / Disguised Missing Values.
""")
code("""
print(pd.crosstab(X.cinsiyet, X.kisirlik).to_string())
KAT_S = [s for s in KAT if s != "sex_upon_intake"] + ["cinsiyet", "kisirlik"]
s_kat = calistir("06_cinsiyet", "ayrılmış, unknown ayrı kategori", pipeline_kur(KAT_S, ikili=["is_mix"], ana_cins=ANA_CINS), cikar=CIKAR)
s_mod = calistir("06_cinsiyet", "ayrılmış, unknown mod ile dolduruldu",
    pipeline_kur(KAT_S, ikili=["is_mix"], ana_cins=ANA_CINS, cinsiyet_bilinmeyen="mod"), cikar=CIKAR)
karsilastir("06_cinsiyet", m4, [s_kat, s_mod])
print("(ilk satır: bölünmemiş sex_upon_intake)")
h_ = Hazirlayici(ana_cins=ANA_CINS).fit(X); print("Mod değerleri:", h_.cinsiyet_mod_, "/", h_.kisirlik_mod_)
s_sec, neden = sec(s_kat, [s_mod], "ayrılmış, unknown ayrı kategori")
karar_yaz("06 cinsiyet", s_sec, "bölme istenen adım; unknown için: " + neden)
SEKS = "mod" if s_sec is s_mod else "kategori"
""")
yorum("06")

md("""
## 7. Geçersiz yaşlar: neden IQR değil, mantık kontrolü?
Mantık kuralı: **negatif** yaş (bütün türler) veya **köpek/kedide 25 yıldan büyük** yaş geçersizdir. Kuş, sürüngen ve diğer türlerde üst sınır uygulanmaz (uzun yaşayabilirler). Aynı kayıtların IQR ve z-score ile yakalanıp yakalanmadığını gösteriyoruz.

Konu: Incorrect Data / Outlier Detection (IQR, Z-Score).
""")
code("""
yas = X.yas_ham
q1, q3 = yas.quantile([0.25, 0.75]); alt, ust = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
z = (yas - yas.mean()) / yas.std()
gecersiz = X.yas_gecersiz == 1
print(f"IQR sınırları: [{alt:.0f}, {ust:.0f}] gün | |z|>3 eşiği: [{yas.mean()-3*yas.std():.0f}, {yas.mean()+3*yas.std():.0f}] gün")
t = egitim.loc[gecersiz, ["animal_type", "breed", "age_upon_intake"]].copy()
t["yas_gun"] = yas[gecersiz]; t["IQR_yakaladi"] = ((yas < alt) | (yas > ust))[gecersiz]; t["z3_yakaladi"] = (z.abs() > 3)[gecersiz]
print(t.sort_values("yas_gun").to_string(index=False)); kaydet(t, "stage6a_invalid_ages.csv")
negatif = yas < 0
mantik = pd.DataFrame([("mantık: negatif, veya köpek/kedide >25 yıl", int(gecersiz.sum()), int(gecersiz.sum()), 0),
    ("IQR", int(((yas<alt)|(yas>ust)).sum()), int((((yas<alt)|(yas>ust)) & gecersiz).sum()), int((((yas<alt)|(yas>ust)) & ~gecersiz).sum())),
    ("|z|>3", int((z.abs()>3).sum()), int(((z.abs()>3) & gecersiz).sum()), int(((z.abs()>3) & ~gecersiz).sum()))],
    columns=["yontem", "isaretlenen", "gecersizlerden_yakalanan", "gecerli_oldugu_halde_isaretlenen"])
print(); print(mantik.to_string(index=False)); kaydet(mantik, "stage6a_logic_vs_iqr_z.csv")
uzun = (yas > YAS_UST_SINIR_GUN) & ~gecersiz
print("25 yıldan büyük ama GEÇERLİ sayılan kayıtlar:")
print(egitim.loc[uzun, ["animal_type", "breed", "age_upon_intake"]].to_string(index=False))
print(f"\\nNegatiflerden IQR sınırı İÇİNDE kalan: {int((negatif & (yas >= alt)).sum())} / {int(negatif.sum())}")
""")
yorum("07")

md("""
## 8. `0 years` ve yaş için eksik değer doldurma
Yaş özelliği (`age_days`, geçici z-score ile) modele ekleniyor.

**`0 years` iki seçeneği:**
- **(a) 1 yaşından küçük:** değer, eğitim katında `0 < yaş < 365` olanların **medyanı** olur.
- **(b) Eksik:** NaN yapılır ve doldurulur.

**Doldurma yöntemleri:** ortalama, medyan, mod, **tahmin tabanlı** (aynı tür + cins grubunun medyanı; yoksa türün medyanı).

Geçersiz yaşlar iki seçenekte de eksiktir. Tüm değerler yalnızca eğitim katından öğrenilir.

Konu: Missing Value Imputation / Disguised Missing Values.
""")
code("""
print("Eğitimde geçersiz yaş:", int(X.yas_gecersiz.sum()), "| '0 years':", int((X.yas_ham == 0).sum()))
h_ = Hazirlayici(ana_cins=ANA_CINS, sifir_yas="eksik").fit(X)
print(f"(Bütün eğitimde öğrenilen değerler) 1 yaş altı medyanı={h_.bir_yas_alti_degeri_:.0f} | ortalama={h_.ortalama_:.1f} | medyan={h_.medyan_:.0f} | mod={h_.mod_:.0f} gün")
sifirlar = X.yas_ham == 0
atanan = []
for yontem in ["ortalama", "medyan", "mod", "grup"]:
    hy = Hazirlayici(ana_cins=ANA_CINS, sifir_yas="eksik", doldurma=yontem).fit(X)
    v_ = hy._doldur(X, hy._sifir_uygula(X))[sifirlar]       # yalnızca '0 years' satırlarına atanan değerler
    atanan.append((yontem, len(v_), v_.nunique(), v_.min(), v_.median(), v_.mean(), v_.max()))
atanan = pd.DataFrame(atanan, columns=["yontem", "kayit", "farkli_deger", "min", "medyan", "ortalama", "max"])
print("'0 years' eksik sayılırsa her yöntemin atadığı yaşlar (gün; bütün eğitimde öğrenilerek):")
print(atanan.round(1).to_string(index=False)); kaydet(atanan, "stage6a_imputed_values_zero_years.csv")
print("'0 years' kayıtlarının türü:", egitim.loc[sifirlar, "animal_type"].value_counts().to_dict())

def yas_pipe(**kw):
    ayar = dict(ana_cins=ANA_CINS, cinsiyet_bilinmeyen=SEKS); ayar.update(kw)
    return pipeline_kur(KAT_S, sayisal=["age_days"], ikili=["is_mix"], **ayar)

secenekler = {}
for sifir, etiket in [("bir_yas_alti", "(a) 1 yaş altı"), ("eksik", "(b) eksik")]:
    for yontem in ["ortalama", "medyan", "mod", "grup"]:
        ad = f"{etiket} + {yontem}"
        secenekler[(sifir, yontem)] = calistir("08_yas_eksik", ad, yas_pipe(sifir_yas=sifir, doldurma=yontem), cikar=CIKAR)
print("\\nİlk satır: yaş özelliği olmayan mevcut model")
karsilastir("08_yas_eksik", s_sec, list(secenekler.values()))

ana = secenekler[("bir_yas_alti", "medyan")]
yas_sec, neden = sec(ana, [v for k, v in secenekler.items() if v is not ana], "(a) 1 yaş altı + medyan")
karar_yaz("08 0 years + doldurma", yas_sec, neden)
SIFIR, DOLDURMA = [k for k, v in secenekler.items() if v is yas_sec][0]
ort = [v["macro_f1_ort"] for v in secenekler.values()]
print(f"8 seçeneğin Macro F1 aralığı: {min(ort):.4f} – {max(ort):.4f} (fark {max(ort)-min(ort):.4f})")
""")
yorum("08")

md("""
## 9. Yaş aykırı değerleri
Geçersizler temizlendikten ve eksikler doldurulduktan sonra IQR ve z-score tespitini raporluyor, üç işlemi CV ile karşılaştırıyoruz:
- **olduğu gibi**
- **sınırlama (capping):** IQR sınırlarına veya z=3 sınırlarına kırpma (eşikler eğitim katından)
- **log dönüşümü:** `log(1 + yaş)`

Konu: Outlier Detection and Treatment / Data Transformation.
""")
code("""
h_ = Hazirlayici(ana_cins=ANA_CINS, sifir_yas=SIFIR, doldurma=DOLDURMA).fit(X)
temiz = h_.transform(X).age_days
alt, ust = h_.iqr_sinir_; zalt, zust = h_.z_sinir_
rap = pd.DataFrame([("IQR", alt, ust, int(((temiz<alt)|(temiz>ust)).sum())), ("|z|>3", zalt, zust, int(((temiz<zalt)|(temiz>zust)).sum()))],
                   columns=["yontem","alt","ust","aykiri_kayit"])
rap["oran_%"] = (rap.aykiri_kayit/len(temiz)*100).round(2)
print(rap.round(1).to_string(index=False)); kaydet(rap, "stage6a_age_outlier_detection.csv")
print("IQR aykırılarının sonuç dağılımı (%):", (egitim.target[temiz > ust].value_counts(normalize=True)*100).round(1).to_dict())
print("Çarpıklık: ham", round(stats.skew(temiz), 3), "| sınırla_iqr", round(stats.skew(temiz.clip(alt, ust)), 3),
      "| sınırla_z", round(stats.skew(temiz.clip(zalt, zust)), 3), "| log", round(stats.skew(np.log1p(temiz)), 3))

aykiri = {k: calistir("09_yas_aykiri", ad, yas_pipe(sifir_yas=SIFIR, doldurma=DOLDURMA, yas_aykiri=k), cikar=CIKAR)
          for k, ad in [("birak", "olduğu gibi"), ("sinirla_iqr", "capping (IQR)"), ("sinirla_z", "capping (z=3)"), ("log", "log dönüşümü")]}
karsilastir("09_yas_aykiri", aykiri["birak"], [aykiri[k] for k in ["sinirla_iqr", "sinirla_z", "log"]])
a_sec, neden = sec(aykiri["birak"], [aykiri[k] for k in ["sinirla_iqr", "sinirla_z", "log"]], "olduğu gibi")
karar_yaz("09 yaş aykırıları", a_sec, neden)
AYKIRI = [k for k, v in aykiri.items() if v is a_sec][0]
son_yas = Hazirlayici(ana_cins=ANA_CINS, sifir_yas=SIFIR, doldurma=DOLDURMA, yas_aykiri=AYKIRI).fit(X).transform(X).age_days
g.histogramlar([(X.yas_ham, "Ön işleme öncesi", "age_days"), (son_yas, "Ön işleme sonrası", "log(1+gün)" if AYKIRI == "log" else "age_days")],
               "Yaş: geçersiz/eksik işlemleri öncesi ve sonrası (eğitim; iki panelde AYNI aralıklar)",
               FIGURES / "stage6a_02_age_before_after.png",
               bins=np.linspace(np.log1p(0), np.log1p(11000), 100) if AYKIRI == "log" else np.arange(-1500, 11101, 150))
""")
yorum("09")

md("""
## 10. Zaman özellikleri: saat, ay, haftanın günü, hafta sonu
**Gösterim seçenekleri:**
- **sayısal:** 0–23 gibi tek sütun (23 ile 0 uzak görünür)
- **one-hot:** her saat/ay/gün ayrı sütun
- **sin/cos:** daire üzerinde iki sütun (23 ile 0 komşu)

Hepsinde `is_weekend` de eklenir.

Konu: Feature Generation.
""")
code("""
AYAR = dict(ana_cins=ANA_CINS, cinsiyet_bilinmeyen=SEKS, sifir_yas=SIFIR, doldurma=DOLDURMA, yas_aykiri=AYKIRI)
ZAMAN = {
    "sayısal": dict(kat=[], say=["intake_hour", "intake_month", "intake_weekday"]),
    "one-hot": dict(kat=["intake_hour", "intake_month", "intake_weekday"], say=[]),
    "sin/cos": dict(kat=[], say=["hour_sin", "hour_cos", "month_sin", "month_cos", "weekday_sin", "weekday_cos"]),
}
def zpipe(z):
    return pipeline_kur(KAT_S + z["kat"], sayisal=["age_days"] + z["say"], ikili=["is_mix", "is_weekend"], **AYAR)
zs = {ad: calistir("10_zaman", f"zaman: {ad} + is_weekend", zpipe(z), cikar=CIKAR) for ad, z in ZAMAN.items()}
print("İlk satır: zaman özelliği olmayan mevcut model")
karsilastir("10_zaman", a_sec, list(zs.values()))
z_sec, neden = sec(zs["sin/cos"], [zs["sayısal"], zs["one-hot"]], "zaman: sin/cos + is_weekend")
karar_yaz("10 zaman gösterimi", z_sec, neden)
ZSEC = ZAMAN[[k for k, v in zs.items() if v is z_sec][0]]
""")
yorum("10")

md("""
## 11. visit_number ve renk sayısı
Önce `visit_number` (yalnızca o ana kadarki giriş sayısı), sonra `renk_sayisi` ekliyoruz.

`is_mix` 2. adımdan beri modeldedir.

Konu: Feature Generation.
""")
code("""
def tam_pipe(kat_cikar=(), say_cikar=(), ikili_cikar=(), say_ek=()):
    kat = [s for s in KAT_S + ZSEC["kat"] if s not in kat_cikar]
    say = [s for s in ["age_days"] + ZSEC["say"] + list(say_ek) if s not in say_cikar]
    ikili = [s for s in ["is_mix", "is_weekend"] if s not in ikili_cikar]
    return pipeline_kur(kat, sayisal=say, ikili=ikili, **AYAR)
v1 = calistir("11_ek", "+ visit_number", tam_pipe(say_ek=["visit_number"]), cikar=CIKAR)
v2 = calistir("11_ek", "+ visit_number + renk_sayisi", tam_pipe(say_ek=["visit_number", "renk_sayisi"]), cikar=CIKAR)
karsilastir("11_ek", z_sec, [v1, v2])
karar_yaz("11 visit_number + renk_sayisi", v2, "istenen özellikler; kötüleştirmedikçe tutulur" )
assert (z_sec["macro_f1_ort"] - v2["macro_f1_ort"]) <= max(z_sec["macro_f1_std"], v2["macro_f1_std"]), "yeni özellikler std'den fazla kötüleştirdi"
SAY_EK = ["visit_number", "renk_sayisi"]
""")
yorum("11")

md("""
## 12. Fazlalık (redundancy) analizi
Kategorik özellikler arasında düzeltilmiş Cramér's V; sayısal ve ikili yeni özellikler arasında Pearson ve Spearman. Sonra fazlalık adaylarını **CV ile** çıkarıp etkisine bakıyoruz.

Konu: Correlation-Based Redundancy Analysis / Redundant Attribute Removal.
""")
code("""
Xs = Hazirlayici(**AYAR).fit(X).transform(X)
kat_sut = ["intake_type", "intake_condition", "animal_type", "cinsiyet", "kisirlik", "cins_grubu", ANA_RENK, "sehir_grubu"]
V = cramers_v_matrisi(Xs, kat_sut)
say_sut = ["age_days", "intake_hour", "intake_month", "intake_weekday", "visit_number", "renk_sayisi", "is_weekend", "is_mix"]
P, S = Xs[say_sut].corr("pearson"), Xs[say_sut].corr("spearman")
kaydet(V.round(4), "stage6a_redundancy_cramers_v.csv", index=True)
kaydet(P.round(4), "stage6a_redundancy_pearson.csv", index=True); kaydet(S.round(4), "stage6a_redundancy_spearman.csv", index=True)
g.isi_haritalari([(V, "Cramér's V (kategorik)")], "Fazlalık analizi: kategorik (eğitim)", FIGURES / "stage6a_03_redundancy_categorical.png")
g.isi_haritalari([(P, "Pearson"), (S, "Spearman")], "Fazlalık analizi: sayısal ve ikili (eğitim)",
                 FIGURES / "stage6a_04_redundancy_numeric.png", vmin=-1, vmax=1, cmap="RdBu_r")
def guclu(m, esik):
    u_ = m.where(np.triu(np.ones(m.shape, bool), 1)).stack()
    return u_[u_.abs() >= esik].round(3)
print("V >= 0.7:"); print(guclu(V, 0.7).to_string())
print("|Pearson| >= 0.5:"); print(guclu(P, 0.5).to_string())
print(f"\\nanimal_type – cins_grubu V = {V.loc['animal_type', 'cins_grubu']:.3f}")
cok = Xs.groupby("cins_grubu").animal_type.nunique()
print("Birden fazla türe ait cins grubu:", int((cok > 1).sum()), "/", len(cok))
print("is_weekend, intake_weekday'den tam olarak türetilebiliyor:", bool((Xs.is_weekend == (Xs.intake_weekday >= 5)).all()))
""")
code("""
adaylar = {
    "animal_type çıkarıldı": tam_pipe(kat_cikar=["animal_type"], say_ek=SAY_EK),
    "is_weekend çıkarıldı": tam_pipe(ikili_cikar=["is_weekend"], say_ek=SAY_EK),
}
red = {ad: calistir("12_fazlalik", ad, p, cikar=CIKAR) for ad, p in adaylar.items()}
karsilastir("12_fazlalik", v2, list(red.values()))
atilan = []
for ad, sutun in [("animal_type çıkarıldı", "animal_type"), ("is_weekend çıkarıldı", "is_weekend")]:
    r = red[ad]
    kotu = (v2["macro_f1_ort"] - r["macro_f1_ort"]) > max(v2["macro_f1_std"], r["macro_f1_std"])
    if not kotu:
        atilan.append(sutun)
    print(f"{sutun}: {'TUTULDU (çıkarınca std’den fazla kötüleşti)' if kotu else 'çıkarılabilir (fark yok veya daha iyi)'}")
""")
code("""
son = calistir("13_son", "6A son yapılandırma", tam_pipe(kat_cikar=atilan, ikili_cikar=atilan, say_ek=SAY_EK), cikar=CIKAR)
karar_yaz("12 fazlalık", son, "çıkarılan: " + (", ".join(atilan) if atilan else "yok"))
""")
yorum("12")

md("""
## 13. 6A sonucu: referansa göre
Deney I yapılandırması ile 6A son yapılandırmasını **aynı CV katlarında** karşılaştırıyor ve sınıf bazında etkiye bakıyoruz.

⚠️ Bu CV sonucu, **seçimlerin yapıldığı** katlarda ölçüldüğü için hafif iyimser olabilir. Tarafsız ölçüm 6C sonunda **teste bir kez** bakılarak yapılacak.
""")
code("""
karsilastir("13_son", ref, [son])

kaydet(pd.concat(tum_katlar, ignore_index=True), "stage6a_cv_all_folds.csv")
ozet = pd.DataFrame([{k: v for k, v in o.items() if not k.startswith("_")} for o in tum_ozet])
kaydet(ozet.round(5), "stage6a_cv_summary.csv")
print("\\nToplam seçenek:", len(ozet), "| toplam model eğitimi:", len(ozet)*5, "| yakınsamayan seçenek:", int((~ozet.hepsi_yakinsadi).sum()))

kd = pd.DataFrame(kararlar); print(); print(kd.to_string(index=False)); kaydet(kd, "stage6a_decisions.csv")
kat_son = [s for s in KAT_S + ZSEC["kat"] if s not in atilan]
config = {"kategorik": kat_son,
          "sayisal": [s for s in ["age_days"] + ZSEC["say"] + SAY_EK if s not in atilan],
          "ikili": [s for s in ["is_mix", "is_weekend"] if s not in atilan],
          "hazirlik": AYAR, "egitimden_belirsizleri_cikar": CIKAR is not None,
          "gecici_olcekleme": "z-score (6B'de yeniden sınanacak)"}
(RESULTS / "stage6a_chosen_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
print(); print(json.dumps(config, ensure_ascii=False, indent=2))
""")
yorum("son")

md("""
## 14. Yaş kuralı değişikliğinin etkisi
Eski kural (25 yaş sınırı **bütün türlere**) ile yeni tür bazlı kuralı, 6A son yapılandırmasıyla **aynı katlarda** karşılaştırıyoruz.
""")
code("""
X_eski = temel_ozellikler(egitim, sinirli_turler=None)
degisen = X_eski.yas_gecersiz != X.yas_gecersiz
print("Geçerliliği değişen kayıt:", int(degisen.sum()))
print(egitim.loc[degisen, ["animal_type", "breed", "age_upon_intake"]].to_string(index=False))
son_pipe = tam_pipe(kat_cikar=atilan, ikili_cikar=atilan, say_ek=SAY_EK)
t_eski = cv_degerlendir(son_pipe, X_eski, y, katlar, egitimden_cikar=CIKAR)
t_yeni = tum_katlar[-1]
etki = pd.DataFrame({"kat": t_yeni.kat.to_numpy(), "macro_f1_eski_kural": t_eski.macro_f1.to_numpy(),
                     "macro_f1_tur_bazli": t_yeni.macro_f1.to_numpy()})
etki["fark"] = etki.macro_f1_tur_bazli - etki.macro_f1_eski_kural
print(etki.round(5).to_string(index=False))
print(f"Ortalama: eski {t_eski.macro_f1.mean():.5f} | tür bazlı {t_yeni.macro_f1.mean():.5f} | fark {etki.fark.mean():+.5f}")
print(f"Balanced Accuracy: eski {t_eski.balanced_accuracy.mean():.5f} | tür bazlı {t_yeni.balanced_accuracy.mean():.5f}")
kaydet(etki, "stage6a_age_rule_effect.csv")
""")
yorum("14")

md("""
## 15. Eğitim süresi neden arttı? (ölçüm)
Süreyi parçalarına ayırıp **sıralı** (paralel olmadan) ölçüyoruz. Önceki süreler 5 paralel işle ölçüldüğü için neden analizi için uygun değildi.

Her kat için:
- **hazırlık sn:** temizlik/hiyerarşi + encoding + ölçekleme
- **model sn:** yalnızca Logistic Regression
- **n_iter:** optimizasyonun adım sayısı
- **ms / iterasyon**
- **satır başına sıfır olmayan değer:** sparse matriste her adımda işlenen değer miktarıyla ilgili

Üç yapılandırma; ortadaki **kontrol** varyantıdır: 6A son hali, yalnızca sürekli sayısal sütunlar çıkarılmış.

⚠️ Hazırlıktaki satır bazlı kurallar (`temel_ozellikler`) önceden bir kez uygulandığı için bu süreye dahil değildir; onu ayrıca ölçüyoruz.
""")
code("""
import time
config_kat = [s_ for s_ in KAT_S + ZSEC["kat"] if s_ not in atilan]
VARYANT = {
    "A) Deney I girdileri": deney1_pipeline(),
    "B) kontrol: 6A, sayısal sütunsuz": pipeline_kur(config_kat, ikili=["is_mix"], **AYAR),
    "C) 6A son hali": tam_pipe(kat_cikar=atilan, ikili_cikar=atilan, say_ek=SAY_EK),
}
olcum = []
for ad, p_ in VARYANT.items():
    for k, (e_, _) in enumerate(katlar, 1):
        on, lr_ = clone(p_[:-1]), clone(p_[-1])
        t0 = time.perf_counter(); Z = on.fit_transform(X.iloc[e_], y.iloc[e_]); t1 = time.perf_counter()
        lr_.fit(Z, y.iloc[e_]); t2 = time.perf_counter()
        it = int(lr_.n_iter_.max())
        olcum.append((ad, k, Z.shape[1], Z.nnz / Z.shape[0], it, t1 - t0, t2 - t1, (t2 - t1) / it * 1000))
olcum = pd.DataFrame(olcum, columns=["yapilandirma", "kat", "sutun", "satir_basina_sifir_olmayan", "n_iter",
                                     "hazirlik_sn", "model_sn", "ms_per_iterasyon"])
print(olcum.round(2).to_string(index=False)); kaydet(olcum, "stage6a_timing_per_fold.csv")
ort = olcum.groupby("yapilandirma", sort=False).mean(numeric_only=True).drop(columns="kat")
print(); print(ort.round(2).T.to_string()); kaydet(ort.round(4), "stage6a_timing_summary.csv", index=True)
t0 = time.perf_counter(); temel_ozellikler(egitim); print(f"\\ntemel_ozellikler (bütün eğitim, bir kez): {time.perf_counter()-t0:.2f} sn")
""")
yorum("15")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı; yorum:", len(YORUM))
