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
# Aşama 6B – Normalizasyon, Ayrıklaştırma, Düzleştirme, Sınıf Dengesizliği

## Protokol
- Yalnızca **eğitim** verisi; **test kullanılmaz**.
- 6A ile **aynı 5 kat** (gruplu StratifiedGroupKFold, `random_state=42`) bütün karşılaştırmalarda.
- Model parametreleri Deney I ile aynı (`class_weight=None`).
- Ana ölçüt **Macro F1**, yanında Balanced Accuracy. `|fark| ≤ max(std)` → **"fark yok"**.
- Başlangıç noktası: 6A'da seçilen yapılandırma (tür bazlı yaş kuralıyla).

## Seçim kuralları (sonuçlar görülmeden önce yazıldı)
| Karar | Kural |
|---|---|
| Normalizasyon | Dört yönteme **eşit davranılır** (6A'daki geçici z-score'a ayrıcalık yok). Yakınsayanlar içinde en yüksek Macro F1'den std'den fazla geride olmayanlar "eşit" sayılır; eşitler arasında **ortalama iterasyonu en az** olan seçilir. |
| Yaş ayrıklaştırma | Bir yöntem sürekli yaştan std'den fazla iyi değilse **sürekli yaş** (bilgi kaybı yok). En fazla aralık sayısı hepsinde **k = 10**. |
| Dengeleme | Bir yöntem dengelemesiz modelden Macro F1'de std'den fazla iyiyse seçilir; değilse **dengeleme yok**. Balanced Accuracy ters yöne giderse bu ödünleşim ayrıca raporlanır. |
""")

md("""
## 0. Hazırlık
Eğitim verisini, aynı katları ve 6A yapılandırmasını yüklüyoruz.
""")
code("""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
import grafikler as g
from ortak import SINIFLAR, RANDOM_STATE, MODEL_PARAMETRELERI
from ozellikler import ziyaret_numarasi_ekle
from onisleme import temel_ozellikler, Hazirlayici, pipeline_kur
from donusturme import DecimalOlcekleyici, OMSOlcekleyici, YasAyristirici, chimerge_sinirlari, kikare_komsu, duzlestir
from degerlendirme import katlari_olustur, cv_degerlendir, ozetle

RAW, PROCESSED, RESULTS, FIGURES = KOK/"data"/"raw", KOK/"data"/"processed", KOK/"results", KOK/"figures"
pd.set_option("display.width", 230); pd.set_option("display.max_columns", None)
print("Python:", sys.executable)
def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
egitim = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == "train", "visit_id"])].reset_index(drop=True)
del veri
egitim = ziyaret_numarasi_ekle(egitim, RAW / "intakes.csv")
X, y, gruplar = temel_ozellikler(egitim), egitim["target"], egitim["animal_id"]
katlar = katlari_olustur(X, y, gruplar)

cfg = json.loads((RESULTS / "stage6a_chosen_config.json").read_text(encoding="utf-8"))
CIKAR = egitim["sira_belirsiz"].to_numpy(bool) if cfg["egitimden_belirsizleri_cikar"] else None
AYAR = cfg["hazirlik"]
def pipe(**ek):
    return pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"], **ek, **AYAR)

# katlar 6A ile aynı mı? 6A son yapılandırmasının kat sonuçları yeniden üretilmeli
onceki = pd.read_csv(RESULTS / "stage6a_cv_all_folds.csv")
onceki = onceki[onceki.secenek == "6A son yapılandırma"].sort_values("kat")
taban6a = cv_degerlendir(pipe(), X, y, katlar, egitimden_cikar=CIKAR)
assert np.allclose(taban6a.macro_f1.to_numpy(), onceki.macro_f1.to_numpy(), atol=1e-9)
print("6A son yapılandırmasının 5 kat sonucu birebir yeniden üretildi:", np.round(taban6a.macro_f1.to_numpy(), 4))
""")

code("""
tum_katlar, kararlar = [], []

def calistir(adim, ad, p):
    t = cv_degerlendir(p, X, y, katlar, egitimden_cikar=CIKAR)
    t.insert(0, "secenek", ad); t.insert(0, "adim", adim)
    tum_katlar.append(t)
    return {"secenek": ad, "t": t, **ozetle(t), "ort_iter": t.iterasyon.mean()}

def karsilastir(adim, taban, adaylar):
    satirlar = []
    for a in [taban] + adaylar:
        fark = a["macro_f1_ort"] - taban["macro_f1_ort"]
        esik = max(a["macro_f1_std"], taban["macro_f1_std"])
        sonuc = "(karşılaştırma tabanı)" if a is taban else ("fark yok" if abs(fark) <= esik else ("daha iyi" if fark > 0 else "daha kötü"))
        satirlar.append({"secenek": a["secenek"], "macro_f1": f"{a['macro_f1_ort']:.4f} ± {a['macro_f1_std']:.4f}",
                         "bal_acc": f"{a['bal_acc_ort']:.4f} ± {a['bal_acc_std']:.4f}", "accuracy": round(a["accuracy_ort"], 4),
                         "fark_macro_f1": round(fark, 4), "esik_std": round(esik, 4), "sonuc": sonuc,
                         "kat_artis": "-" if a is taban else f"{int((a['t'].macro_f1.to_numpy() > taban['t'].macro_f1.to_numpy()).sum())}/5",
                         "sutun": a["sutun_sayisi"], "n_iter_katlar": " ".join(map(str, a["t"].iterasyon)),
                         "yakinsadi": a["hepsi_yakinsadi"]})
    t = pd.DataFrame(satirlar); print(t.to_string(index=False)); kaydet(t, f"stage6b_cv_{adim}.csv")
    return t
""")

md("""
---
# 1. Normalizasyon
| Yöntem | Formül | Parametreler (eğitim katından) |
|---|---|---|
| Min-max | `(x − min) / (max − min)` | min, max |
| Z-score | `(x − μ) / σ` | ortalama, standart sapma |
| Decimal scaling | `x / 10^j` | `max(|x'|) < 1` yapan en küçük j |
| Ortalama mutlak sapma | `(x − μ) / s`, `s = mean(|x − μ|)` | ortalama, s |

Her yöntem **aynı 9 sürekli sayısal sütunun hepsine** uygulanır; ikili ve one-hot sütunlar değişmez. Ayrıca bilgi için **ölçeklemesiz** satır da var. L2 cezası katsayıların büyüklüğüne bakar. Bir özellik küçük ölçekteyse aynı etki için büyük katsayı gerekir ve daha çok cezalanır. Ölçek ayrıca optimizasyonun hızını etkiler.

Konu: Normalization.
""")
code("""
h = Hazirlayici(**AYAR).fit(X); Xh = h.transform(X)
OLCEK = {"min-max": MinMaxScaler(), "z-score": StandardScaler(), "decimal scaling": DecimalOlcekleyici(),
         "ortalama mutlak sapma": OMSOlcekleyici()}
# parametreleri ve dönüşüm sonrası özetleri göster (bütün eğitim, yalnızca açıklama için)
GOSTER = ["age_days", "visit_number", "renk_sayisi"]
satirlar = []
for ad, o in [("ham", None)] + list(OLCEK.items()):
    Z = Xh[GOSTER].to_numpy(float) if o is None else o.fit(Xh[GOSTER]).transform(Xh[GOSTER])
    for i, s in enumerate(GOSTER):
        satirlar.append((ad, s, Z[:, i].min(), Z[:, i].max(), Z[:, i].mean(), Z[:, i].std(ddof=0)))
donusum = pd.DataFrame(satirlar, columns=["yontem", "ozellik", "min", "max", "ortalama", "std"])
print(donusum.round(4).to_string(index=False)); kaydet(donusum, "stage6b_normalization_ranges.csv")
d_ = DecimalOlcekleyici().fit(Xh[GOSTER]); print("Decimal scaling j değerleri:", dict(zip(GOSTER, d_.j_.tolist())))

yas = Xh["age_days"]
paneller = [(yas, "ham (gün)", "age_days")] + [
    (pd.Series(o.fit(Xh[["age_days"]]).transform(Xh[["age_days"]]).ravel()), ad, "dönüşmüş değer") for ad, o in OLCEK.items()]
g.histogramlar(paneller, "Normalizasyon öncesi ve sonrası yaş dağılımı: şekil aynı, eksen farklı (eğitim)",
               FIGURES / "stage6b_01_normalization_distributions.png")
""")
code("""
norm = {"ölçeklemesiz (bilgi)": calistir("1_normalizasyon", "ölçeklemesiz (bilgi)", pipe(olcekleyici="passthrough"))}
for ad, o in [("min-max", MinMaxScaler()), ("z-score", StandardScaler()), ("decimal scaling", DecimalOlcekleyici()),
              ("ortalama mutlak sapma", OMSOlcekleyici())]:
    norm[ad] = calistir("1_normalizasyon", ad, pipe(olcekleyici=o))
print("Karşılaştırma tabanı: z-score (yalnızca tablo gösterimi için; seçim kuralı yöntemlere eşit davranır)")
karsilastir("1_normalizasyon", norm["z-score"], [v for k, v in norm.items() if k != "z-score"])

dort = [norm[k] for k in OLCEK]
yakinsayan = [a for a in dort if a["hepsi_yakinsadi"]]
en = max(yakinsayan, key=lambda a: a["macro_f1_ort"])
esitler = [a for a in yakinsayan if en["macro_f1_ort"] - a["macro_f1_ort"] <= max(en["macro_f1_std"], a["macro_f1_std"])]
n_sec = min(esitler, key=lambda a: a["ort_iter"])
print("\\nEşit sayılanlar:", [a["secenek"] for a in esitler])
print("Ortalama iterasyon:", {a["secenek"]: round(a["ort_iter"], 1) for a in dort})
print("KARAR [normalizasyon]:", n_sec["secenek"])
kararlar.append({"adim": "normalizasyon", "secilen": n_sec["secenek"],
                 "neden": f"{len(esitler)} yöntem Macro F1'de ayırt edilemiyor; aralarında en az ortalama iterasyon" if len(esitler) > 1 else "diğerlerinden std'den fazla iyi",
                 "macro_f1": n_sec["macro_f1_ort"], "bal_acc": n_sec["bal_acc_ort"]})
SECILEN_OLCEK_ADI = n_sec["secenek"]
def secilen_olcek():
    return {"min-max": MinMaxScaler, "z-score": StandardScaler, "decimal scaling": DecimalOlcekleyici,
            "ortalama mutlak sapma": OMSOlcekleyici}[SECILEN_OLCEK_ADI]()
""")
yorum("1")

md("""
---
# 2. Yaş ayrıklaştırma
| Yöntem | Aralıklar nasıl belirlenir? | Hedefi kullanır mı? |
|---|---|---|
| Equal-width | min–max aralığı k eşit genişliğe bölünür | Hayır |
| Equal-frequency | her aralıkta yaklaşık eşit sayıda kayıt (kantiller) | Hayır |
| Decision tree | yaşı tek girdi alan ağacın bölme noktaları (`max_leaf_nodes=10`, `min_samples_leaf=500`) | **Evet** |
| ChiMerge | sınıf dağılımı en benzer komşu aralıklar birleştirilir | **Evet** |

Hepsinde en fazla **k = 10** aralık; yığılmış yaşlarda aynı sınırlar tekilleşeceği için gerçek sayı daha az olabilir. Aralıklar one-hot yapılır ve **sürekli yaşın yerine** geçer. Hedefi kullanan yöntemler sınırları **yalnızca eğitim katından** öğrenir.

Konu: Discretization (Equal-Width, Equal-Frequency, Decision Tree-Based, ChiMerge).
""")
code("""
yas = Xh["age_days"].to_numpy(float)
YONTEM = {"equal-width": "esit_genislik", "equal-frequency": "esit_frekans", "decision tree": "karar_agaci", "ChiMerge": "chimerge"}
print("Yaşta benzersiz değer sayısı (ChiMerge'in başlangıç aralığı sayısı):", len(np.unique(yas)))
ozet_bin, dagilimlar = [], {}
for ad, kod in YONTEM.items():
    a = YasAyristirici(kod, k=10).fit(yas.reshape(-1, 1), y)
    no = a.transform(yas.reshape(-1, 1)).ravel()
    kenar = [-np.inf] + a.sinirlar_.tolist() + [np.inf]
    assert (pd.cut(yas, kenar, labels=False, right=True) == no).all()      # pandas.cut ile aynı atama
    t = pd.DataFrame({"yas": yas, "bin": no, "target": y.to_numpy()})
    tablo = t.groupby("bin").yas.agg(["size", "min", "max"]).rename(columns={"size": "kayit", "min": "min_gun", "max": "max_gun"})
    oran = (pd.crosstab(t.bin, t.target, normalize="index") * 100).reindex(columns=SINIFLAR).round(1)
    tablo = tablo.join(oran); dagilimlar[ad] = tablo
    ozet_bin.append((ad, len(tablo), int(tablo.kayit.max()), int(tablo.kayit.min()), round(tablo.kayit.max()/len(yas)*100, 1),
                     ", ".join(f"{v:g}" for v in a.sinirlar_)))
    print(f"\\n--- {ad} (bütün eğitimde öğrenilen sınırlar; açıklama için) ---"); print(tablo.to_string())
    kaydet(tablo, f"stage6b_bins_{kod}.csv", index=True)
ozet_bin = pd.DataFrame(ozet_bin, columns=["yontem", "bin_sayisi", "en_buyuk_bin", "en_kucuk_bin", "en_buyuk_bin_%", "sinirlar_gun"])
print(); print(ozet_bin.to_string(index=False)); kaydet(ozet_bin, "stage6b_bin_summary.csv")
fig, eksen = plt.subplots(2, 2, figsize=(18, 9))
for ax, (ad, t) in zip(eksen.ravel(), dagilimlar.items()):
    etiket = [f"{int(a)}–{int(b)}" if a != b else f"{int(a)}" for a, b in zip(t.min_gun, t.max_gun)]
    ax.bar(etiket, t.kayit, color="#4C72B0")
    ax.bar_label(ax.containers[0], labels=[f"{v:,}" for v in t.kayit], fontsize=8)
    ax.set_title(ad); ax.tick_params(axis="x", rotation=45, labelsize=8); ax.set_ylabel("kayıt"); ax.set_xlabel("yaş aralığı (gün)")
fig.suptitle("Yaş ayrıklaştırma yöntemleri: aralık başına kayıt (eğitim)"); fig.tight_layout()
g.bitir(fig, FIGURES / "stage6b_02_discretization_bins.png")
""")
md("""
### ChiMerge'in ilk adımı (elle anlatım için)
Komşu iki yaş değerinin sınıf sayılarından ki-kare hesaplanır. **En küçük ki-kare** = dağılımları en benzer çift = ilk birleşecek çift.
""")
code("""
ct = pd.crosstab(yas, y.to_numpy()).sort_index().reindex(columns=SINIFLAR, fill_value=0)
k2 = pd.DataFrame([(ct.index[i], ct.index[i+1], kikare_komsu(ct.iloc[i].to_numpy(), ct.iloc[i+1].to_numpy())) for i in range(len(ct)-1)],
                  columns=["deger_1", "deger_2", "ki_kare"])
ilk = k2.loc[k2.ki_kare.idxmin()]
print(f"İlk birleşecek çift: {ilk.deger_1:g} ve {ilk.deger_2:g} gün (ki-kare = {ilk.ki_kare:.4f})")
print(ct.loc[[ilk.deger_1, ilk.deger_2]].to_string())
""")
code("""
ayr = {"sürekli yaş": calistir("2_ayriklastirma", "sürekli yaş", pipe(olcekleyici=secilen_olcek()))}
for ad, kod in YONTEM.items():
    ayr[ad] = calistir("2_ayriklastirma", ad, pipe(olcekleyici=secilen_olcek(), yas_ayristirici=YasAyristirici(kod, k=10)))
karsilastir("2_ayriklastirma", ayr["sürekli yaş"], [ayr[k] for k in YONTEM])
adaylar = [ayr[k] for k in YONTEM]
en = max(adaylar, key=lambda a: a["macro_f1_ort"]); s0 = ayr["sürekli yaş"]
if en["macro_f1_ort"] - s0["macro_f1_ort"] > max(en["macro_f1_std"], s0["macro_f1_std"]):
    d_sec, neden = en, "sürekli yaştan std'den fazla iyi"
else:
    d_sec, neden = s0, "hiçbir yöntem sürekli yaştan std'den fazla iyi değil → sürekli yaş"
print("\\nKARAR [ayrıklaştırma]:", d_sec["secenek"], "|", neden)
kararlar.append({"adim": "yaş ayrıklaştırma", "secilen": d_sec["secenek"], "neden": neden, "macro_f1": d_sec["macro_f1_ort"], "bal_acc": d_sec["bal_acc_ort"]})
SECILEN_BIN = None if d_sec["secenek"] == "sürekli yaş" else YONTEM[d_sec["secenek"]]
def secilen_bin():
    return None if SECILEN_BIN is None else YasAyristirici(SECILEN_BIN, k=10)
""")
md("""
### Kazanç hangi sınıftan geliyor?
Sınıf bazında F1'i ve her sınıfın Macro F1 farkına katkısını (sınıf F1 farkı / 5) gösteriyoruz. Ayrıca çok az tahmin edilen `Other` hariç 4 sınıfın ortalamasını kontrol ediyoruz. Macro F1'de her sınıf eşit ağırlıklı olduğu için nadir bir sınıftaki birkaç tahmin ortalamayı oynatabilir.
""")
code("""
sinif_f1 = pd.DataFrame({k: [ayr[k]["t"][f"f1|{s}"].mean() for s in SINIFLAR] for k in ayr}, index=SINIFLAR)
print("Sınıf bazında F1 (CV ortalaması):"); print(sinif_f1.round(4).to_string())
katki = sinif_f1.sub(sinif_f1["sürekli yaş"], axis=0).drop(columns="sürekli yaş") / 5
print("\\nMacro F1 farkına sınıf katkısı (sürekli yaşa göre):"); print(katki.round(4).to_string())
dort_sinif = lambda a: a["t"][[f"f1|{s}" for s in SINIFLAR[:4]]].mean(axis=1).to_numpy()
print("\\nOther HARİÇ 4 sınıfın Macro F1 farkı (kat bazında):")
for k in YONTEM:
    f_ = dort_sinif(ayr[k]) - dort_sinif(ayr["sürekli yaş"])
    print(f"  {k:16s}: ortalama {f_.mean():+.4f} | katlar {np.round(f_, 4).tolist()}")
ft = ayr["decision tree"]["t"].macro_f1.to_numpy() - ayr["ChiMerge"]["t"].macro_f1.to_numpy()
print(f"\\ndecision tree − ChiMerge: ortalama {ft.mean():+.4f} | katlar {np.round(ft, 4).tolist()}")
kaydet(sinif_f1.round(5), "stage6b_discretization_class_f1.csv", index=True)
""")
yorum("2")

md("""
---
# 3. Düzleştirme (Smoothing) – gösterim
Düzleştirme yalnızca **yöntemi göstermek** için uygulanır; modele girmez.

1. Değerler sıralanır.
2. **Eşit derinlikte** (equal-depth) binlere ayrılır.
3. Her değer: **bin ortalaması**, **bin medyanı** veya **en yakın bin sınırı** (eşitlikte alt sınır) ile değiştirilir.

Konu: Smoothing by Bin Means / Bin Medians / Bin Boundaries.
""")
md("""
### 3a. Elle takip edilebilir örnek: 15 gerçek yaş, 3 bin (her binde 5 değer)
""")
code("""
yas_egitim = Xh["age_days"]
orn = np.sort(yas_egitim.sample(15, random_state=RANDOM_STATE).to_numpy())
bin_no = np.repeat([1, 2, 3], 5)
tablo = pd.DataFrame({"bin": bin_no, "yas_sirali": orn.astype(int),
                      "bin_ortalamasi": duzlestir(orn, bin_no, "ortalama").round(1),
                      "bin_medyani": duzlestir(orn, bin_no, "medyan"),
                      "bin_siniri": duzlestir(orn, bin_no, "sinir").astype(int)})
print(tablo.to_string(index=False)); kaydet(tablo, "stage6b_smoothing_example.csv")
for b in [1, 2, 3]:
    v = orn[bin_no == b].astype(int)
    print(f"Bin {b}: {v.tolist()} | ortalama = {v.sum()}/5 = {v.mean():.1f} | medyan = {int(np.median(v))} | sınırlar = {v.min()}, {v.max()}")
""")
md("""
### 3b. Bütün eğitim yaşları: 10 eşit derinlikli bin
""")
code("""
sirali = np.sort(yas_egitim.to_numpy(float))
no10 = np.arange(len(sirali)) * 10 // len(sirali)
sonuc = {"ham": sirali}
for ad, k_ in [("bin ortalaması", "ortalama"), ("bin medyanı", "medyan"), ("bin sınırı", "sinir")]:
    sonuc[ad] = duzlestir(sirali, no10, k_)
ozet_d = pd.DataFrame({ad: {"benzersiz_deger": len(np.unique(v)), "ortalama": v.mean(), "std": v.std(ddof=1),
                            "ort_mutlak_degisim": np.abs(v - sirali).mean(), "max_mutlak_degisim": np.abs(v - sirali).max()}
                       for ad, v in sonuc.items()}).T
print(ozet_d.round(2).to_string()); kaydet(ozet_d.round(4), "stage6b_smoothing_summary.csv", index=True)
bolunen = pd.DataFrame({"v": sirali, "b": no10}).groupby("v").b.nunique()
print(f"\\nSıraya dayalı eşit derinlik yüzünden birden fazla bine bölünen yaş değeri sayısı: {(bolunen > 1).sum()} (değerler: {[int(v) for v in bolunen[bolunen > 1].index]})")
fig, eksen = plt.subplots(1, 4, figsize=(22, 4.8), sharey=True)
for ax, (ad, v) in zip(eksen, sonuc.items()):
    ax.plot(sirali, color="#BBBBBB", linewidth=3, label="ham"); ax.plot(v, color="#D55E00", linewidth=1.2, label=ad)
    ax.set_title(ad); ax.set_xlabel("sıralı kayıt"); ax.set_yscale("symlog", linthresh=30); ax.legend(loc="upper left")
eksen[0].set_ylabel("yaş (gün, symlog ölçek)")
fig.suptitle("Yaş düzleştirme: 10 eşit derinlikli bin (eğitim)"); fig.tight_layout()
g.bitir(fig, FIGURES / "stage6b_03_smoothing.png")
""")
yorum("3")

md("""
---
# 4. Sınıf dengesizliği: random oversampling ve undersampling
- **Oversampling:** azınlık sınıflarının kayıtları **tekrarlanarak** en kalabalık sınıfın sayısına çıkarılır.
- **Undersampling:** bütün sınıflar **en küçük sınıfın** sayısına indirilir (kayıt silinir).

`imbalanced-learn` Pipeline'ı örnekleyiciyi **yalnızca `fit` sırasında** çalıştırır: doğrulama katına hiç dokunulmaz. Aşağıda bunu sayılarla doğruluyoruz.
Sıra: hazırlık → encoding/ölçekleme (dengesiz eğitim katından öğrenilir) → örnekleme → model.

Bunlar veri düzeyinde ön işlemedir. `class_weight="balanced"` model parametresini değiştirdiği için burada **yok** (6C'de ayrı ek deney).

Konu: Imbalanced Data / Sampling (with and without replacement).
""")
code("""
def dpipe(ornekleyici=None):
    return pipe(olcekleyici=secilen_olcek(), yas_ayristirici=secilen_bin(), ornekleyici=ornekleyici)
den = {"dengeleme yok": calistir("4_dengeleme", "dengeleme yok", dpipe()),
       "random oversampling": calistir("4_dengeleme", "random oversampling", dpipe(RandomOverSampler(random_state=RANDOM_STATE))),
       "random undersampling": calistir("4_dengeleme", "random undersampling", dpipe(RandomUnderSampler(random_state=RANDOM_STATE)))}

# doğrulama katları her yöntemde birebir aynı mı?
for k in ["random oversampling", "random undersampling"]:
    assert den[k]["t"].dogrulama_sinif_sayilari.tolist() == den["dengeleme yok"]["t"].dogrulama_sinif_sayilari.tolist()
    assert den[k]["t"].dogrulama_satiri.tolist() == den["dengeleme yok"]["t"].dogrulama_satiri.tolist()
print("Doğrulama katlarının satır ve sınıf sayıları üç yöntemde de aynı.\\n")
satirlar = []
for ad, a in den.items():
    for r in a["t"].itertuples():
        satirlar.append({"yontem": ad, "kat": r.kat, "veri": "eğitim (modelin gördüğü)", **dict(zip(SINIFLAR, r.egitim_sinif_sayilari))})
        satirlar.append({"yontem": ad, "kat": r.kat, "veri": "doğrulama", **dict(zip(SINIFLAR, r.dogrulama_sinif_sayilari))})
sayilar = pd.DataFrame(satirlar); kaydet(sayilar, "stage6b_resampling_class_counts.csv")
print("1. kat örneği:"); print(sayilar[sayilar.kat == 1].drop(columns="kat").to_string(index=False))
""")
code("""
_ = karsilastir("4_dengeleme", den["dengeleme yok"], [den["random oversampling"], den["random undersampling"]])
""")
md("""
### 4a. Bütün metrikler yan yana (CV ortalaması ± std)
""")
code("""
sira = [("accuracy", "genel"), ("balanced_accuracy", "genel"), ("precision", "macro"), ("recall", "macro"), ("f1", "macro"), ("roc_auc_ovr", "macro")]
sira += [(m, s) for m in ["recall", "precision", "f1", "roc_auc_ovr"] for s in SINIFLAR]
tum = []
for m, s in sira:
    satir = {"metrik": m, "sinif": s}
    for ad, a in den.items():
        v = a["t"][f"{m}|{s}"]
        satir[ad] = f"{v.mean():.4f} ± {v.std(ddof=1):.4f}"
    for ad in ["random oversampling", "random undersampling"]:
        v, t0 = den[ad]["t"][f"{m}|{s}"], den["dengeleme yok"]["t"][f"{m}|{s}"]
        fark = v.mean() - t0.mean(); esik = max(v.std(ddof=1), t0.std(ddof=1))
        satir[ad.split()[1] + "_sonuc"] = "fark yok" if abs(fark) <= esik else ("↑" if fark > 0 else "↓")
    tum.append(satir)
tum = pd.DataFrame(tum); print(tum.to_string(index=False)); kaydet(tum, "stage6b_imbalance_all_metrics.csv")
""")
md("""
### 4b. Sınıf bazında recall ve confusion matrix
5 katın doğrulama tahminlerini toplayıp (her eğitim kaydı bir kez) karşılaştırıyoruz.
""")
code("""
cm = {ad: np.array(a["t"].confusion.tolist()).sum(axis=0).reshape(5, 5) for ad, a in den.items()}
fig, eksen = plt.subplots(1, 3, figsize=(25, 6.5))
for ax, (ad, m) in zip(eksen, cm.items()):
    sns.heatmap(m / m.sum(axis=1, keepdims=True), annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1,
                xticklabels=SINIFLAR, yticklabels=SINIFLAR, ax=ax)
    ax.set_title(ad); ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek"); ax.tick_params(axis="x", rotation=30); ax.tick_params(axis="y", rotation=0)
fig.suptitle("CV doğrulama confusion matrix (satır yüzdesi; köşegen = recall)"); fig.tight_layout()
g.bitir(fig, FIGURES / "stage6b_04_imbalance_confusion.png")

tahmin = pd.DataFrame({ad: m.sum(axis=0) for ad, m in cm.items()}, index=SINIFLAR)
tahmin.insert(0, "gercek_sayi", cm["dengeleme yok"].sum(axis=1))
print("Her sınıfın kaç kez TAHMİN edildiği:"); print(tahmin.to_string()); kaydet(tahmin, "stage6b_imbalance_prediction_counts.csv", index=True)

fig, eksen = plt.subplots(1, 2, figsize=(20, 5.5))
genel = pd.DataFrame({ad: {n: a["t"][f"{m}|{s}"].mean() for n, (m, s) in
        {"Accuracy": ("accuracy","genel"), "Balanced Acc.": ("balanced_accuracy","genel"), "Macro Precision": ("precision","macro"),
         "Macro F1": ("f1","macro"), "Macro AUC": ("roc_auc_ovr","macro")}.items()} for ad, a in den.items()})
genel.plot.bar(ax=eksen[0], rot=0, color=["#4C72B0", "#E69F00", "#009E73"]); eksen[0].set_title("Genel metrikler"); eksen[0].set_ylim(0, 1)
rec = pd.DataFrame({ad: [a["t"][f"recall|{s}"].mean() for s in SINIFLAR] for ad, a in den.items()}, index=SINIFLAR)
rec.plot.bar(ax=eksen[1], rot=0, color=["#4C72B0", "#E69F00", "#009E73"]); eksen[1].set_title("Sınıf bazında recall"); eksen[1].set_ylim(0, 1)
for ax in eksen:
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
fig.suptitle("Dengeleme ödünleşimi (CV ortalaması)"); fig.tight_layout()
g.bitir(fig, FIGURES / "stage6b_05_imbalance_tradeoff.png")

t0 = den["dengeleme yok"]
adaylar = [den["random oversampling"], den["random undersampling"]]
iyiler = [a for a in adaylar if a["macro_f1_ort"] - t0["macro_f1_ort"] > max(a["macro_f1_std"], t0["macro_f1_std"])]
if iyiler:
    o_sec, neden = max(iyiler, key=lambda a: a["macro_f1_ort"]), "Macro F1'de dengelemesizden std'den fazla iyi"
else:
    o_sec, neden = t0, "Macro F1'de dengelemesizden std'den fazla iyi yöntem yok → dengeleme yok"
print("\\nKARAR [dengeleme]:", o_sec["secenek"], "|", neden)
for a in adaylar:
    fb = a["bal_acc_ort"] - t0["bal_acc_ort"]; eb = max(a["bal_acc_std"], t0["bal_acc_std"])
    print(f"  {a['secenek']}: Balanced Acc. farkı {fb:+.4f} (eşik {eb:.4f}) | Macro F1 farkı {a['macro_f1_ort']-t0['macro_f1_ort']:+.4f} | Accuracy farkı {a['accuracy_ort']-t0['accuracy_ort']:+.4f}")
kararlar.append({"adim": "dengeleme", "secilen": o_sec["secenek"], "neden": neden, "macro_f1": o_sec["macro_f1_ort"], "bal_acc": o_sec["bal_acc_ort"]})
""")
yorum("4")

md("""
---
# 5. 6B sonucu
Kararları, kat bazında bütün sonuçları (her katın `n_iter` değeri dahil) ve 6C'nin kullanacağı yapılandırmayı kaydediyoruz.
""")
code("""
hepsi = pd.concat(tum_katlar, ignore_index=True)
cikti = hepsi.copy()
for s in ["confusion", "egitim_sinif_sayilari", "dogrulama_sinif_sayilari"]:
    cikti[s] = cikti[s].map(json.dumps)
kaydet(cikti, "stage6b_cv_all_folds.csv")
kd = pd.DataFrame(kararlar); print(kd.round(4).to_string(index=False)); kaydet(kd, "stage6b_decisions.csv")
print("\\nToplam seçenek:", hepsi.groupby(["adim", "secenek"]).ngroups, "| model eğitimi:", len(hepsi), "| yakınsamayan kat:", int((~hepsi.yakinsadi).sum()))
print("\\nKat bazında n_iter:")
print(hepsi.pivot_table(index=["adim", "secenek"], columns="kat", values="iterasyon", sort=False).astype(int).to_string())
config = {**cfg, "normalizasyon": SECILEN_OLCEK_ADI, "yas_ayristirma": SECILEN_BIN,
          "dengeleme": None if o_sec is t0 else o_sec["secenek"]}
config.pop("gecici_olcekleme", None)
(RESULTS / "stage6b_chosen_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
print(); print(json.dumps(config, ensure_ascii=False, indent=2))
""")
yorum("son")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı; yorum:", len(YORUM))
