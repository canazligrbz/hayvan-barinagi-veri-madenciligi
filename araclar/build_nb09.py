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
# Aşama 6C – İndirgeme, Özellik Seçimi ve Final Deney II

## Protokol
- **Bölüm 0–5 yalnızca eğitim verisiyle** çalışır. Aynı 5 gruplu kat. Veriden öğrenen her şey pipeline içinde, katın eğitim kısmında fit edilir.
- Bölüm 5'in sonunda **bütün seçimler dosyaya kilitlenir**. Test verisi **ancak bundan sonra** yüklenir. Test sonuçlarına bakarak hiçbir seçim değiştirilmez.
- Model parametreleri Deney I ile aynı.

## Seçim kuralları (6C sonuçları görülmeden önce yazıldı)
| Karar | Kural |
|---|---|
| Özellik seçimi | Bir alt küme final'e **ancak** 6B yapılandırmasından Macro F1'de std'den fazla iyiyse girer. Değilse tam küme kalır; std içinde kalan en küçük alt küme ayrıca raporlanır. |
| Boyut indirgeme | Aynı kural. |
| Veri indirgeme | Yalnızca gösterim; final model eğitimin %100'ünü kullanır. |
| Ek deney tablosundaki "+Özellik seçimi" satırı | Küçültülmüş adaylar içinde en yüksek CV ortalamalı olan (final'e girmese de) |
| "+Boyut indirgeme" satırı | Onun üzerine eklenen SVD'lerde en yüksek CV ortalamalı olan |
""")

md("""
## 0. Hazırlık
**Sayısal tekrar üretilebilirlik:** bütün CV'lerde her paralel işçinin BLAS iş parçacığı sayısı **3'e sabittir** (`src/degerlendirme.py`).
Bu aşamanın ilk çalıştırmasında yeniden üretim kontrolü bir fark yakaladı: iş parçacığı sayısı 1 olunca `+ Temizleme` adımının CV Macro F1'i 0,456204 yerine 0,456358 çıkıyordu (ölçüldü; 3 iş parçacığıyla 5 veya 10 paralel iş aynı sonucu veriyor).
Test tahminleri ana süreçte, varsayılan iş parçacığıyla yapılır (Deney I ile aynı ortam). Başka bir bilgisayarda 4. ondalık düzeyinde farklar görülebilir.
""")
code("""
import sys, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.over_sampling import RandomOverSampler

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
import grafikler as g
from ortak import SINIFLAR, RANDOM_STATE, MODEL_PARAMETRELERI, model_olustur, metrikleri_hesapla
from ozellikler import ziyaret_numarasi_ekle, yas_gune_cevir
from onisleme import temel_ozellikler, Hazirlayici, pipeline_kur
from donusturme import YasAyristirici
from degerlendirme import katlari_olustur, cv_degerlendir, ozetle
from indirgeme import GRUPLAR, TUM_GRUPLAR, grup_pipeline, chi2_pipeline, svd_ekle, cv_coklu, egit_ve_uygula, kume_bootstrap

RAW, PROCESSED, RESULTS, FIGURES = KOK/"data"/"raw", KOK/"data"/"processed", KOK/"results", KOK/"figures"
pd.set_option("display.width", 240); pd.set_option("display.max_columns", None)
print("Python:", sys.executable); print("Model parametreleri:", MODEL_PARAMETRELERI)
def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")

def veri_oku(bolum):
    veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
    ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
    d = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == bolum, "visit_id"])].reset_index(drop=True)
    return ziyaret_numarasi_ekle(d, RAW / "intakes.csv")

egitim = veri_oku("train")
X, y, gruplar = temel_ozellikler(egitim), egitim["target"], egitim["animal_id"]
katlar = katlari_olustur(X, y, gruplar)
cfg = json.loads((RESULTS / "stage6b_chosen_config.json").read_text(encoding="utf-8"))
AYAR = cfg["hazirlik"]
assert cfg["normalizasyon"] == "z-score" and cfg["yas_ayristirma"] == "karar_agaci" and cfg["dengeleme"] is None

def b6_pipeline():
    return pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"],
                        yas_ayristirici=YasAyristirici("karar_agaci", k=10), **AYAR)

onceki = pd.read_csv(RESULTS / "stage6b_cv_all_folds.csv")
onceki = onceki[(onceki.adim == "2_ayriklastirma") & (onceki.secenek == "decision tree")].sort_values("kat")
b6 = cv_degerlendir(b6_pipeline(), X, y, katlar)
assert np.allclose(b6.macro_f1.to_numpy(), onceki.macro_f1.to_numpy(), atol=1e-9)
assert np.allclose(cv_degerlendir(grup_pipeline(TUM_GRUPLAR, AYAR), X, y, katlar).macro_f1.to_numpy(), b6.macro_f1.to_numpy(), atol=1e-9)
print("Eğitim:", len(X), "| 6B kat sonuçları birebir yeniden üretildi:", np.round(b6.macro_f1.to_numpy(), 4))
""")

md("""
## 0b. Sızıntı kontrolü: denetimli ayrıklaştırma yalnızca katın eğitim kısmından mı öğreniyor?
Decision tree ve ChiMerge **hedefi kullanır**. Sınırlar bütün veriden öğrenilseydi doğrulama etiketleri sızardı. Üç test:

1. **Bağımsız hesap:** her katın pipeline'ındaki sınırlar, yalnızca o katın eğitim satırlarıyla ayrıca hesaplanan sınırlarla aynı mı? `fit` kaç satır gördü?
2. **Doğrulamayı boz:** doğrulama satırlarının yaşlarını ve etiketlerini rastgele karıştırınca sınırlar **değişmemeli**.
3. **Testin duyarlılığı:** eğitim etiketlerini karıştırınca sınırlar **değişmeli**; yoksa 2. test bir şey kanıtlamazdı.

Konu: Data Leakage önleme.
""")
code("""
def sinirlar(model):
    return model.named_steps["sutunlar"].named_transformers_["yas_bin"].named_steps["ayristir"]

satirlar = []
rng = np.random.default_rng(RANDOM_STATE)
for ad, yontem in [("decision tree", "karar_agaci"), ("ChiMerge", "chimerge")]:
    p = pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"], yas_ayristirici=YasAyristirici(yontem, k=10), **AYAR)
    for k, (tr, va) in enumerate(katlar, 1):
        a = sinirlar(clone(p).fit(X.iloc[tr], y.iloc[tr]))
        # 1) bağımsız hesap
        h = Hazirlayici(**AYAR).fit(X.iloc[tr])
        bagimsiz = YasAyristirici(yontem, k=10).fit(h.transform(X.iloc[tr])[["age_days"]], y.iloc[tr])
        t1 = np.array_equal(a.sinirlar_, bagimsiz.sinirlar_) and a.n_fit_ == len(tr)
        # 2) doğrulama satırlarının yaşı ve etiketi karıştırılır
        X2, y2 = X.copy(), y.copy()
        sira = rng.permutation(va)
        X2.iloc[va, X2.columns.get_loc("age_days")] = X["age_days"].to_numpy()[sira]
        y2.iloc[va] = y.to_numpy()[sira]
        t2 = np.array_equal(sinirlar(clone(p).fit(X2.iloc[tr], y2.iloc[tr])).sinirlar_, a.sinirlar_)
        # 3) eğitim etiketleri karıştırılır
        y3 = y.copy(); y3.iloc[tr] = y.to_numpy()[rng.permutation(tr)]
        t3 = not np.array_equal(sinirlar(clone(p).fit(X.iloc[tr], y3.iloc[tr])).sinirlar_, a.sinirlar_)
        satirlar.append({"yontem": ad, "kat": k, "egitim_satiri": len(tr), "fit_gordugu_satir": a.n_fit_,
                         "1_bagimsiz_hesapla_ayni": t1, "2_dogrulama_bozulunca_degismedi": t2,
                         "3_egitim_etiketi_bozulunca_degisti": t3, "sinirlar_gun": ", ".join(f"{v:g}" for v in a.sinirlar_)})
    tam = sinirlar(clone(p).fit(X, y))
    satirlar.append({"yontem": ad, "kat": "tüm eğitim", "egitim_satiri": len(X), "fit_gordugu_satir": tam.n_fit_,
                     "sinirlar_gun": ", ".join(f"{v:g}" for v in tam.sinirlar_)})
kontrol = pd.DataFrame(satirlar)
print(kontrol.fillna("-").to_string(index=False)); kaydet(kontrol, "stage6c_leakage_check_discretization.csv")
kk = kontrol[kontrol.kat != "tüm eğitim"]
assert kk[["1_bagimsiz_hesapla_ayni", "2_dogrulama_bozulunca_degismedi", "3_egitim_etiketi_bozulunca_degisti"]].astype(bool).all().all()
for ad in ["decision tree", "ChiMerge"]:
    print(f"{ad}: 5 katta {kk[kk.yontem == ad].sinirlar_gun.nunique()} FARKLI sınır kümesi")
print("\\nBÜTÜN KONTROLLER GEÇTİ: sınırlar her katta yalnızca o katın eğitim kısmından öğreniliyor.")
""")
yorum("0b")

code("""
std0 = b6.macro_f1.std(ddof=1)
def satir(ad, t, **ek):
    return {"secenek": ad, **ek, "macro_f1_ort": t.macro_f1.mean(), "macro_f1_std": t.macro_f1.std(ddof=1),
            "bal_acc_ort": t.balanced_accuracy.mean(), "bal_acc_std": t.balanced_accuracy.std(ddof=1),
            "accuracy_ort": t.accuracy.mean(), "sutun": int(round(t.sutun_sayisi.mean())),
            "yakinsadi": bool(t.yakinsadi.all()), "max_iter": int(t.iterasyon.max())}
def karar_sutunu(tablo):
    fark = tablo.macro_f1_ort - b6.macro_f1.mean()
    esik = np.maximum(tablo.macro_f1_std, std0)
    tablo["fark_6B"] = fark; tablo["esik_std"] = esik
    tablo["sonuc"] = np.where(fark.abs() <= esik, "fark yok", np.where(fark > 0, "daha iyi", "daha kötü"))
    return tablo
cv_tum = {"6B (tam küme)": b6}
""")

md("""
---
# 1. Özellik seçimi
## 1a. Chi-square ile SelectKBest (filtre yöntemi)
Her one-hot sütununun hedefle chi-square skoru **katın eğitim kısmında** hesaplanır ve en yüksek `k` sütun tutulur.

Chi-square negatif değer kabul etmez. Bu yüzden seçim yalnızca one-hot, yaş aralığı ve ikili sütunlara uygulanır; z-score'lu 8 sürekli sütun aynen geçer (toplam sütun = k + 8).

Konu: Feature Selection – Filter (Chi-Square).
""")
code("""
K_DEGERLERI = [25, 50, 100, 150]
chi = cv_coklu({f"chi2 k={k}": chi2_pipeline(cfg, AYAR, k) for k in K_DEGERLERI}, X, y, katlar)
cv_tum.update(chi)
chi_tablo = karar_sutunu(pd.DataFrame([satir("6B (tam küme)", b6)] + [satir(a, t) for a, t in chi.items()]))
print(chi_tablo.round(4).to_string(index=False)); kaydet(chi_tablo, "stage6c_cv_chi2.csv")

# hangi sütunlar yüksek skorlu? (bütün eğitimde, yalnızca açıklama için)
m = chi2_pipeline(cfg, AYAR, 25).fit(X, y)
secim = m.named_steps["sutunlar"].named_transformers_["secim"]
adlar = secim.named_steps["kodla"].get_feature_names_out()
skor = pd.DataFrame({"sutun": adlar, "chi2": secim.named_steps["chi2"].scores_, "secildi_k25": secim.named_steps["chi2"].get_support()})
skor = skor.sort_values("chi2", ascending=False)
print("\\nAday sütun sayısı:", len(skor)); print("En yüksek 25 skor:"); print(skor.head(25).round(0).to_string(index=False))
kaydet(skor, "stage6c_chi2_scores.csv")
""")
yorum("1a")

md("""
## 1b. Forward selection ve backward elimination (grup düzeyinde, wrapper yöntemi)
One-hot sütunları değil **14 özgün özellik grubu** eklenir/çıkarılır.
- **Forward:** boş kümeden başlar; her adımda CV Macro F1'i en yüksek yapan grup eklenir.
- **Backward:** 14 gruptan başlar; her adımda çıkarılınca CV Macro F1 en yüksek kalan grup atılır.

Yolun tamamı çalıştırılır. Her model yalnızca katın eğitim kısmında fit edilir. Ancak grup **seçimi** CV skoruna baktığı için seçilen alt kümenin CV skoru **iyimser** olabilir.

Konu: Forward Feature Selection / Backward Feature Elimination / Attribute Subset Selection.
""")
code("""
onbellek = {frozenset(TUM_GRUPLAR): b6}
def degerlendir_kumeler(kumeler):
    yeni = {" | ".join(sorted(s)): s for s in kumeler if frozenset(s) not in onbellek}
    if yeni:
        sonuc = cv_coklu({ad: grup_pipeline(s, AYAR) for ad, s in yeni.items()}, X, y, katlar)
        for ad, s in yeni.items():
            onbellek[frozenset(s)] = sonuc[ad]
    return [onbellek[frozenset(s)] for s in kumeler]

def arama(yon):
    mevcut = [] if yon == "forward" else list(TUM_GRUPLAR)
    yol = []
    if yon == "backward":
        yol.append((0, "(tam küme)", list(mevcut), b6))
    adim = 0
    while (len(mevcut) < len(TUM_GRUPLAR)) if yon == "forward" else (len(mevcut) > 1):
        adim += 1
        adaylar = [gr for gr in TUM_GRUPLAR if (gr not in mevcut) == (yon == "forward")]
        kumeler = [mevcut + [gr] if yon == "forward" else [x for x in mevcut if x != gr] for gr in adaylar]
        sonuc = degerlendir_kumeler(kumeler)
        i = int(np.argmax([t.macro_f1.mean() for t in sonuc]))
        mevcut = kumeler[i]
        yol.append((adim, ("+ " if yon == "forward" else "− ") + adaylar[i], list(mevcut), sonuc[i]))
    return yol

t0 = time.perf_counter()
yollar = {yon: arama(yon) for yon in ["forward", "backward"]}
print(f"Değerlendirilen farklı grup kümesi: {len(onbellek)} | model eğitimi: {len(onbellek)*5} | süre: {(time.perf_counter()-t0)/60:.1f} dk")
yol_tablolari = {}
for yon, yol in yollar.items():
    t = karar_sutunu(pd.DataFrame([satir(f"{yon} adım {a}", s, islem=islem, grup_sayisi=len(k), gruplar=", ".join(x for x in TUM_GRUPLAR if x in k))
                                   for a, islem, k, s in yol]))
    yol_tablolari[yon] = t
    print(f"\\n--- {yon.upper()} ---")
    print(t[["islem", "grup_sayisi", "sutun", "macro_f1_ort", "macro_f1_std", "bal_acc_ort", "fark_6B", "sonuc"]].round(4).to_string(index=False))
    kaydet(t, f"stage6c_cv_{yon}.csv")

fig, ax = plt.subplots(figsize=(13, 6))
for yon, renk in [("forward", "#0072B2"), ("backward", "#D55E00")]:
    t = yol_tablolari[yon].sort_values("grup_sayisi")
    ax.errorbar(t.grup_sayisi, t.macro_f1_ort, yerr=t.macro_f1_std, marker="o", color=renk, label=yon, capsize=3)
ax.axhline(b6.macro_f1.mean(), color="black", linestyle="--", label="tam küme (14 grup)")
ax.axhspan(b6.macro_f1.mean() - std0, b6.macro_f1.mean() + std0, color="gray", alpha=0.15, label="tam küme ± std")
ax.set_xticks(range(1, 15)); ax.set_xlabel("özellik grubu sayısı"); ax.set_ylabel("CV Macro F1 (± std)")
ax.set_title("Forward selection ve backward elimination yolları (eğitim, 5 katlı CV)"); ax.legend()
g.bitir(fig, FIGURES / "stage6c_01_feature_selection_paths.png")
""")
yorum("1b")
code("""
# final kuralı ve ek deney tablosundaki temsilci
adaylar = []
for k in K_DEGERLERI:
    ad = f"chi2 k={k}"
    adaylar.append({"ad": ad, "tur": "chi2", "k": k, "t": cv_tum[ad], "grup": None})
for yon, yol in yollar.items():
    for a, islem, kume, t in yol:
        if len(kume) < len(TUM_GRUPLAR):
            adaylar.append({"ad": f"{yon} ({len(kume)} grup)", "tur": "grup", "k": None, "t": t, "grup": [x for x in TUM_GRUPLAR if x in kume]})
fs_temsilci = max(adaylar, key=lambda a: a["t"].macro_f1.mean())
def std_ustu(a_t, taban_t):
    return a_t.macro_f1.mean() - taban_t.macro_f1.mean() > max(a_t.macro_f1.std(ddof=1), taban_t.macro_f1.std(ddof=1))
def std_icinde_veya_iyi(a_t):
    return b6.macro_f1.mean() - a_t.macro_f1.mean() <= max(a_t.macro_f1.std(ddof=1), std0)
fs_final = std_ustu(fs_temsilci["t"], b6)
kucukler = [a for a in adaylar if a["tur"] == "grup" and std_icinde_veya_iyi(a["t"])]
en_kucuk = min(kucukler, key=lambda a: (len(a["grup"]), -a["t"].macro_f1.mean())) if kucukler else None
print("Temsilci (küçültülmüş adaylar içinde en yüksek CV):", fs_temsilci["ad"], f"{fs_temsilci['t'].macro_f1.mean():.4f}",
      fs_temsilci["grup"] or "")
print("6B tam küme:", f"{b6.macro_f1.mean():.4f} ± {std0:.4f}")
print("KARAR [özellik seçimi final'e girer mi?]:", "EVET" if fs_final else "HAYIR (std'den fazla iyileşme yok)")
if en_kucuk:
    print(f"std içinde kalan en küçük grup alt kümesi: {len(en_kucuk['grup'])} grup, Macro F1 {en_kucuk['t'].macro_f1.mean():.4f}: {en_kucuk['grup']}")

def fs_pipeline():
    return chi2_pipeline(cfg, AYAR, fs_temsilci["k"]) if fs_temsilci["tur"] == "chi2" else grup_pipeline(fs_temsilci["grup"], AYAR)
""")

md("""
---
# 2. Boyut indirgeme
## 2a. TruncatedSVD (sparse veri için PCA)
Klasik PCA veriyi ortalar; bu, sparse matrisi yoğunlaştırır. **TruncatedSVD** ortalamadan çalışır ve sparse matrisle uygundur. "Açıklanan varyans" bu yöntemde sklearn'ün bileşen varyansı oranıdır.

SVD her katta yalnızca eğitim kısmında fit edilir.

Konu: Dimensionality Reduction – PCA / SVD.
""")
code("""
kodlu = Pipeline(b6_pipeline().steps[:-1])
Z = kodlu.fit_transform(X, y)
svd = TruncatedSVD(n_components=100, random_state=RANDOM_STATE).fit(Z)
kum = np.cumsum(svd.explained_variance_ratio_) * 100
N_DEGERLERI = [10, 25, 50, 100]
sparse_mb = (Z.data.nbytes + Z.indices.nbytes + Z.indptr.nbytes) / 1024**2
ev = pd.DataFrame([{"bilesen": n, "aciklanan_varyans_%": kum[n-1], "kaybedilen_%": 100 - kum[n-1], "sutun_once": Z.shape[1], "sutun_sonra": n,
                    "sutun_azalma_%": (1 - n / Z.shape[1]) * 100, "matris_MB_once_sparse": sparse_mb,
                    "matris_MB_sonra_dense": Z.shape[0] * n * 8 / 1024**2} for n in N_DEGERLERI])
print(ev.round(2).to_string(index=False)); kaydet(ev, "stage6c_svd_explained_variance.csv")
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(range(1, 101), kum, color="#0072B2")
for n in N_DEGERLERI:
    ax.plot(n, kum[n-1], "ro"); ax.annotate(f"{n}: %{kum[n-1]:.1f}", (n, kum[n-1]), textcoords="offset points", xytext=(4, -12))
ax.set_xlabel("bileşen sayısı"); ax.set_ylabel("kümülatif açıklanan varyans (%)"); ax.set_ylim(0, 102)
ax.set_title(f"TruncatedSVD: {Z.shape[1]} sütundan (eğitim, açıklama için bütün eğitimde fit)")
g.bitir(fig, FIGURES / "stage6c_02_svd_explained_variance.png")

sv = cv_coklu({f"SVD n={n}": svd_ekle(b6_pipeline(), n) for n in N_DEGERLERI}, X, y, katlar)
cv_tum.update(sv)
sv_tablo = karar_sutunu(pd.DataFrame([satir("6B (tam küme)", b6)] + [satir(a, t) for a, t in sv.items()]))
print(); print(sv_tablo.round(4).to_string(index=False)); kaydet(sv_tablo, "stage6c_cv_svd.csv")
""")
yorum("2a")

md("""
## 2b. Sayısal özelliklerde PCA
Önce 9 sayısal özelliğin tamamında (sürekli yaş dahil, z-score sonrası) açıklanan varyansı inceliyoruz. Modelde yaş ayrıklaştırıldığı için CV'de PCA diğer **8** sayısal sütuna uygulanır.
""")
code("""
Xh = Hazirlayici(**AYAR).fit(X).transform(X)
DOKUZ = ["age_days", "hour_sin", "hour_cos", "month_sin", "month_cos", "weekday_sin", "weekday_cos", "visit_number", "renk_sayisi"]
Z9 = StandardScaler().fit_transform(Xh[DOKUZ])
pca = PCA().fit(Z9)
pev = pd.DataFrame({"bilesen": [f"PC{i+1}" for i in range(9)], "varyans_%": pca.explained_variance_ratio_*100,
                    "kumulatif_%": np.cumsum(pca.explained_variance_ratio_)*100})
print(pev.round(2).to_string(index=False)); kaydet(pev, "stage6c_pca_numeric_variance.csv")
yuk = pd.DataFrame(pca.components_[:2].T, index=DOKUZ, columns=["PC1", "PC2"]); print(); print(yuk.round(3).to_string())
kaydet(yuk, "stage6c_pca_numeric_loadings.csv", index=True)

p2 = pca.transform(Z9)
ornek_i = pd.Series(np.arange(len(X))).groupby(y.to_numpy()).sample(frac=3000/len(X), random_state=RANDOM_STATE).sample(frac=1, random_state=RANDOM_STATE).to_numpy()
fig, eksen = plt.subplots(1, 3, figsize=(21, 5.5))
eksen[0].bar(pev.bilesen, pev["varyans_%"], color="#4C72B0"); eksen[0].plot(pev.bilesen, pev["kumulatif_%"], "o-", color="#D55E00"); eksen[0].set_title("Açıklanan varyans (çizgi: kümülatif)"); eksen[0].set_ylabel("%")
renk = pd.Series(y.to_numpy()[ornek_i]).map(g.SINIF_RENKLERI)
eksen[1].scatter(Z9[ornek_i, 0], Z9[ornek_i, 1], c=renk, s=6, alpha=0.4); eksen[1].set_title("PCA ÖNCESİ: yaş (z) – hour_sin (z)"); eksen[1].set_xlabel("age_days"); eksen[1].set_ylabel("hour_sin")
eksen[2].scatter(p2[ornek_i, 0], p2[ornek_i, 1], c=renk, s=6, alpha=0.4); eksen[2].set_title("PCA SONRASI: PC1 – PC2"); eksen[2].set_xlabel("PC1"); eksen[2].set_ylabel("PC2")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=g.SINIF_RENKLERI[s], label=s) for s in SINIFLAR], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05))
g.bitir(fig, FIGURES / "stage6c_03_pca_numeric.png")

SEKIZ = [s for s in cfg["sayisal"] if s != "age_days"]
pcs = {}
for n in [2, 4, 6, 8]:
    pcs[f"sayısal PCA n={n}"] = pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"], yas_ayristirici=YasAyristirici("karar_agaci", k=10),
                                            olcekleyici=Pipeline([("z", StandardScaler()), ("pca", PCA(n_components=n))]), **AYAR)
pcs = cv_coklu(pcs, X, y, katlar); cv_tum.update(pcs)
pc_tablo = karar_sutunu(pd.DataFrame([satir("6B (tam küme)", b6)] + [satir(a, t) for a, t in pcs.items()]))
print(); print(pc_tablo.round(4).to_string(index=False)); kaydet(pc_tablo, "stage6c_cv_pca_numeric.csv")
""")
yorum("2b")
md("""
### 2c. Ek deney tablosu için: seçilen alt küme üzerinde SVD
""")
code("""
svfs = cv_coklu({f"FS temsilcisi + SVD n={n}": svd_ekle(fs_pipeline(), n) for n in N_DEGERLERI
                 if n < fs_temsilci["t"].sutun_sayisi.min()}, X, y, katlar)
cv_tum.update(svfs)
t = karar_sutunu(pd.DataFrame([satir(a, tt) for a, tt in svfs.items()]))
print(t.round(4).to_string(index=False)); kaydet(t, "stage6c_cv_fs_plus_svd.csv")
svd_ad = max(svfs, key=lambda a: svfs[a].macro_f1.mean())
SVD_N = int(svd_ad.split("n=")[1])
adaylar_boyut = {**sv, **pcs}
boyut_en = max(adaylar_boyut, key=lambda a: adaylar_boyut[a].macro_f1.mean())
boyut_final = std_ustu(adaylar_boyut[boyut_en], b6) or std_ustu(svfs[svd_ad], b6)
print("\\n'+Boyut indirgeme' satırı:", svd_ad)
print("KARAR [boyut indirgeme final'e girer mi?]:", "EVET" if boyut_final else "HAYIR (std'den fazla iyileşme yok)")
""")

md("""
---
# 3. Veri indirgeme: tabakalı örnekleme
Her katın **eğitim kısmından** sınıf oranını koruyan, yerine koymadan (%10, %25, %50) örnek alınır; **doğrulama katı hiç değişmez**.

- **Performans:** paralel CV.
- **Süre:** neden analizinde güvenilir olsun diye **sıralı** (paralel olmadan) ölçülür.
- **İndirgeme oranı ve bilgi kaybı:** satır, MB, sınıf sayıları ve örnekte hiç kalmayan cins grubu sayısı.

Konu: Data Reduction – Stratified Sampling (SRSWOR within strata).
""")
code("""
def alt_ornek(tr, oran):
    if oran == 1.0:
        return tr
    secilen, _ = train_test_split(tr, train_size=oran, stratify=y.iloc[tr], random_state=RANDOM_STATE)
    return np.sort(secilen)

satirlar = []
for oran in [0.10, 0.25, 0.50, 1.0]:
    alt_katlar = [(alt_ornek(tr, oran), va) for tr, va in katlar]
    t = cv_degerlendir(b6_pipeline(), X, y, alt_katlar)
    sureler = [egit_ve_uygula(b6_pipeline(), X.iloc[tr], y.iloc[tr], X.iloc[va]) for tr, va in alt_katlar]   # sıralı
    tr0 = alt_katlar[0][0]
    h = Hazirlayici(**AYAR).fit(X.iloc[katlar[0][0]])
    kayip_cins = h.transform(X.iloc[katlar[0][0]]).cins_grubu.nunique() - h.transform(X.iloc[tr0]).cins_grubu.nunique()
    satirlar.append({**satir(f"%{int(oran*100)}", t),
                     "egitim_satiri(1.kat)": len(tr0), "indirgeme_%": (1 - len(tr0)/len(katlar[0][0]))*100,
                     "egitim_tablosu_MB": X.iloc[tr0].memory_usage(deep=True).sum()/1024**2,
                     "Other_kaydi(1.kat)": int((y.iloc[tr0] == "Other").sum()), "kaybolan_cins_grubu(1.kat)": int(kayip_cins),
                     "model_sn_sirali": np.mean([s["model_sn"] for s in sureler]), "toplam_sn_sirali": np.mean([s["hazirlik_sn"]+s["model_sn"] for s in sureler])})
    if oran < 1:
        cv_tum[f"veri %{int(oran*100)}"] = t
vi = karar_sutunu(pd.DataFrame(satirlar))
print(vi.round(3).T.to_string()); kaydet(vi, "stage6c_cv_data_reduction.csv")
fig, eksen = plt.subplots(1, 2, figsize=(16, 5))
eksen[0].errorbar(vi.secenek, vi.macro_f1_ort, yerr=vi.macro_f1_std, marker="o", capsize=4, label="Macro F1")
eksen[0].errorbar(vi.secenek, vi.bal_acc_ort, yerr=vi.bal_acc_std, marker="s", capsize=4, label="Balanced Acc.")
eksen[0].set_title("Eğitim verisi oranı → performans (CV)"); eksen[0].legend()
eksen[1].bar(vi.secenek, vi.toplam_sn_sirali, color="#999999", label="toplam"); eksen[1].bar(vi.secenek, vi.model_sn_sirali, color="#4C72B0", label="model")
eksen[1].set_title("Kat başına süre (sıralı ölçüm, sn)"); eksen[1].legend()
g.bitir(fig, FIGURES / "stage6c_04_data_reduction.png")
""")
yorum("3")

md("""
---
# 4. Veri küpü toplulaştırma (Data Cube Aggregation)
**Boyutlar:** tür × giriş tipi × yıl. **Ölçüler:** ziyaret sayısı ve sahiplendirme oranı (eğitim verisi, betimleme).

- **Roll-up:** bir boyutu kaldırarak daha kaba düzeye çıkmak.
- **Drill-down:** bir hücrenin ayrıntısına (yıl → ay) inmek.

2013 (Ekim–Aralık) ve 2025 (Ocak–Mayıs) **kısmi yıllardır**.

Konu: Data Cube Aggregation / Roll-Up / Drill-Down.
""")
code("""
kup_veri = egitim.assign(yil=egitim.intake_datetime.dt.year, ay=egitim.intake_datetime.dt.month, sahiplendirme=(egitim.target == "Adoption").astype(int))
def kup(boyutlar, d=kup_veri):
    t = d.groupby(boyutlar).agg(ziyaret=("visit_id", "size"), sahiplendirme=("sahiplendirme", "sum")).reset_index()
    t["sahiplendirme_%"] = (t.sahiplendirme / t.ziyaret * 100).round(1)
    return t
taban = kup(["animal_type", "intake_type", "yil"])
r1 = kup(["animal_type", "intake_type"]); r2 = kup(["animal_type"])
assert taban.ziyaret.sum() == r1.ziyaret.sum() == r2.ziyaret.sum() == len(egitim)
print(f"Temel küp (tür × giriş tipi × yıl): {len(taban)} hücre | {len(egitim):,} satırdan")
print(f"İndirgeme oranı: %{(1 - len(taban)/len(egitim))*100:.2f}  (bilgi kaybı: tek tek ziyaret bilgisi)")
print("\\nRoll-up 1 – yıl kaldırıldı:", len(r1), "hücre"); print(r1[r1.ziyaret >= 500].sort_values("ziyaret", ascending=False).to_string(index=False))
print("\\nRoll-up 2 – giriş tipi de kaldırıldı:", len(r2), "hücre"); print(r2.sort_values("ziyaret", ascending=False).to_string(index=False))
sec_ = kup_veri[(kup_veri.animal_type == "Dog") & (kup_veri.intake_type == "Stray")]
print("\\nDilim: Dog × Stray, yıllara göre"); y_ = kup(["yil"], sec_); print(y_.to_string(index=False))
dd = kup(["ay"], sec_[sec_.yil == 2019]); print("\\nDrill-down: Dog × Stray × 2019 → ay"); print(dd.to_string(index=False))
assert dd.ziyaret.sum() == y_.loc[y_.yil == 2019, "ziyaret"].iloc[0]
for ad, t in [("base", taban), ("rollup_type_intake", r1), ("rollup_type", r2), ("slice_dog_stray_year", y_), ("drilldown_dog_stray_2019_month", dd)]:
    kaydet(t, f"stage6c_cube_{ad}.csv")
pv = taban.groupby(["animal_type", "yil"]).ziyaret.sum().unstack(fill_value=0)
fig, eksen = plt.subplots(1, 2, figsize=(19, 5))
sns.heatmap(pv, annot=True, fmt="d", cmap="Blues", ax=eksen[0]); eksen[0].set_title("Roll-up: tür × yıl (ziyaret)")
eksen[1].bar(dd.ay, dd.ziyaret, color="#4C72B0"); eksen[1].set_title("Drill-down: Dog × Stray × 2019, aylar"); eksen[1].set_xticks(range(1, 13)); eksen[1].set_xlabel("ay")
fig.tight_layout(); g.bitir(fig, FIGURES / "stage6c_05_data_cube.png")
""")
yorum("4")

md("""
---
# 5. İsim sütunu: sızıntı incelemesi (yalnızca eğitim)
**Şüphe:** isim, cins ve renk iki tabloda %100 aynı; isim hayvanın **güncel profili** olabilir. Barınak sonradan isim veriyorsa `has_name` sonucu sızdırır.

`*` ile başlayan isimlerin ne anlama geldiği **resmi kaynaktan doğrulanmadı**; "barınağın verdiği isim" olabileceği yalnızca bir **hipotezdir**.
""")
code("""
ad = egitim["name"].fillna("").str.strip()
durum = pd.Series(np.select([X.has_name.eq(0), ad.str.startswith("*")], ["isim yok", "* ile başlayan isim"], "diğer isim"), index=X.index)
print("has_name=1 oranı: %", round(X.has_name.mean()*100, 2), "| isimliler içinde '*' oranı: %", round((durum == '* ile başlayan isim').sum()/X.has_name.sum()*100, 2))
t1 = (pd.crosstab(durum, y, normalize="index")*100).reindex(columns=SINIFLAR).round(1); t1.insert(0, "n", durum.value_counts())
print("\\nİsim durumuna göre sonuç (%):"); print(t1.to_string())
t2 = (pd.crosstab(egitim.intake_type, durum, normalize="index")*100).round(1); t2.insert(0, "n", egitim.intake_type.value_counts())
print("\\nGiriş tipine göre isim durumu (%):"); print(t2.sort_values("n", ascending=False).to_string())
ilk = X.visit_number == 1
sok = ilk & (egitim.intake_type == "Stray")
t3 = (pd.crosstab(durum[sok], y[sok], normalize="index")*100).reindex(columns=SINIFLAR).round(1); t3.insert(0, "n", durum[sok].value_counts())
print("\\nYalnızca İLK kez gelen SOKAK (Stray) hayvanları:"); print(t3.to_string())
kaydet(t1, "stage6c_name_by_outcome.csv", index=True); kaydet(t2, "stage6c_name_by_intake_type.csv", index=True); kaydet(t3, "stage6c_name_first_visit_stray.csv", index=True)
g.yigilmis_sonuc(pd.DataFrame({"durum": durum, "target": y}), "durum", "target", "İsim durumuna göre sonuç dağılımı (eğitim)", FIGURES / "stage6c_06_name_leakage.png")
""")
yorum("5")

md("""
---
# 6. SEÇİMLERİ KİLİTLEME (test henüz yüklenmedi)
Final yapılandırma ve test edilecek bütün modeller burada tanımlanıp dosyaya yazılır. Bundan sonra **hiçbir seçim değiştirilmez**.
""")
code("""
def deney1_pipeline():
    return Pipeline([("sutunlar", ColumnTransformer([("onehot", OneHotEncoder(handle_unknown="ignore"),
                     ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color"])], sparse_threshold=1.0)),
                     ("lr", model_olustur())])
cfg6a = json.loads((RESULTS / "stage6a_chosen_config.json").read_text(encoding="utf-8"))
def temizleme_pipeline():
    return pipeline_kur(["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "cins_std", "renk_std"], ikili=["is_mix"], **AYAR)
def a6_pipeline(olcek):
    return pipeline_kur(cfg6a["kategorik"], sayisal=cfg6a["sayisal"], ikili=cfg6a["ikili"], olcekleyici=olcek, **AYAR)

if boyut_final or fs_final:
    adaylar_final = {}
    if fs_final: adaylar_final["özellik seçimi"] = (fs_pipeline, fs_temsilci["t"])
    if std_ustu(adaylar_boyut[boyut_en], b6) and boyut_en.startswith("SVD"):
        adaylar_final[boyut_en] = (lambda n=int(boyut_en.split("n=")[1]): svd_ekle(b6_pipeline(), n), adaylar_boyut[boyut_en])
    if std_ustu(svfs[svd_ad], b6):
        adaylar_final[svd_ad] = (lambda: svd_ekle(fs_pipeline(), SVD_N), svfs[svd_ad])
    assert adaylar_final, "std'den iyi aday var ama final pipeline tanımı yok"
    FINAL_AD = max(adaylar_final, key=lambda a: adaylar_final[a][1].macro_f1.mean())
    final_pipeline, final_cv = adaylar_final[FINAL_AD]
else:
    FINAL_AD, final_pipeline, final_cv = "6B yapılandırması (tam küme)", b6_pipeline, b6

MERDIVEN = [
    ("0 Orijinal (Deney I)", deney1_pipeline),
    ("1 + Temizleme", temizleme_pipeline),
    ("2 + Özellik üretimi / hiyerarşi", lambda: a6_pipeline("passthrough")),
    ("3 + Normalizasyon (z-score)", lambda: a6_pipeline(None)),
    ("4 + Ayrıklaştırma (decision tree)", b6_pipeline),
    (f"5 + Özellik seçimi ({fs_temsilci['ad']})", fs_pipeline),
    (f"6 + Boyut indirgeme (SVD n={SVD_N})", lambda: svd_ekle(fs_pipeline(), SVD_N)),
]
def final_ek(**ek):
    p = final_pipeline()
    return p
def oversampling_pipeline():
    from imblearn.pipeline import Pipeline as P_
    s = final_pipeline().steps
    return P_(s[:-1] + [("ornekle", RandomOverSampler(random_state=RANDOM_STATE)), s[-1]])
def class_weight_pipeline():
    return final_pipeline().set_params(lr__class_weight="balanced")
def has_name_pipeline():
    assert FINAL_AD == "6B yapılandırması (tam küme)", "has_name tanımı 6B yapılandırması için yazıldı"
    return pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"] + ["has_name"], yas_ayristirici=YasAyristirici("karar_agaci", k=10), **AYAR)
ALTERNATIF = [("(a) Final + random oversampling", oversampling_pipeline),
              ("(b) Final + class_weight='balanced'", class_weight_pipeline),
              ("(c) Final + has_name (olası sızıntı)", has_name_pipeline)]

# ek deney tablosu ve alternatiflerin CV sonuçları (hepsi aynı katlar)
cv_sonuc = cv_coklu({ad: f() for ad, f in MERDIVEN + ALTERNATIF}, X, y, katlar)
beklenen = {"0 Orijinal (Deney I)": 0.4562, "1 + Temizleme": 0.4562, "3 + Normalizasyon (z-score)": 0.4605, "4 + Ayrıklaştırma (decision tree)": 0.4801}
for ad_, v in beklenen.items():
    assert abs(cv_sonuc[ad_].macro_f1.mean() - v) < 5e-5, (ad_, cv_sonuc[ad_].macro_f1.mean())
kilit = {"final": FINAL_AD, "final_cv_macro_f1": float(final_cv.macro_f1.mean()), "ozellik_secimi_finale_girdi": bool(fs_final),
         "boyut_indirgeme_finale_girdi": bool(boyut_final), "ek_deney_satirlari": [a for a, _ in MERDIVEN], "alternatifler": [a for a, _ in ALTERNATIF],
         "kilitlenme_zamani": time.strftime("%Y-%m-%d %H:%M:%S"), "config_6B": cfg}
(RESULTS / "stage6c_final_config_locked.json").write_text(json.dumps(kilit, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({k: v for k, v in kilit.items() if k != "config_6B"}, ensure_ascii=False, indent=2))
print("\\nSeçimler kilitlendi. Test verisi şimdi yüklenecek.")
""")

md("""
---
# 7. TEST: Final Deney II ve karşılaştırma
Test verisi **ilk kez bu defterde** yükleniyor. Her model bütün eğitim verisinde fit edilip teste uygulanır.
- Test kayıtları Deney I ile **aynı** (kodda kontrol edilir).
- Deney I yeniden eğitilir ve Aşama 2'deki sonuçlarla **birebir aynı** olduğu doğrulanır. (Deney I'de boş cinsiyetli 1 eğitim satırı atılır; diğer modeller onu kullanır.)
""")
code("""
test = veri_oku("test")
X_test, y_test = temel_ozellikler(test), test["target"]
d1 = pd.read_csv(RESULTS / "experiment1_predictions.csv")
assert test.visit_id.tolist() == d1.visit_id.tolist() and y_test.tolist() == d1.gercek.tolist()
assert not set(test.animal_id) & set(egitim.animal_id)
print("Test:", len(test), "| Deney I ile aynı visit_id ve sıra: EVET | eğitimle ortak hayvan: 0")

def test_degerlendir(ad, fonk):
    if ad.startswith("0 Orijinal"):
        m = egitim.sex_upon_intake.notna().to_numpy()       # Deney I'in zorunlu adımı
        r = egit_ve_uygula(fonk(), X[m], y[m], X_test)
    else:
        r = egit_ve_uygula(fonk(), X, y, X_test)
    r["metrik"] = metrikleri_hesapla(y_test, r["tahmin"], r["olasilik"], r["siniflar"])
    return r

TEST = {ad: test_degerlendir(ad, f) for ad, f in MERDIVEN + ALTERNATIF}
TEST["FINAL Deney II"] = test_degerlendir("FINAL", final_pipeline)

def m_(ad, metrik, sinif):
    t = TEST[ad]["metrik"]
    return float(t[(t.metrik == metrik) & (t.sinif == sinif)].deger.iloc[0])

asama2 = pd.read_csv(RESULTS / "experiment1_metrics.csv")
birlesik = TEST["0 Orijinal (Deney I)"]["metrik"].merge(asama2, on=["metrik", "sinif"], suffixes=("_yeni", "_asama2"))
assert np.allclose(birlesik.deger_yeni, birlesik.deger_asama2, atol=1e-9)
assert (TEST["0 Orijinal (Deney I)"]["tahmin"] == d1.tahmin.to_numpy()).all()
print("Deney I test sonuçları Aşama 2 ile birebir aynı.")
""")
md("""
## 7a. Ek deney tablosu: her adımın CV ve test sonucu
""")
code("""
def tablo_satiri(ad):
    t, r = cv_sonuc[ad], TEST[ad]
    return {"deney": ad, "sutun": r["sutun"],
            "CV_macro_f1": f"{t.macro_f1.mean():.4f} ± {t.macro_f1.std(ddof=1):.4f}", "CV_bal_acc": f"{t.balanced_accuracy.mean():.4f} ± {t.balanced_accuracy.std(ddof=1):.4f}",
            "CV_accuracy": round(t.accuracy.mean(), 4), "CV_yakinsadi": bool(t.yakinsadi.all()),
            "TEST_macro_f1": round(m_(ad, "f1", "macro"), 4), "TEST_bal_acc": round(m_(ad, "balanced_accuracy", "genel"), 4),
            "TEST_accuracy": round(m_(ad, "accuracy", "genel"), 4), "TEST_macro_precision": round(m_(ad, "precision", "macro"), 4),
            "TEST_macro_auc": round(m_(ad, "roc_auc_ovr", "macro"), 4), "TEST_yakinsadi": r["yakinsadi"], "n_iter": r["n_iter"],
            "model_sn": round(r["model_sn"], 2), "hazirlik_sn": round(r["hazirlik_sn"], 2)}
NOT = "NOT: CV sonuçları, seçimlerin yapıldığı katlarda ölçüldüğü için hafif İYİMSER olabilir. Asıl tarafsız karşılaştırma TEST sonucudur."
merdiven = pd.DataFrame([tablo_satiri(a) for a, _ in MERDIVEN])
print(merdiven.to_string(index=False)); print("\\n" + NOT)
kaydet(merdiven, "stage6c_ablation_cv_and_test.csv")
fig, ax = plt.subplots(figsize=(15, 6))
xk = np.arange(len(MERDIVEN))
for sutun_, metrik, sinif, renk_, etiket in [("macro_f1", "f1", "macro", "#0072B2", "Macro F1"), ("balanced_accuracy", "balanced_accuracy", "genel", "#E69F00", "Balanced Acc.")]:
    ax.errorbar(xk, [cv_sonuc[a][sutun_].mean() for a, _ in MERDIVEN], yerr=[cv_sonuc[a][sutun_].std(ddof=1) for a, _ in MERDIVEN], marker="o", linestyle="--", color=renk_, label=f"{etiket} – CV", capsize=3)
    ax.plot(xk, [m_(a, metrik, sinif) for a, _ in MERDIVEN], marker="s", color=renk_, linewidth=2.5, label=f"{etiket} – TEST")
ax.set_xticks(xk, [a for a, _ in MERDIVEN], rotation=25, ha="right"); ax.legend(ncol=2); ax.set_title("Ek deney: adım adım etki (kümülatif)")
g.bitir(fig, FIGURES / "stage6c_07_ablation_cv_test.png")
""")
yorum("7a")

md("""
## 7b. Deney I ↔ Final Deney II (test)
""")
code("""
d1ad, d2ad = "0 Orijinal (Deney I)", "FINAL Deney II"
sira = [("accuracy", "genel"), ("balanced_accuracy", "genel"), ("precision", "macro"), ("recall", "macro"), ("f1", "macro"), ("roc_auc_ovr", "macro")]
sira += [(mt, s) for mt in ["precision", "recall", "f1", "roc_auc_ovr"] for s in SINIFLAR]
kars = pd.DataFrame([{"metrik": a, "sinif": b, "deney_I": m_(d1ad, a, b), "deney_II": m_(d2ad, a, b)} for a, b in sira])
kars["fark"] = kars.deney_II - kars.deney_I
ek_ = pd.DataFrame([{"metrik": k, "sinif": "genel", "deney_I": TEST[d1ad][k], "deney_II": TEST[d2ad][k], "fark": TEST[d2ad][k] - TEST[d1ad][k]}
                    for k in ["model_sn", "hazirlik_sn", "n_iter", "sutun", "egitim_satiri"]])
kars_tam = pd.concat([kars, ek_], ignore_index=True)
print(kars_tam.round(4).to_string(index=False)); print("\\n" + NOT)
kaydet(kars_tam, "stage6c_experiment1_vs_experiment2.csv")

son = TEST[d2ad]
kaydet(pd.concat([son["metrik"], pd.DataFrame([(k, "genel", son[k]) for k in ["model_sn", "hazirlik_sn", "n_iter", "sutun", "egitim_satiri"]], columns=["metrik", "sinif", "deger"])]),
       "experiment2_metrics.csv")
tah = pd.DataFrame({"visit_id": test.visit_id, "gercek": y_test, "tahmin": son["tahmin"]})
for i, s in enumerate(son["siniflar"]):
    tah[f"olasilik_{s}"] = son["olasilik"][:, i]
kaydet(tah, "experiment2_predictions.csv")
""")
md("""
### Test farkının belirsizliği (hayvan kümeli eşli bootstrap)
Testte tek bir sonuç olduğu için katlar arası std yoktur. Belirsizliği görmek için test **hayvanlarını** yerine koyarak 1.000 kez örnekliyor, her seferinde iki modelin farkını hesaplıyoruz. Aralık 0'ı içermiyorsa fark bu test örneklemi için tutarlıdır.

*Bu analiz yalnızca raporlama içindir; hiçbir seçimi etkilemez.*
""")
code("""
boot = []
for a_ad, b_ad in [(d1ad, d2ad)] + [(d2ad, a) for a, _ in ALTERNATIF]:
    r = kume_bootstrap(y_test, TEST[a_ad]["tahmin"], TEST[b_ad]["tahmin"], test.animal_id, SINIFLAR)
    for metrik, (f_, alt_, ust_) in r.items():
        boot.append({"karsilastirma": f"{b_ad} − {a_ad}", "metrik": metrik, "fark": f_, "%2.5": alt_, "%97.5": ust_, "0_iceriyor": bool(alt_ <= 0 <= ust_)})
boot = pd.DataFrame(boot); print(boot.round(4).to_string(index=False)); kaydet(boot, "stage6c_test_bootstrap.csv")
""")
code("""
fig, eksen = plt.subplots(1, 2, figsize=(19, 6.5))
cmler = {}
for ax, ad_, baslik in [(eksen[0], d1ad, "Deney I"), (eksen[1], d2ad, "Final Deney II")]:
    cm_ = confusion_matrix(y_test, TEST[ad_]["tahmin"], labels=SINIFLAR); cmler[ad_] = cm_
    etiket = np.array([[f"{v:,}\\n{v / sat.sum():.1%}" for v in sat] for sat in cm_])
    sns.heatmap(cm_ / cm_.sum(1, keepdims=True), annot=etiket, fmt="", cmap="Blues", vmin=0, vmax=1, xticklabels=SINIFLAR, yticklabels=SINIFLAR, ax=ax)
    ax.set_title(f"{baslik} (test)"); ax.set_xlabel("tahmin"); ax.set_ylabel("gerçek"); ax.tick_params(axis="x", rotation=30); ax.tick_params(axis="y", rotation=0)
fig.tight_layout(); g.bitir(fig, FIGURES / "stage6c_08_confusion_exp1_vs_exp2.png")
kaydet(pd.DataFrame(cmler[d2ad], index=pd.Index(SINIFLAR, name="gercek"), columns=SINIFLAR), "experiment2_confusion_matrix.csv", index=True)

fig, eksen = plt.subplots(2, 3, figsize=(18, 11))
for ax, s in zip(eksen.ravel(), SINIFLAR):
    for ad_, etiket, renk_ in [(d1ad, "Deney I", "#999999"), (d2ad, "Deney II", "#0072B2")]:
        fpr, tpr, _ = roc_curve(y_test == s, TEST[ad_]["olasilik"][:, TEST[ad_]["siniflar"].index(s)])
        ax.plot(fpr, tpr, color=renk_, label=f"{etiket} AUC={m_(ad_, 'roc_auc_ovr', s):.3f}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8); ax.set_title(s); ax.legend(loc="lower right"); ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
eksen.ravel()[5].axis("off"); fig.suptitle("ROC eğrileri: Deney I ve Deney II (test, one-vs-rest)"); fig.tight_layout()
g.bitir(fig, FIGURES / "stage6c_09_roc_exp1_vs_exp2.png")

fig, eksen = plt.subplots(1, 3, figsize=(24, 5.5))
genel = pd.DataFrame({e: [m_(a, "accuracy", "genel"), m_(a, "balanced_accuracy", "genel"), m_(a, "precision", "macro"), m_(a, "f1", "macro"), m_(a, "roc_auc_ovr", "macro")]
                      for e, a in [("Deney I", d1ad), ("Deney II", d2ad)]}, index=["Accuracy", "Balanced Acc.", "Macro Precision", "Macro F1", "Macro AUC"])
genel.plot.bar(ax=eksen[0], rot=15, color=["#999999", "#0072B2"]); eksen[0].set_title("Genel metrikler")
for ax, mt in [(eksen[1], "recall"), (eksen[2], "f1")]:
    pd.DataFrame({e: [m_(a, mt, s) for s in SINIFLAR] for e, a in [("Deney I", d1ad), ("Deney II", d2ad)]}, index=SINIFLAR).plot.bar(ax=ax, rot=15, color=["#999999", "#0072B2"])
    ax.set_title(f"Sınıf bazında {mt}")
for ax in eksen:
    ax.set_ylim(0, 1)
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=8)
fig.tight_layout(); g.bitir(fig, FIGURES / "stage6c_10_metrics_exp1_vs_exp2.png")
""")
yorum("7b")

md("""
## 7c. Ek deneyler (test): ana Deney II'nin yerine geçmez
(a) oversampling ve (b) `class_weight="balanced"` dengesizlik ödünleşimini; (c) `has_name` olası sızıntıyı gösterir. **(b) model parametresini değiştirdiği, (c) sızıntı şüphesi taşıdığı için ana deney olamaz.**
""")
code("""
adlar_ = ["FINAL Deney II"] + [a for a, _ in ALTERNATIF]
alt_ozet = pd.DataFrame([tablo_satiri(a) if a != "FINAL Deney II" else
    {**tablo_satiri("4 + Ayrıklaştırma (decision tree)" if FINAL_AD.startswith("6B") else a), "deney": "FINAL Deney II",
     "TEST_macro_f1": round(m_(a, "f1", "macro"), 4), "TEST_bal_acc": round(m_(a, "balanced_accuracy", "genel"), 4), "TEST_accuracy": round(m_(a, "accuracy", "genel"), 4),
     "TEST_macro_precision": round(m_(a, "precision", "macro"), 4), "TEST_macro_auc": round(m_(a, "roc_auc_ovr", "macro"), 4),
     "n_iter": TEST[a]["n_iter"], "model_sn": round(TEST[a]["model_sn"], 2), "hazirlik_sn": round(TEST[a]["hazirlik_sn"], 2)} for a in adlar_])
print(alt_ozet.to_string(index=False)); kaydet(alt_ozet, "stage6c_alternatives_cv_and_test.csv")
tam = []
for mt in ["recall", "precision", "f1", "roc_auc_ovr"]:
    for s in SINIFLAR:
        tam.append({"metrik": mt, "sinif": s, **{a: round(m_(a, mt, s), 4) for a in adlar_}})
tam = pd.DataFrame(tam); print(); print(tam.to_string(index=False)); kaydet(tam, "stage6c_alternatives_class_metrics_test.csv")
tahmin_say = pd.DataFrame({a: pd.Series(TEST[a]["tahmin"]).value_counts().reindex(SINIFLAR, fill_value=0) for a in adlar_})
tahmin_say.insert(0, "gercek", y_test.value_counts().reindex(SINIFLAR)); print("\\nTahmin sayıları:"); print(tahmin_say.to_string())
kaydet(tahmin_say, "stage6c_alternatives_prediction_counts.csv", index=True)
print("\\n" + NOT)
fig, eksen = plt.subplots(1, 2, figsize=(22, 6))
renkler = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]
pd.DataFrame({a: [m_(a, "accuracy", "genel"), m_(a, "balanced_accuracy", "genel"), m_(a, "f1", "macro"), m_(a, "roc_auc_ovr", "macro")] for a in adlar_},
             index=["Accuracy", "Balanced Acc.", "Macro F1", "Macro AUC"]).plot.bar(ax=eksen[0], rot=0, color=renkler)
pd.DataFrame({a: [m_(a, "recall", s) for s in SINIFLAR] for a in adlar_}, index=SINIFLAR).plot.bar(ax=eksen[1], rot=10, color=renkler)
eksen[0].set_title("Genel metrikler (test)"); eksen[1].set_title("Sınıf bazında recall (test)")
for ax in eksen:
    ax.set_ylim(0, 1.05); ax.legend(fontsize=8, loc="upper left" if ax is eksen[0] else "upper right")
    for c in ax.containers: ax.bar_label(c, fmt="%.2f", fontsize=7, rotation=90, padding=2)
fig.tight_layout(); g.bitir(fig, FIGURES / "stage6c_11_alternatives_test.png")
""")
yorum("7c")

md("""
---
# 8. Veri kalitesi: öncesi ve sonrası
Eğitim verisinde (tekrar sayıları ham dosyaların tamamında). Her satırda değişikliğin **yöntemi** yazılıdır.

Konu: Data Quality / Data Auditing.
""")
code("""
h = Hazirlayici(**AYAR).fit(X, y); Xh = h.transform(X)
ayr = YasAyristirici("karar_agaci", k=10).fit(Xh[["age_days"]], y)
ham_in = pd.read_csv(RAW / "intakes.csv", dtype=str, keep_default_na=False); ham_out = pd.read_csv(RAW / "outcomes.csv", dtype=str, keep_default_na=False)
KAYNAK = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "age_upon_intake", "breed", "color", "found_location", "intake_datetime"]
D1G = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color"]
yas_ham = yas_gune_cevir(egitim.age_upon_intake)
def iqr_say(x):
    q1, q3 = x.quantile([.25, .75]); return int(((x < q1 - 1.5*(q3-q1)) | (x > q3 + 1.5*(q3-q1))).sum())
islenmis = Xh[[s for s in cfg["kategorik"]] + cfg["sayisal"] + cfg["ikili"]].copy()
islenmis["age_days"] = ayr.transform(Xh[["age_days"]]).ravel()
islenmis = islenmis.rename(columns={"age_days": "yas_araligi"})
M1 = Pipeline(deney1_pipeline().steps[:-1]).fit_transform(egitim.loc[egitim.sex_upon_intake.notna(), D1G])
M2 = Pipeline(final_pipeline().steps[:-1]).fit_transform(X, y)
mb = lambda M: (M.data.nbytes + M.indices.nbytes + M.indptr.nbytes)/1024**2 if hasattr(M, "indptr") else M.nbytes/1024**2
kalite = [
 ("Eğitim kaydı sayısı", int(egitim.sex_upon_intake.notna().sum()), len(X), "Deney I boş cinsiyetli 1 satırı atar; Deney II 'unknown' olarak kullanır"),
 ("Girdi özelliği sayısı", len(D1G), len(cfg["kategorik"]) + 1 + len([s for s in cfg["sayisal"] if s != "age_days"]) + len(cfg["ikili"]), "Özellik üretimi (yaş, zaman sin/cos, ziyaret no, renk sayısı, is_mix, şehir); animal_type ve is_weekend fazlalık olarak çıkarıldı"),
 ("Model sütunu (kodlama sonrası)", M1.shape[1], M2.shape[1], "Metin standartlaştırma + kavram hiyerarşisi + nadir kategori birleştirme"),
 ("Girdi kaynak sütunlarında boş hücre", int(egitim[KAYNAK].isna().sum().sum()), int(islenmis.isna().sum().sum()), "Boş cinsiyet → 'unknown' kategorisi"),
 ("Gizli eksik: 'Unknown' cinsiyet", int((egitim.sex_upon_intake == "Unknown").sum()), int((Xh.cinsiyet == "unknown").sum()), "BİLEREK doldurulmadı (mod ile doldurma CV'de daha kötüydü); boş 1 kayıt bu gruba eklendi"),
 ("Gizli eksik adayı: '0 years'", int((egitim.age_upon_intake == "0 years").sum()), int((Xh.age_days == 0).sum()), "'1 yaşından küçük' temsil değeri (eğitim medyanı)"),
 ("Gizli eksik: 'Unknown' giriş durumu", int((egitim.intake_condition == "Unknown").sum()), int((Xh.intake_condition == "Unknown").sum()), "Değiştirilmedi (ayrı kategori)"),
 ("Geçersiz yaş (negatif; köpek/kedi >25 yıl)", int(X.yas_gecersiz.sum()), int((Xh.age_days < 0).sum()), "Mantık kontrolü → eksik → medyan ile doldurma"),
 ("Birebir fazla kopya – ham giriş / çıkış", f"{int(ham_in.duplicated().sum())} / {int(ham_out.duplicated().sum())}", "birleşik ziyaret tablosunda 0", "Bire-bir giriş–çıkış eşleştirmesi (Aşama 1)"),
 ("Yaşta IQR aykırısı (kayıt)", iqr_say(yas_ham), iqr_say(Xh.age_days), "Silinmedi/sınırlanmadı (CV'de fark yok); ayrıklaştırma ile uç yaşlar son aralıklarda toplandı"),
 ("Benzersiz yaş değeri", int(egitim.age_upon_intake.nunique()), int(islenmis.yas_araligi.nunique()), "Güne çevirme + decision tree ayrıklaştırma"),
 ("Benzersiz cins", int(egitim.breed.nunique()), int(Xh.cins_grubu.nunique()), "Metin standartlaştırma → ana cins → nadirler 'other <tür>'"),
 ("Benzersiz renk", int(egitim.color.nunique()), int(Xh.ana_renk_alfabetik.nunique()), "Metin standartlaştırma → ana renk (alfabetik ilk parça)"),
 ("Benzersiz adres (Deney I'de kullanılmadı)", int(egitim.found_location.nunique()), int(Xh.sehir_grubu.nunique()), "Şehir/ilçe düzeyine hiyerarşi"),
 ("Girdi tablosu bellek (MB)", round(egitim[KAYNAK].memory_usage(deep=True).sum()/1024**2, 2), round(islenmis.memory_usage(deep=True).sum()/1024**2, 2), "Metin → kategori grupları ve sayılar (9 kaynak sütun ↔ işlenmiş tablo)"),
 ("Kodlanmış sparse matris (MB)", round(mb(M1), 2), round(mb(M2), 2), "Sütun sayısı azaldı; sürekli sayısallar satır başına daha çok değer ekliyor"),
]
kalite = pd.DataFrame(kalite, columns=["veri_seti_ozelligi", "on_isleme_oncesi", "on_isleme_sonrasi", "yontem_aciklama"])
print(kalite.to_string(index=False)); kaydet(kalite, "stage6c_data_quality_before_after.csv")

# teslim için işlenmiş veri seti (kurallar eğitimde öğrenilip teste uygulanır)
def islenmis_tablo(Xb, kaynak, bolum):
    xt = h.transform(Xb)
    t = xt[cfg["kategorik"] + cfg["sayisal"] + cfg["ikili"]].copy()
    t["yas_araligi"] = ayr.transform(xt[["age_days"]]).ravel()
    return pd.concat([pd.DataFrame({"visit_id": kaynak.visit_id, "split": bolum, "target": kaynak.target}), t], axis=1)
cikti = pd.concat([islenmis_tablo(X, egitim, "train"), islenmis_tablo(X_test, test, "test")]).sort_values("visit_id")
cikti.to_csv(PROCESSED / "visits_processed.csv", index=False, encoding="utf-8")
print(f"\\ndata/processed/visits_processed.csv: {cikti.shape[0]} satır, {cikti.shape[1]} sütun, boş hücre: {int(cikti.isna().sum().sum())}")
print("(age_days: temizlenmiş sürekli yaş; yas_araligi: modelin kullandığı aralık numarası; ölçekleme ve one-hot pipeline içinde yapılır.)")
""")
yorum("8")
code("""
kd = [{"adim": "özellik seçimi", "temsilci": fs_temsilci["ad"], "finale_girdi": bool(fs_final)},
      {"adim": "boyut indirgeme", "temsilci": svd_ad, "finale_girdi": bool(boyut_final)},
      {"adim": "veri indirgeme", "temsilci": "gösterim", "finale_girdi": False},
      {"adim": "FINAL", "temsilci": FINAL_AD, "finale_girdi": True}]
kaydet(pd.DataFrame(kd), "stage6c_decisions.csv")
kayit = []
for ad_, t in {**cv_tum, **cv_sonuc}.items():
    tt = t.copy(); tt.insert(0, "secenek", ad_)
    for s_ in ["confusion", "egitim_sinif_sayilari", "dogrulama_sinif_sayilari"]:
        tt[s_] = tt[s_].map(json.dumps)
    kayit.append(tt)
kaydet(pd.concat(kayit, ignore_index=True), "stage6c_cv_all_folds.csv")
print(pd.DataFrame(kd).to_string(index=False))
""")
yorum("son")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı; yorum:", len(YORUM))
