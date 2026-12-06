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
# Aşama 5 – Benzerlik ve Uzaklık Ölçüleri

- Veri: **yalnızca eğitim** verisinden sınıf dağılımını koruyan **300 ziyaretlik** örneklem (`random_state=42`).
- Bütün ölçüler **aynı örneklem** üzerinde hesaplanır.
- Formüller `src/uzaklik.py` içinde açıkça yazılıdır.
- Bu ölçüler Logistic Regression modelinin içinde kullanılmaz; verideki benzerlik yapısını incelemek içindir. Veri temizlenmez.
""")

md("""
## 1. Örneklem
`train_test_split(..., train_size=300, stratify=target)` ile sınıf oranlarını koruyan örneklem alıyoruz. 300 ziyaret 44.850 çift eder; matrisler görselleştirilebilir.

Konu: Stratified Sampling / Data Matrix.
""")
code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import cdist
from sklearn.model_selection import train_test_split

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
import uzaklik as u
import grafikler as g
from ortak import SINIFLAR, RANDOM_STATE
from ozellikler import sayisal_ozellikler_ekle

RAW, PROCESSED, RESULTS, FIGURES = KOK/"data"/"raw", KOK/"data"/"processed", KOK/"results", KOK/"figures"
pd.set_option("display.width", 220); pd.set_option("display.max_columns", None)
print("Python:", sys.executable)

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv(PROCESSED / "train_test_split.csv")
train = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == "train", "visit_id"])]
train = sayisal_ozellikler_ekle(train, RAW / "intakes.csv")

ornek, _ = train_test_split(train, train_size=300, stratify=train["target"], random_state=RANDOM_STATE)
# heatmap'lerde bloklar görünsün diye sınıfa göre sırala
ornek["sinif_sirasi"] = ornek.target.map({s: i for i, s in enumerate(SINIFLAR)})
ornek = ornek.sort_values(["sinif_sirasi", "visit_id"]).reset_index(drop=True)
ornek = u.yas_grubu_ekle(u.ikili_ozellikler_ekle(ornek))
y = ornek["target"].to_numpy()

dag = pd.DataFrame({"orneklem": ornek.target.value_counts(), "orneklem_%": ornek.target.value_counts(normalize=True)*100,
                    "egitim_%": train.target.value_counts(normalize=True)*100}).reindex(SINIFLAR).round(2)
print(dag.to_string())
assert set(ornek.visit_id) <= set(ayrim.loc[ayrim.split == "train", "visit_id"])
assert ornek[u.SAYISAL + u.NOMINAL + ["breed"]].notna().all().all()
print("\\nÖrneklemde aynı hayvana ait fazla ziyaret:", int(ornek.animal_id.duplicated().sum()))
print("Negatif yaş:", int((ornek.age_days < 0).sum()), "| '0 years':", int((ornek.age_days == 0).sum()),
      "| Unknown cinsiyet:", int((ornek.sex_upon_intake == "Unknown").sum()))
kaydet_sutun = ["visit_id", "animal_id", "target", "breed"] + u.SAYISAL + u.IKILI + u.NOMINAL + ["yas_grubu", "yas_z"]
ornek[kaydet_sutun].to_csv(RESULTS / "stage5_sample_data_matrix.csv", index=False, encoding="utf-8-sig")
""")

md("""
## 2. Sayısal özellikler: ölçeklemeden önce ve sonra
`age_days, intake_hour, intake_month, visit_number` için 4 uzaklık:

| Ölçü | Formül |
|---|---|
| Manhattan | `Σ |xi − yi|` |
| Euclidean | `(Σ |xi − yi|²)^(1/2)` |
| Minkowski p=3 | `(Σ |xi − yi|³)^(1/3)` |
| Supremum | `max |xi − yi|` |

Min–max için min ve max **bu örneklemin** değerleridir (veri matrisi üzerinde betimleme). `intake_month` döngüseldir; 12 ile 1 burada uzak görünür (bir sınırlılık).

Konu: Dissimilarity of Numeric Data / Min-Max Normalization.
""")
code("""
X_ham = ornek[u.SAYISAL].to_numpy(dtype=float)
X_olcekli = u.min_max(X_ham)
print(pd.DataFrame({"min": X_ham.min(0), "max": X_ham.max(0), "aralik": X_ham.max(0) - X_ham.min(0)}, index=u.SAYISAL).to_string())

D = {}
for etiket, X in [("ham", X_ham), ("olcekli", X_olcekli)]:
    D[f"manhattan_{etiket}"] = u.minkowski(X, 1)
    D[f"euclidean_{etiket}"] = u.minkowski(X, 2)
    D[f"minkowski3_{etiket}"] = u.minkowski(X, 3)
    D[f"supremum_{etiket}"] = u.supremum(X)
    # kontrol: scipy ile aynı sonuç
    for ad, kw in [("manhattan", {"metric": "cityblock"}), ("euclidean", {"metric": "euclidean"}),
                   ("minkowski3", {"metric": "minkowski", "p": 3}), ("supremum", {"metric": "chebyshev"})]:
        assert np.allclose(D[f"{ad}_{etiket}"], cdist(X, X, **kw))
print("\\nKendi formüllerimiz scipy.cdist ile aynı.")
ust = np.triu_indices(len(ornek), 1)
print("Çift sayısı:", len(ust[0]))
""")

md("""
## 3. Uzaklığa hangi özellik hükmediyor?
Her çiftte her özelliğin payını hesaplayıp ortalamasını alıyoruz:
- **Manhattan payı:** `|d_f| / Σ|d|`
- **Euclidean payı:** `d_f² / Σd²`
- **Supremum:** uzaklığı belirleyen (en büyük farka sahip) özellik olma oranı. Birden fazla özellik eşitse pay bölüştürülür.

Bütün farkları 0 olan çiftlerde pay tanımsız olduğu için bu çiftler çıkarılır. Normalizasyonun gerekli olup olmadığının kanıtı.
""")
code("""
satirlar = []
for etiket, X in [("ham", X_ham), ("olcekli", X_olcekli)]:
    F = u.farklar(X)[ust]                       # çift x özellik
    F = F[F.sum(axis=1) > 0]
    man = (F / F.sum(1, keepdims=True)).mean(0) * 100
    oklid = (F**2 / (F**2).sum(1, keepdims=True)).mean(0) * 100
    enb = np.isclose(F, F.max(1, keepdims=True))
    sup = (enb / enb.sum(1, keepdims=True)).mean(0) * 100
    for i, s in enumerate(u.SAYISAL):
        satirlar.append((etiket, s, man[i], oklid[i], sup[i]))
baskinlik = pd.DataFrame(satirlar, columns=["olcekleme", "ozellik", "manhattan_pay_%", "euclidean_kare_pay_%", "supremum_belirleyici_%"])
print(baskinlik.round(2).to_string(index=False))
baskinlik.to_csv(RESULTS / "stage5_feature_dominance.csv", index=False, encoding="utf-8-sig")

yas_farki = u.farklar(X_ham)[:, :, 0][ust]
for ad in ["euclidean_ham", "euclidean_olcekli"]:
    print(f"{ad} ile |yaş farkı| arasındaki Spearman: {stats.spearmanr(D[ad][ust], yas_farki).statistic:.4f}")

fig, eksen = plt.subplots(1, 3, figsize=(18, 4.8))
for ax, (sutun, ad) in zip(eksen, [("manhattan_pay_%", "Manhattan"), ("euclidean_kare_pay_%", "Euclidean (kare pay)"), ("supremum_belirleyici_%", "Supremum")]):
    p = baskinlik.pivot(index="ozellik", columns="olcekleme", values=sutun).reindex(u.SAYISAL)[["ham", "olcekli"]]
    p.plot.bar(ax=ax, color=["#D55E00", "#0072B2"], rot=20)
    ax.set_title(ad); ax.set_ylim(0, 105); ax.set_xlabel(""); ax.set_ylabel("ortalama pay (%)")
fig.suptitle("Uzaklığa özellik katkısı: ölçeklemeden önce (ham) ve min-max sonrası")
fig.tight_layout()
g.bitir(fig, FIGURES / "stage5_01_feature_dominance.png")
""")
yorum("baskinlik")

md("""
## 4. İkili özellikler
6 ikili özellik türetiyoruz. Her çift için `q` (ikisi de 1), `r`, `s` (yalnızca biri 1), `t` (ikisi de 0) sayılır.

| Özellik | Tanım (1) | Tür | Gerekçe |
|---|---|---|---|
| `is_injured_or_sick` | durum Injured veya Sick | **Asimetrik** | 1 nadir ve bilgilendirici; iki hayvanın ikisinin de yaralı/hasta **olmaması** onları benzer yapmaz |
| `is_dog` | tür Dog | **Asimetrik** | İkisinin de köpek olmaması benzerlik değildir (biri kedi, biri yarasa olabilir) |
| `is_cat` | tür Cat | **Asimetrik** | Aynı gerekçe |
| `is_stray` | giriş tipi Stray | **Asimetrik** | "Stray değil" çok farklı tipleri kapsar (Owner Surrender, Wildlife...) |
| `is_intact` | kısırlaştırılmamış | **Simetrik** | İki durum da hayvanın bir özelliğini anlatır. **Sınır:** 0 hem kısır hem `Unknown` demek |
| `is_mix` | cins " Mix" ile biter veya "/" içerir | **Simetrik** | Melez olmak da olmamak da eşit düzeyde bilgi |

Simetriklik veriden hesaplanmaz; **anlama dayalı bir karardır**.

| Ölçü | Formül | Hangi özellikler |
|---|---|---|
| Simetrik ikili uzaklık | `(r+s)/(q+r+s+t)` | simetrik grup |
| Asimetrik ikili uzaklık | `(r+s)/(q+r+s)` | asimetrik grup |
| Jaccard benzerliği | `q/(q+r+s)` = 1 − asimetrik uzaklık | asimetrik grup |
| Hamming | farklı konum sayısı `r+s` | 6 özelliğin tamamı |

Konu: Dissimilarity of Binary Attributes.
""")
code("""
oranlar = pd.DataFrame({"1_orani_%": ornek[u.IKILI].mean()*100,
                        "tur": ["asimetrik" if s in u.ASIMETRIK else "simetrik" for s in u.IKILI]})
print(oranlar.round(1).to_string())
B_sim, B_asim, B_hepsi = ornek[u.SIMETRIK].to_numpy(), ornek[u.ASIMETRIK].to_numpy(), ornek[u.IKILI].to_numpy()
D["ikili_simetrik"] = u.simetrik_ikili(B_sim)
D["ikili_asimetrik"] = u.asimetrik_ikili(B_asim)
S_jaccard = 1 - D["ikili_asimetrik"]
D["hamming"] = u.hamming(B_hepsi).astype(float)

q, r, s, t = u.ikili_sayimlar(B_asim)
tanimsiz = ((q + r + s) == 0)[ust]
print("\\nAsimetrik grupta q+r+s = 0 olan çift:", int(tanimsiz.sum()), "(uzaklık 1 kabul edildi)")
assert np.allclose(D["hamming"], cdist(B_hepsi, B_hepsi, "hamming") * len(u.IKILI))
assert np.allclose(D["ikili_asimetrik"][ust][~tanimsiz], cdist(B_asim, B_asim, "jaccard")[ust][~tanimsiz])
assert np.allclose(D["ikili_simetrik"], cdist(B_sim, B_sim, "hamming"))
print("scipy ile kontrol geçti.")
print("\\nFarklı uzaklık değeri sayısı:",
      {ad: len(np.unique(D[ad][ust].round(9))) for ad in ["ikili_simetrik", "ikili_asimetrik", "hamming"]})
""")
yorum("ikili")

md("""
## 5. Nominal özellikler – Simple Matching
**Formül:** `d = (p − m) / p` ; `p` = 4 özellik, `m` = eşleşen sayı.

Konu: Dissimilarity of Nominal Attributes.
""")
code("""
D["basit_eslestirme"] = u.basit_eslestirme(ornek[u.NOMINAL])
deger = pd.Series(D["basit_eslestirme"][ust]).value_counts().sort_index()
print("Uzaklık değeri : çift sayısı"); print(deger.to_string())
""")
yorum("nominal")

md("""
## 6. Sıralı özellik – yaş grubu
**Adımlar:** (1) yaşı gruplara ayır, (2) sıra numarası `r` = 1..4, (3) `z = (r − 1)/(M − 1)`, (4) `d = |z_i − z_j|`.

| Grup | Gün | rank | z |
|---|---|---|---|
| yavru | < 180 | 1 | 0 |
| genç | 180 – 729 | 2 | 1/3 |
| yetişkin | 730 – 2554 | 3 | 2/3 |
| yaşlı | ≥ 2555 (7 yıl) | 4 | 1 |

**Sınırlar bizim seçimimizdir**; türlerin yaşam süreleri farklı olduğu için biyolojik bir standart değildir. `0 years` (eksik adayı) ve varsa negatif yaş bu aşamada "yavru" grubuna düşer; sayıları 1. bölümde.

Konu: Dissimilarity of Ordinal Attributes.
""")
code("""
print(ornek.groupby("yas_grubu").agg(adet=("visit_id","size"), min_gun=("age_days","min"), max_gun=("age_days","max"),
                                     rank=("yas_rank","first"), z=("yas_z","first")).reindex(u.YAS_GRUPLARI).to_string())
D["sirali_yas"] = u.sirali_uzaklik(ornek["yas_z"])
""")
yorum("sirali")

md("""
## 7. Kosinüs benzerliği – cins adları
Cins adını küçük harfe çevirip boşluk ve `/` ile kelimelere ayırıyor, **bag-of-words** vektörü kuruyoruz.
`cos(x, y) = x·y / (‖x‖ ‖y‖)`; uzaklık olarak `1 − cos`.

Önce örneklemdeki ziyaretler, sonra örnek çiftler için eğitimdeki **bütün benzersiz cinsler** incelenir.

Konu: Cosine Similarity.
""")
code("""
M_ornek, sozluk_ornek = u.kelime_torbasi(list(ornek.breed))
S_cos = u.kosinus_benzerligi(M_ornek)
D["kosinus_cins"] = 1 - S_cos
np.fill_diagonal(D["kosinus_cins"], 0)
assert np.allclose(D["kosinus_cins"], cdist(M_ornek, M_ornek, "cosine"), atol=1e-8)
print("Örneklemde benzersiz cins:", ornek.breed.nunique(), "| sözlük (kelime) boyutu:", len(sozluk_ornek))

cins = train.breed.value_counts()
M_tum, sozluk_tum = u.kelime_torbasi(list(cins.index))
S_tum = u.kosinus_benzerligi(M_tum)
print("Eğitimde benzersiz cins:", len(cins), "| kelime:", len(sozluk_tum))
cins_tur = train.groupby("breed").animal_type.agg(lambda s: s.mode().iloc[0])
i_, j_ = np.triu_indices(len(cins), 1)
ciftler = pd.DataFrame({"cins_1": cins.index[i_], "cins_2": cins.index[j_], "kosinus": S_tum[i_, j_],
                        "n1": cins.values[i_], "n2": cins.values[j_]})
ciftler = ciftler[ciftler.kosinus > 0].copy()
ciftler["tur_1"] = cins_tur.loc[ciftler.cins_1].to_numpy(); ciftler["tur_2"] = cins_tur.loc[ciftler.cins_2].to_numpy()
ciftler["en_az_kayit"] = ciftler[["n1", "n2"]].min(axis=1)

print("\\n(a) Kosinüs = 1 olan FARKLI yazılmış cins çifti sayısı:", int((ciftler.kosinus > 1 - 1e-9).sum()))
a = ciftler[ciftler.kosinus > 1 - 1e-9].nlargest(8, "en_az_kayit")
print(a[["cins_1","cins_2","kosinus","n1","n2"]].to_string(index=False))
sik = ciftler[(ciftler.en_az_kayit >= 500) & (ciftler.kosinus < 1 - 1e-9)]
print("\\n(b) Sık cinsler (ikisi de en az 500 kayıt) arasında en benzer 10 çift:")
b = sik.sort_values(["kosinus", "en_az_kayit"], ascending=False).head(10)
print(b[["cins_1","cins_2","kosinus","tur_1","tur_2"]].to_string(index=False))
farkli_tur = ciftler[(ciftler.tur_1 != ciftler.tur_2) & (ciftler.en_az_kayit >= 100)]
print("\\n(c) TÜRLERİ FARKLI olduğu halde benzer görünen sık çiftler (en az 100 kayıt):")
c = farkli_tur.sort_values(["kosinus", "en_az_kayit"], ascending=False).head(8)
print(c[["cins_1","cins_2","kosinus","tur_1","tur_2"]].round(3).to_string(index=False))
pd.concat({"ayni_kelimeler": a, "sik_cinsler": b, "farkli_tur": c}, names=["liste"]).to_csv(
    RESULTS / "stage5_cosine_breed_examples.csv", encoding="utf-8-sig")
""")
yorum("kosinus")

md("""
## 8. Karma veri – Gower distance
**Formül:** `d(i,j) = Σ_f δ_f · d_f / Σ_f δ_f`

- sayısal: `|xi − xj| / (max − min)`
- nominal / simetrik ikili: eşitse 0, değilse 1
- asimetrik ikili: ikisi de 0 ise `δ = 0` (hesaba katılmaz)

Üç sürüm hesaplıyoruz:
1. **`gower_paket`** – `gower` paketi. Özellikler: 4 sayısal + `yas_z` + 6 ikili + 4 nominal. Paket asimetrik ikili ve kosinüsü **desteklemediği** için ikililer simetrik sayılır, cins dahil edilmez.
2. **`gower_tam`** – kendi formülümüz, **bütün** özellikler: asimetrik ikililer doğru işlenir, cins için `1 − kosinüs` eklenir.
3. **`gower_tekrarsiz`** – aynı bilgiyi iki kez saymayan sürüm: 4 sayısal + 4 nominal + cins (kosinüs) + `is_mix`.

**Çift sayma uyarısı:** `is_dog`, `is_cat` ↔ `animal_type`; `is_stray` ↔ `intake_type`; `is_injured_or_sick` ↔ `intake_condition`; `is_intact` ↔ `sex_upon_intake`; `yas_z` ↔ `age_days`. `gower_tam` bu bilgilere fazladan ağırlık verir.

Konu: Dissimilarity of Mixed Types / Gower Distance.
""")
md("""
### 8a. Paket uyumluluğu ve doğrulama
Önce paketi varsayılan ayarlarla deniyoruz (pandas 3 metin tipiyle çalışıyor mu?), sonra sütun türlerini elle vererek çalıştırıp **kendi formülümüzle karşılaştırıyoruz**.
""")
code("""
import gower, importlib.metadata as im
print("gower sürümü:", im.version("gower"), "| numpy:", np.__version__, "| pandas:", pd.__version__)

PAKET_SAYISAL = u.SAYISAL + ["yas_z"]
PAKET_KATEGORIK = u.IKILI + u.NOMINAL
tablo = ornek[PAKET_SAYISAL + PAKET_KATEGORIK].copy()
try:
    gower.gower_matrix(tablo)
    print("Varsayılan çağrı çalıştı.")
except Exception as h:
    print("Varsayılan çağrı HATA verdi:", type(h).__name__, str(h)[:150])

# çözüm: sayısallar float, kategorikler object; kategorik sütunlar elle belirtilir
tablo[PAKET_SAYISAL] = tablo[PAKET_SAYISAL].astype(float)
tablo[PAKET_KATEGORIK] = tablo[PAKET_KATEGORIK].astype(object)
maske = [s in PAKET_KATEGORIK for s in tablo.columns]
D["gower_paket"] = gower.gower_matrix(tablo, cat_features=maske).astype(float)

kendi_sim = u.gower_kendi(ornek, sayisal=PAKET_SAYISAL, nominal=u.NOMINAL, simetrik=u.IKILI)
fark = np.abs(D["gower_paket"] - kendi_sim)
print(f"Paket ile kendi formülümüz: bütün matriste en büyük fark = {fark.max():.2e}")
for i, j in [(0, 1), (0, 150), (10, 250), (200, 299)]:
    print(f"  satır {i:3d}-{j:3d}: paket={D['gower_paket'][i, j]:.6f}  kendi={kendi_sim[i, j]:.6f}")
assert fark.max() < 1e-5     # paket float32 döndürüyor

D["gower_tam"] = u.gower_kendi(ornek, sayisal=u.SAYISAL + ["yas_z"], nominal=u.NOMINAL, simetrik=u.SIMETRIK,
                               asimetrik=u.ASIMETRIK, hazir_uzakliklar=[D["kosinus_cins"]])
D["gower_tekrarsiz"] = u.gower_kendi(ornek, sayisal=u.SAYISAL, nominal=u.NOMINAL, simetrik=["is_mix"],
                                     hazir_uzakliklar=[D["kosinus_cins"]])
""")
yorum("gower")

md("""
## 9. Benzerlik ve uzaklık matrisleri
Bütün matrisleri kontrol edip kaydediyoruz (uzaklık: köşegen 0, simetrik). Benzerlik matrisi örneği: Jaccard ve kosinüs.

Konu: Dissimilarity Matrix / Similarity Matrix.
""")
code("""
(RESULTS / "stage5_matrices").mkdir(exist_ok=True)
for ad, m in D.items():
    assert np.allclose(m, m.T, atol=1e-6) and np.allclose(np.diag(m), 0, atol=1e-6) and np.isfinite(m).all(), ad
    pd.DataFrame(m, index=ornek.visit_id, columns=ornek.visit_id).round(5).to_csv(RESULTS / "stage5_matrices" / f"dist_{ad}.csv")
for ad, m in [("jaccard", S_jaccard), ("kosinus_cins", S_cos)]:
    pd.DataFrame(m, index=ornek.visit_id, columns=ornek.visit_id).round(5).to_csv(RESULTS / "stage5_matrices" / f"sim_{ad}.csv")
print(len(D), "uzaklık matrisi ve 2 benzerlik matrisi kaydedildi. Kontroller geçti.")
""")

md("""
## 10. Elle doğrulanabilir örnek (3 gerçek ziyaret)
**Seçim kuralı (sonuca bakılmadan):** örneklemde en küçük `visit_id`'li (A) Adoption + Dog, (B) Return to Owner + Dog, (C) Transfer + Cat ziyareti.

Her ölçü ara değerleriyle yazdırılıp `results/stage5_worked_example.txt` dosyasına kaydedilir; her elle hesap, matristeki değerle `assert` ile karşılaştırılır.
""")
code("""
def sec(sinif, tur):
    aday = ornek[(ornek.target == sinif) & (ornek.animal_type == tur)]
    return int(aday.sort_values("visit_id").index[0])
secilen = {"A": sec("Adoption", "Dog"), "B": sec("Return to Owner", "Dog"), "C": sec("Transfer", "Cat")}
goster = ["visit_id", "target", "breed"] + u.SAYISAL + u.NOMINAL + u.IKILI + ["yas_grubu", "yas_z"]
uc = ornek.loc[list(secilen.values()), goster]; uc.index = list(secilen)
cikti = []
def yaz(*s):
    metin = " ".join(str(x) for x in s); cikti.append(metin); print(metin)
yaz("SEÇİLEN 3 ZİYARET"); yaz(uc.T.to_string())
mn, mx = X_ham.min(0), X_ham.max(0)
yaz("\\nMin-max için örneklem min:", dict(zip(u.SAYISAL, mn.tolist())))
yaz("Min-max için örneklem max:", dict(zip(u.SAYISAL, mx.tolist())))
yaz("yas_z örneklem aralığı:", ornek.yas_z.min(), "-", ornek.yas_z.max())
""")
code("""
def kontrol(elle, ad, i, j):
    assert abs(elle - D[ad][i, j]) < 1e-5, (ad, elle, D[ad][i, j])

for a, b in [("A", "B"), ("A", "C"), ("B", "C")]:
    i, j = secilen[a], secilen[b]; x, z = ornek.loc[i], ornek.loc[j]
    yaz("\\n" + "=" * 78); yaz(f"ÇİFT {a} - {b}"); yaz("=" * 78)
    for etiket, X in [("ham", X_ham), ("olcekli", X_olcekli)]:
        yaz(f"\\n[Sayısal – {etiket}]")
        d = np.abs(X[i] - X[j])
        for k, s in enumerate(u.SAYISAL):
            if etiket == "ham":
                yaz(f"  {s:13s}: |{X[i,k]:g} - {X[j,k]:g}| = {d[k]:g}")
            else:
                yaz(f"  {s:13s}: ({X_ham[i,k]:g}-{mn[k]:g})/({mx[k]:g}-{mn[k]:g}) = {X[i,k]:.4f} ; "
                    f"({X_ham[j,k]:g}-{mn[k]:g})/({mx[k]:g}-{mn[k]:g}) = {X[j,k]:.4f} ; fark = {d[k]:.4f}")
        man = d.sum(); kare = (d**2).sum(); kup = (d**3).sum()
        yaz(f"  Manhattan  = {' + '.join(f'{v:.4g}' for v in d)} = {man:.4f}")
        yaz(f"  Euclidean  = sqrt({' + '.join(f'{v:.6g}' for v in d**2)}) = sqrt({kare:.6g}) = {kare**0.5:.4f}")
        yaz(f"  Minkowski3 = ({' + '.join(f'{v:.6g}' for v in d**3)})^(1/3) = ({kup:.6g})^(1/3) = {kup**(1/3):.4f}")
        yaz(f"  Supremum   = max = {d.max():.4f} ({u.SAYISAL[int(d.argmax())]})")
        for ad, v in [("manhattan", man), ("euclidean", kare**0.5), ("minkowski3", kup**(1/3)), ("supremum", d.max())]:
            kontrol(v, f"{ad}_{etiket}", i, j)

    yaz("\\n[İkili]")
    for grup, sutunlar in [("simetrik", u.SIMETRIK), ("asimetrik", u.ASIMETRIK), ("hepsi", u.IKILI)]:
        vi, vj = x[sutunlar].to_numpy(int), z[sutunlar].to_numpy(int)
        q = int(((vi==1)&(vj==1)).sum()); r = int(((vi==1)&(vj==0)).sum()); s_ = int(((vi==0)&(vj==1)).sum()); t = int(((vi==0)&(vj==0)).sum())
        yaz(f"  {grup:9s} {sutunlar}")
        yaz(f"            {a}={vi.tolist()}  {b}={vj.tolist()}  -> q={q} r={r} s={s_} t={t}")
        if grup == "simetrik":
            v = (r+s_)/(q+r+s_+t); yaz(f"            Simetrik uzaklık = ({r}+{s_})/{q+r+s_+t} = {v:.4f}"); kontrol(v, "ikili_simetrik", i, j)
        elif grup == "asimetrik":
            if q+r+s_:
                v = (r+s_)/(q+r+s_); yaz(f"            Asimetrik uzaklık = ({r}+{s_})/{q+r+s_} = {v:.4f} ; Jaccard benzerliği = {q}/{q+r+s_} = {q/(q+r+s_):.4f}")
            else:
                v = 1.0; yaz("            q+r+s = 0 -> uzaklık 1, Jaccard 0 (tercihimiz)")
            kontrol(v, "ikili_asimetrik", i, j)
        else:
            yaz(f"            Hamming = r+s = {r+s_} (normalize: {r+s_}/6 = {(r+s_)/6:.4f})"); kontrol(r+s_, "hamming", i, j)

    yaz("\\n[Nominal – Simple Matching]")
    m = 0
    for s in u.NOMINAL:
        ayni = x[s] == z[s]; m += int(ayni)
        yaz(f"  {s:17s}: {x[s]!s:20s} | {z[s]!s:20s} -> {'eşleşti' if ayni else 'farklı'}")
    v = (4-m)/4; yaz(f"  d = (4 - {m}) / 4 = {v:.4f}"); kontrol(v, "basit_eslestirme", i, j)

    yaz("\\n[Sıralı – yaş grubu]")
    yaz(f"  {a}: {x.age_days:g} gün -> {x.yas_grubu} -> r={x.yas_rank} -> z=({x.yas_rank}-1)/3={x.yas_z:.4f}")
    yaz(f"  {b}: {z.age_days:g} gün -> {z.yas_grubu} -> r={z.yas_rank} -> z=({z.yas_rank}-1)/3={z.yas_z:.4f}")
    v = abs(x.yas_z - z.yas_z); yaz(f"  d = {v:.4f}"); kontrol(v, "sirali_yas", i, j)

    yaz("\\n[Kosinüs – cins]")
    V2, kel = u.kelime_torbasi([x.breed, z.breed]); p, qv = V2[0], V2[1]
    yaz(f"  sözlük: {kel}"); yaz(f"  {a} '{x.breed}': {p.astype(int).tolist()}"); yaz(f"  {b} '{z.breed}': {qv.astype(int).tolist()}")
    nokta, n1, n2 = p @ qv, np.linalg.norm(p), np.linalg.norm(qv); cs = nokta/(n1*n2)
    yaz(f"  cos = {nokta:g} / (sqrt({(p**2).sum():g}) * sqrt({(qv**2).sum():g})) = {cs:.4f} ; uzaklık = {1-cs:.4f}")
    kontrol(1-cs, "kosinus_cins", i, j)

    yaz("\\n[Gower]")
    parcalar = []
    for s in u.SAYISAL + ["yas_z"]:
        aralik = ornek[s].max() - ornek[s].min(); dv = abs(x[s]-z[s])/aralik
        parcalar.append((s, "sayısal", f"|{x[s]:.4g}-{z[s]:.4g}|/{aralik:.4g}", dv))
    for s in u.NOMINAL:
        parcalar.append((s, "nominal", "eşit" if x[s]==z[s] else "farklı", float(x[s]!=z[s])))
    for s in u.IKILI:
        parcalar.append((s, "asimetrik" if s in u.ASIMETRIK else "simetrik", f"{x[s]} , {z[s]}", float(x[s]!=z[s])))
    cos_d = 1 - cs
    t_ = pd.DataFrame(parcalar, columns=["ozellik","tur","islem","d_f"])
    t_["delta_paket"] = 1
    t_["delta_tam"] = [0 if (tr=="asimetrik" and x[o]==0 and z[o]==0) else 1 for o, tr in zip(t_.ozellik, t_.tur)]
    yaz(t_.round(4).to_string(index=False))
    vp = (t_.d_f*t_.delta_paket).sum()/t_.delta_paket.sum()
    pay, payda = (t_.d_f*t_.delta_tam).sum() + cos_d, t_.delta_tam.sum() + 1
    yaz(f"  Gower (paket)  = {(t_.d_f).sum():.4f} / {t_.delta_paket.sum()} = {vp:.4f}")
    yaz(f"  Gower (tam)    = ({(t_.d_f*t_.delta_tam).sum():.4f} + cins {cos_d:.4f}) / ({t_.delta_tam.sum()} + 1) = {pay/payda:.4f}")
    kontrol(vp, "gower_paket", i, j); kontrol(pay/payda, "gower_tam", i, j)
    tk = t_[t_.ozellik.isin(u.SAYISAL + u.NOMINAL + ["is_mix"])]
    vt = (tk.d_f.sum() + cos_d)/(len(tk)+1)
    yaz(f"  Gower (tekrarsız) = ({tk.d_f.sum():.4f} + {cos_d:.4f}) / {len(tk)+1} = {vt:.4f}"); kontrol(vt, "gower_tekrarsiz", i, j)

ozet3 = pd.DataFrame({f"{a}-{b}": {ad: D[ad][secilen[a], secilen[b]] for ad in D} for a, b in [("A","B"),("A","C"),("B","C")]})
ozet3["en_yakin_cift"] = ozet3.idxmin(axis=1)
ozet3.loc[ozet3[["A-B","A-C","B-C"]].apply(lambda s: np.isclose(s, s.min()).sum(), axis=1) > 1, "en_yakin_cift"] += " (eşitlik var)"
yaz("\\nÖZET: 3 çiftin bütün ölçülerdeki uzaklıkları"); yaz(ozet3.round(4).to_string())
ozet3.round(5).to_csv(RESULTS / "stage5_worked_example_summary.csv", encoding="utf-8-sig")
(RESULTS / "stage5_worked_example.txt").write_text("\\n".join(cikti), encoding="utf-8")
print("\\nBütün elle hesaplar matris değerleriyle aynı.")
""")
yorum("elle")

md("""
## 11. Uzaklık matrislerinin heatmap'leri (sınıfa göre sıralı)
Koyu = yakın, açık = uzak. Siyah çizgiler sınıf sınırlarıdır. Bir ölçü sınıfları iyi ayırsaydı köşegen üzerinde **koyu bloklar** görürdük.

Ham sayısal ölçülerde renk ölçeği %99'luk dilimde kırpılır (birkaç uç değer bütün matrisi tek renge boyamasın diye).
Son sınıf olan Other örneklemde çok az olduğu için bloğu neredeyse görünmez.
""")
code("""
sinirlar = np.cumsum(ornek.target.value_counts().reindex(SINIFLAR).to_numpy())[:-1]
orta = np.concatenate([[0], sinirlar, [len(ornek)]]); orta = (orta[:-1] + orta[1:]) / 2
KISA = ["Adopt.", "Transfer", "RTO", "Euth.", ""]

def matris_ciz(adlar, baslik, dosya):
    sutun = 4; satir = int(np.ceil(len(adlar) / sutun))
    fig, eksen = plt.subplots(satir, sutun, figsize=(5.2*sutun, 4.7*satir), squeeze=False)
    for ax, ad in zip(eksen.ravel(), adlar):
        im = ax.imshow(D[ad], cmap="viridis", vmin=0, vmax=np.quantile(D[ad][ust], 0.99), interpolation="nearest")
        for s in sinirlar:
            ax.axhline(s - 0.5, color="black", linewidth=0.8); ax.axvline(s - 0.5, color="black", linewidth=0.8)
        ax.set_title(ad); ax.set_xticks(orta, KISA, fontsize=7, rotation=45); ax.set_yticks(orta, KISA, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046)
    for ax in eksen.ravel()[len(adlar):]:
        ax.axis("off")
    fig.suptitle(baslik, fontsize=14); fig.tight_layout()
    g.bitir(fig, dosya)

matris_ciz([f"{m}_{e}" for e in ["ham", "olcekli"] for m in ["euclidean", "manhattan", "minkowski3", "supremum"]],
           "Sayısal uzaklık matrisleri (üst: ham, alt: min-max ölçekli)", FIGURES / "stage5_02_heatmaps_numeric.png")
matris_ciz(["ikili_simetrik", "ikili_asimetrik", "hamming", "basit_eslestirme", "sirali_yas", "kosinus_cins"],
           "İkili, nominal, sıralı ve kosinüs uzaklık matrisleri", FIGURES / "stage5_03_heatmaps_categorical.png")
matris_ciz(["gower_paket", "gower_tam", "gower_tekrarsiz"], "Gower uzaklık matrisleri (karma veri)", FIGURES / "stage5_04_heatmaps_gower.png")

blok = []
for ad, m in D.items():
    ayni = (y[:, None] == y[None, :])[ust]
    blok.append((ad, m[ust][ayni].mean(), m[ust][~ayni].mean(), m[ust][ayni].mean() / m[ust][~ayni].mean()))
blok = pd.DataFrame(blok, columns=["olcu", "ayni_sinif_ort_uzaklik", "farkli_sinif_ort_uzaklik", "oran"])
print("Sınıf içi / sınıflar arası ortalama uzaklık (oran 1'den ne kadar küçükse ayrım o kadar belirgin):")
print(blok.round(4).to_string(index=False))
blok.to_csv(RESULTS / "stage5_within_between_class.csv", index=False, encoding="utf-8-sig")
""")
yorum("heatmap")

md("""
## 12. Ölçüler birbirine ne kadar benziyor?
Her matrisin üst üçgenini (44.850 çift) bir vektöre çevirip ölçüler arasında **Spearman** korelasyonu hesaplıyoruz. 1'e yakınsa iki ölçü çiftleri neredeyse aynı sırada diziyor.

Çiftler birbirinden bağımsız olmadığı için p-değeri verilmiyor.
""")
code("""
vektor = pd.DataFrame({ad: m[ust] for ad, m in D.items()})
R = vektor.corr(method="spearman")
R.round(4).to_csv(RESULTS / "stage5_measure_spearman.csv", encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(15, 12))
sns.heatmap(R, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="RdBu_r", square=True, ax=ax, annot_kws={"size": 8})
ax.set_title("Uzaklık ölçüleri arasında Spearman korelasyonu (üst üçgenler)")
g.bitir(fig, FIGURES / "stage5_05_measure_correlation.png")

cift = R.where(np.triu(np.ones(R.shape, bool), 1)).stack()
print("En benzer 8 ölçü çifti:"); print(cift.sort_values(ascending=False).head(8).round(4).to_string())
print("\\nHam ve ölçekli aynı ölçü arasındaki korelasyon:")
for m in ["euclidean", "manhattan", "minkowski3", "supremum"]:
    print(f"  {m:11s}: {R.loc[m+'_ham', m+'_olcekli']:.4f}")
print("\\nHam sayısal ölçüler kendi aralarında en düşük:",
      round(R.loc[[f"{m}_ham" for m in ["euclidean","manhattan","minkowski3","supremum"]],
                  [f"{m}_ham" for m in ["euclidean","manhattan","minkowski3","supremum"]]].values.min(), 4))
""")
yorum("spearman")

md("""
## 13. En yakın 5 komşu aynı sonuç sınıfında mı?
Her ziyaret için (kendisi hariç) en yakın 5 komşunun yüzde kaçının aynı sınıfta olduğuna bakıyoruz.

- **Eşit uzaklıklar:** 5. sırada eşitlik varsa, dosya sırasıyla seçmek yerine eşit grubun **beklenen** katkısı kullanılır. `ortanca_esit_grup` bu sorunun büyüklüğünü gösterir.
- **Rastgele beklenen:** komşular rastgele seçilseydi: sınıf `c` için `(n_c − 1)/(n − 1)`.
- **Genel** ortalama Adoption'ın ağırlığı altındadır; bu yüzden sınıf bazında ve **macro** (Other dahil 5 sınıfın eşit ağırlıklı ortalaması) da veriliyor. Örneklemde Other çok az olduğu için `macro_4` (Other hariç) de gösterilir.

⚠️ Bu bir model değerlendirmesi değildir: tek bir 300'lük örneklemdir ve küçük farklar rastlantı olabilir. Sınıf etiketi yalnızca betimleme için kullanılır.
""")
code("""
n = len(ornek)
sayim = pd.Series(y).value_counts().reindex(SINIFLAR)
beklenen_sinif = (sayim - 1) / (n - 1)
beklenen_genel = (sayim * beklenen_sinif).sum() / n

satirlar = []
kisi_orani = {}
for ad, m in D.items():
    oran, esit = u.komsu_ayni_sinif_orani(m, y, k=5)
    kisi_orani[ad] = oran
    sinif_ort = pd.Series(oran).groupby(y).mean().reindex(SINIFLAR)
    satirlar.append({"olcu": ad, "genel_%": oran.mean()*100, "genel_eksi_rastgele": (oran.mean()-beklenen_genel)*100,
                     "yaklasik_std_hata": oran.std(ddof=1)/np.sqrt(n)*100,
                     "macro_%": sinif_ort.mean()*100, "macro_4_%": sinif_ort.iloc[:4].mean()*100,
                     **{f"{s}_%": sinif_ort[s]*100 for s in SINIFLAR}, "ortanca_esit_grup": np.median(esit)})
knn = pd.DataFrame(satirlar).sort_values("genel_%", ascending=False)
rastgele = {"olcu": "RASTGELE BEKLENEN", "genel_%": beklenen_genel*100, "genel_eksi_rastgele": 0.0,
            "macro_%": beklenen_sinif.mean()*100, "macro_4_%": beklenen_sinif.iloc[:4].mean()*100,
            **{f"{s}_%": beklenen_sinif[s]*100 for s in SINIFLAR}, "ortanca_esit_grup": np.nan}
knn = pd.concat([knn, pd.DataFrame([rastgele])], ignore_index=True)
print("Sınıf sayıları (örneklem):", sayim.to_dict())
print(knn.round(2).to_string(index=False))
knn.to_csv(RESULTS / "stage5_knn5_same_class.csv", index=False, encoding="utf-8-sig")

# Aynı 300 ziyarette eşli farklar: fark, yaklaşık 2 standart hatadan küçükse güvenle ayırt edilemez.
# (Komşuluklar birbirine bağımlı olduğu için standart hata yalnızca YAKLAŞIK bir göstergedir.)
farklar_ = []
for a_, b_ in [("euclidean_ham", "euclidean_olcekli"), ("manhattan_ham", "manhattan_olcekli"),
               ("gower_tam", "gower_tekrarsiz"), ("gower_tam", "gower_paket"), ("gower_tam", "basit_eslestirme"),
               ("gower_tam", "euclidean_ham"), ("ikili_asimetrik", "ikili_simetrik")]:
    f_ = (kisi_orani[a_] - kisi_orani[b_]) * 100
    farklar_.append((a_, b_, f_.mean(), f_.std(ddof=1)/np.sqrt(n)))
farklar_ = pd.DataFrame(farklar_, columns=["olcu_1", "olcu_2", "fark_puan", "yaklasik_std_hata"])
farklar_["fark_2_std_hatadan_buyuk"] = farklar_.fark_puan.abs() > 2*farklar_.yaklasik_std_hata
print("\\nEşli karşılaştırmalar (genel oran):"); print(farklar_.round(2).to_string(index=False))
farklar_.to_csv(RESULTS / "stage5_knn_paired_differences.csv", index=False, encoding="utf-8-sig")

fig, ax = plt.subplots(figsize=(13, 8))
p = knn[knn.olcu != "RASTGELE BEKLENEN"]
konum = np.arange(len(p))
ax.barh(konum - 0.2, p["genel_%"], height=0.4, label="genel", color="#0072B2")
ax.barh(konum + 0.2, p["macro_4_%"], height=0.4, label="macro (4 sınıf)", color="#E69F00")
ax.axvline(beklenen_genel*100, color="#0072B2", linestyle="--", label=f"rastgele genel %{beklenen_genel*100:.1f}")
ax.axvline(beklenen_sinif.iloc[:4].mean()*100, color="#E69F00", linestyle=":", linewidth=2, label=f"rastgele macro-4 %{beklenen_sinif.iloc[:4].mean()*100:.1f}")
ax.set_yticks(konum, p.olcu); ax.invert_yaxis(); ax.set_xlabel("5 komşunun aynı sınıfta olma oranı (%)")
ax.set_title("En yakın 5 komşu – aynı sonuç sınıfı oranı (n=300)"); ax.legend(loc="lower right")
g.bitir(fig, FIGURES / "stage5_06_knn_same_class.png")
""")
yorum("knn")
yorum("SON")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı; yorum:", len(YORUM))
