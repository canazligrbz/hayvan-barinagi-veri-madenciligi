import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Aşama 2 – Deney I (Baseline)

Yalnızca modelin **çalışması için zorunlu** düzenlemeleri yapıp Logistic Regression eğitiyoruz.
Buradaki sonuç **başlangıç performansı (Baseline Performance)** olacak.
""")

md("""
## 1. Kütüphaneler ve ortak ayarlar
Kütüphaneleri ve `src/ortak.py` dosyasındaki ortak ayarları yüklüyoruz. Deney II de aynı model parametrelerini, sınıf sırasını ve metrik fonksiyonunu kullanacak.

| Araç | Görevi |
|---|---|
| `StratifiedGroupKFold` | Aynı grubu (hayvanı) bölmeden, sınıf oranlarını korumaya çalışarak ayırır |
| `OneHotEncoder` | Her kategori için 0/1 sütunu üretir |
| `Pipeline`, `ColumnTransformer` | Ön işlemeyi modelle zincirler; `fit` yalnızca eğitim verisinde yapılır |
| `LogisticRegression` | Sınıflandırma modeli |
""")
code("""
import sys, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.exceptions import ConvergenceWarning

KOK = Path.cwd().parent
sys.path.append(str(KOK / "src"))
from ortak import RANDOM_STATE, SINIFLAR, MODEL_PARAMETRELERI, model_olustur, metrikleri_hesapla

PROCESSED, RESULTS, FIGURES = KOK / "data" / "processed", KOK / "results", KOK / "figures"
print("Python:", sys.executable)
print("scikit-learn:", sklearn.__version__)
print("Model parametreleri:", MODEL_PARAMETRELERI)

def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")

def boyut_yaz(ad, df, sutunlar):
    print(f"{ad}: {len(df)} satır, {len(sutunlar)} sütun, {int(df[sutunlar].isna().sum().sum())} eksik değer")
""")

md("""
## 2. Veriyi okuma ve girdileri seçme
Aşama 1'in çıktısını okuyup yalnızca onaylanan 6 girdiyi tanımlıyoruz. Hepsi giriş tablosundan geliyor ve kategorik.

**Dışarıda kalanlar:** `name` (çok boş; ayrıca olası sızıntı), `age_upon_intake` (metin), `found_location` ve ham tarih (özellik üretmek gerekir), `animal_id` (yalnızca gruplama), bütün çıkış sütunları (**yasak**).

`Unknown` ayrı bir kategori olarak kalıyor.

Konu: Attribute Subset Selection / Data Leakage.
""")
code("""
GIRDILER = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake", "breed", "color"]
HEDEF = "target"

veri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False)
assert veri["visit_id"].is_unique
assert not any(s.startswith("outcome_") for s in GIRDILER)   # sızıntı kontrolü
boyut_yaz("Başlangıç (girdiler + hedef)", veri, GIRDILER + [HEDEF])
print()
print(veri[GIRDILER + [HEDEF]].isna().sum().to_string())
""")

md("""
## 3. Zorunlu adım 1: Hedefi boş satırları çıkarma
`target` değeri boş ziyaretleri çıkarıyoruz. Denetimli öğrenmede doğru cevabı olmayan kayıtla ne eğitim ne de değerlendirme yapılabilir.

Konu: Missing Values – kayıt silme.
""")
code("""
boyut_yaz("Önce ", veri, GIRDILER + [HEDEF])
etiketli = veri[veri[HEDEF].notna()].copy()
boyut_yaz("Sonra", etiketli, GIRDILER + [HEDEF])
print("Çıkarılan:", len(veri) - len(etiketli))
""")

md("""
## 4. Eğitim–test ayrımı (iki deney için tek ve sabit)
`StratifiedGroupKFold(n_splits=5)` ile veriyi 5 parçaya ayırıp **ilk parçayı test** (yaklaşık %20), kalan dördünü eğitim yapıyoruz. 
- *Group:* Aynı `animal_id` iki tarafta birden bulunmaz.
- *Stratified:* Sınıf oranları iki tarafta benzer tutulmaya çalışılır.
- `shuffle=True, random_state=42`: ayrım tekrar üretilebilir.

Ayrım, boş girdili satırlar atılmadan **önce** yapılıyor ve dosyaya kaydediliyor.
Dosya zaten varsa **yeniden üretilmiyor, okunuyor**.

Konu: Eğitim ve değerlendirme düzeni / Data Leakage önleme.
""")
code("""
AYRIM_DOSYASI = PROCESSED / "train_test_split.csv"

def ayrim_uret(df):
    bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    _, test_konum = next(bolucu.split(df[GIRDILER], df[HEDEF], groups=df["animal_id"]))
    ayrim = df[["visit_id", "intake_row_id", "animal_id"]].copy()
    ayrim["split"] = "train"
    ayrim.iloc[test_konum, ayrim.columns.get_loc("split")] = "test"
    return ayrim

if AYRIM_DOSYASI.exists():
    ayrim = pd.read_csv(AYRIM_DOSYASI)
    print("Kayıtlı ayrım okundu.")
else:
    ayrim = ayrim_uret(etiketli)
    ayrim.to_csv(AYRIM_DOSYASI, index=False)
    print("Ayrım üretildi ve kaydedildi:", AYRIM_DOSYASI.name)

# tekrar üretilebilirlik: aynı tohumla yeniden üretilen ayrım kayıtlı olanla aynı mı?
yeniden = ayrim_uret(etiketli)
assert (yeniden[["visit_id", "split"]].values == ayrim[["visit_id", "split"]].values).all()

etiketli = etiketli.merge(ayrim[["visit_id", "split"]], on="visit_id", validate="one_to_one")
ortak_hayvan = set(etiketli.loc[etiketli.split == "train", "animal_id"]) & set(etiketli.loc[etiketli.split == "test", "animal_id"])
assert len(ortak_hayvan) == 0
print("Hem train hem testte bulunan hayvan:", len(ortak_hayvan))
print(etiketli["split"].value_counts().to_string())
print("Test oranı: %", round((etiketli.split == "test").mean() * 100, 2))
""")

md("""
## 5. Ayrımda sınıf dağılımı
Eğitim ve testte sınıf sayı ve oranlarını karşılaştırıyoruz.
""")
code("""
adet = pd.crosstab(etiketli[HEDEF], etiketli["split"]).reindex(SINIFLAR)
oran = (adet / adet.sum() * 100).round(2)
dagilim = adet.join(oran.add_suffix("_%"))
print(dagilim.to_string())
kaydet(dagilim, "experiment1_split_class_distribution.csv", index=True)
""")

md("""
## 6. Zorunlu adım 2: Girdilerinde boş değer olan satırları atma
6 girdiden birinde NaN olan satırları atıyoruz. Baseline'da doldurma (imputation) yapmıyoruz.

Atılan satırın eğitimde mi testte mi olduğunu yazdırıyoruz: testten satır atılırsa Deney II'de de **aynı test kayıtları** kullanılmalı.

Konu: Eksik değer içeren kayıtların kaldırılması.
""")
code("""
boyut_yaz("Önce ", etiketli, GIRDILER + [HEDEF])
bos = etiketli[GIRDILER].isna().any(axis=1)
print("Atılacak satır:")
print(etiketli.loc[bos, ["visit_id", "split"] + GIRDILER].to_string(index=False))
model_verisi = etiketli[~bos].copy()
boyut_yaz("Sonra", model_verisi, GIRDILER + [HEDEF])

egitim = model_verisi[model_verisi.split == "train"]
test = model_verisi[model_verisi.split == "test"]
X_train, y_train = egitim[GIRDILER], egitim[HEDEF]
X_test, y_test = test[GIRDILER], test[HEDEF]
print()
print("Eğitim:", X_train.shape, "| Test:", X_test.shape)

# Deney II aynı test gözlemlerini kullansın diye test kimliklerini ayrıca kaydet
test[["visit_id"]].to_csv(PROCESSED / "test_visit_ids.csv", index=False)
""")

md("""
## 7. Zorunlu adım 3: One-hot encoding (Pipeline içinde)
Her kategoriyi 0/1 sütununa çeviriyoruz. Gruplama yok.

- Logistic Regression metinle hesap yapamaz.
- `handle_unknown="ignore"`: testte, eğitimde hiç görülmemiş bir cins veya renk çıkarsa o sütunun bütün 0/1 değerleri 0 olur ve kod hata vermez.
- `sparse_output=True`: matrisin neredeyse tamamı 0 olduğundan yalnızca 0 olmayan hücreler saklanır.
- Encoder `Pipeline` içinde: kategori listesi **yalnızca eğitim verisinden** öğrenilir.

Konu: Encoding / Data Transformation.
""")
code("""
on_isleme = ColumnTransformer(
    [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True), GIRDILER)],
    sparse_threshold=1.0)   # çıktı her durumda sparse kalsın
model = Pipeline([("on_isleme", on_isleme), ("lr", model_olustur())])
model
""")

md("""
## 8. Modeli eğitme
Önce encoder'ı, sonra modeli **yalnızca eğitim verisiyle** eğitiyor ve süreleri ayrı ayrı ölçüyoruz.

`ConvergenceWarning` hataya çevriliyor: model `max_iter` içinde yakınsamazsa bunu gözden kaçırmayalım.

Süre bilgisayarın o anki yüküne göre çalıştırmadan çalıştırmaya değişebilir.
""")
code("""
t0 = time.perf_counter()
Xs_train = model.named_steps["on_isleme"].fit_transform(X_train)
t1 = time.perf_counter()
with warnings.catch_warnings():
    warnings.simplefilter("error", ConvergenceWarning)
    model.named_steps["lr"].fit(Xs_train, y_train)
t2 = time.perf_counter()

kodlama_suresi, egitim_suresi = t1 - t0, t2 - t1
lr = model.named_steps["lr"]
print(f"Kodlama süresi     : {kodlama_suresi:.2f} sn")
print(f"Model eğitim süresi: {egitim_suresi:.2f} sn")
print("İterasyon sayısı   :", int(lr.n_iter_.max()), "/", MODEL_PARAMETRELERI["max_iter"])
print("Model sınıfları    :", list(lr.classes_))
print("Katsayı matrisi    :", lr.coef_.shape, "(sınıf x sütun)")
""")

md("""
## 9. Oluşan sütun sayısı ve eğitimde görülmemiş kategoriler
Her girdinin kaç sütun ürettiğini, matrisin seyrekliğini ve testte eğitimde olmayan kategori içeren satırları sayıyoruz. Deney II'de concept hierarchy ve özellik seçiminin etkisini bu sayılarla karşılaştıracağız.

Konu: High-Dimensional Data.
""")
code("""
encoder = model.named_steps["on_isleme"].named_transformers_["onehot"]
Xs_test = model.named_steps["on_isleme"].transform(X_test)

satirlar = []
gorulmemis_herhangi = np.zeros(len(X_test), dtype=bool)
for sutun, kategoriler in zip(GIRDILER, encoder.categories_):
    gorulmemis = ~X_test[sutun].isin(kategoriler)
    gorulmemis_herhangi |= gorulmemis.values
    tek = (X_train[sutun].value_counts() == 1).sum()
    satirlar.append((sutun, len(kategoriler), int(tek), int(gorulmemis.sum()), X_test.loc[gorulmemis, sutun].nunique()))
boyut = pd.DataFrame(satirlar, columns=["girdi", "uretilen_sutun", "egitimde_1_kez_gorulen",
                                        "testte_gorulmemis_satir", "testte_gorulmemis_kategori"])
print(boyut.to_string(index=False))
kaydet(boyut, "experiment1_encoded_columns.csv")

toplam_sutun = Xs_train.shape[1]
yogunluk = Xs_train.nnz / (Xs_train.shape[0] * Xs_train.shape[1])
sparse_mb = (Xs_train.data.nbytes + Xs_train.indices.nbytes + Xs_train.indptr.nbytes) / 1024**2
dense_mb = Xs_train.shape[0] * Xs_train.shape[1] * 8 / 1024**2
print()
print("Toplam sütun:", toplam_sutun)
print("Testte en az bir görülmemiş kategori içeren satır:", int(gorulmemis_herhangi.sum()))
print(f"Matrisin 0 olmayan oranı: %{yogunluk*100:.3f}")
print(f"Eğitim matrisi bellek: sparse {sparse_mb:.1f} MB | dense olsaydı yaklaşık {dense_mb:.0f} MB")
""")

md("""
## 10. Tahmin ve metrikler
Test verisinde sınıf ve olasılık tahmini yapıp ortak fonksiyonla metrikleri hesaplıyoruz.

| Metrik | Anlamı |
|---|---|
| Accuracy | Doğru tahminlerin oranı |
| Balanced Accuracy | Sınıf bazındaki recall'ların ortalaması |
| Precision | "Bu sınıf" dediklerimizin kaçı doğru |
| Recall | Gerçekte bu sınıf olanların kaçını bulduk |
| F1 | Precision ve recall'un harmonik ortalaması |
| Macro | Her sınıfa eşit ağırlıkla ortalama |
| ROC-AUC (OvR) | Her sınıfı diğerlerinden olasılıkla ayırma başarısı (0,5 rastgele; 1 kusursuz) |

**Referans:** Hiç model kurmadan herkese eğitimdeki en kalabalık sınıfı söyleseydik alınacak accuracy de yazdırılıyor (ayrı bir model değil, basit oran).
""")
code("""
t0 = time.perf_counter()
y_tahmin = model.predict(X_test)
olasilik = model.predict_proba(X_test)
tahmin_suresi = time.perf_counter() - t0

metrikler = metrikleri_hesapla(y_test, y_tahmin, olasilik, lr.classes_)
egitim_metrik = metrikleri_hesapla(y_train, model.predict(X_train), model.predict_proba(X_train), lr.classes_)

ek = pd.DataFrame([
    ("egitim_suresi_sn", "genel", egitim_suresi), ("kodlama_suresi_sn", "genel", kodlama_suresi),
    ("tahmin_suresi_sn", "genel", tahmin_suresi), ("sutun_sayisi", "genel", toplam_sutun),
    ("iterasyon", "genel", int(lr.n_iter_.max())),
    ("egitim_kaydi", "genel", len(X_train)), ("test_kaydi", "genel", len(X_test))],
    columns=["metrik", "sinif", "deger"])
kaydet(pd.concat([metrikler, ek], ignore_index=True), "experiment1_metrics.csv")

genel = metrikler[metrikler.sinif.isin(["genel", "macro"])]
print("TEST - genel ve macro")
print(genel.round(4).to_string(index=False))
print()
sinif_tablo = (metrikler[metrikler.sinif.isin(SINIFLAR)]
               .pivot(index="sinif", columns="metrik", values="deger")
               .reindex(SINIFLAR)[["precision", "recall", "f1", "roc_auc_ovr", "destek"]])
print("TEST - sınıf bazında")
print(sinif_tablo.round(4).to_string())

en_kalabalik = y_train.value_counts().idxmax()
print()
print(f"Referans (herkese '{en_kalabalik}' demek) test accuracy: {(y_test == en_kalabalik).mean():.4f}")
""")

md("""
## 11. Eğitim ve test sonucu karşılaştırması
Aynı metrikleri eğitim verisinde de gösteriyoruz. Eğitim sonucu testten çok yüksekse model ezberliyor (overfitting) olabilir. Bu tablo yalnızca teşhis içindir; model ayarlarını değiştirmek için kullanılmıyor.
""")
code("""
secili = metrikler.sinif.isin(["genel", "macro"])
karsilastirma = genel[["metrik", "sinif"]].copy()
karsilastirma["egitim"] = egitim_metrik.loc[secili, "deger"].values
karsilastirma["test"] = genel["deger"].values
print(karsilastirma.round(4).to_string(index=False))
kaydet(karsilastirma, "experiment1_train_vs_test.csv")
""")

md("""
## 12. Confusion Matrix
Gerçek sınıfları (satır) tahminlerle (sütun) karşılaştırıyoruz. Soldaki grafik kayıt sayısı, sağdaki satır yüzdesidir; sağdaki köşegen her sınıfın recall değeridir.
""")
code("""
cm = confusion_matrix(y_test, y_tahmin, labels=SINIFLAR)
cm_oran = cm / cm.sum(axis=1, keepdims=True)
kaydet(pd.DataFrame(cm, index=pd.Index(SINIFLAR, name="gercek"), columns=SINIFLAR),
       "experiment1_confusion_matrix.csv", index=True)

fig, eksen = plt.subplots(1, 2, figsize=(17, 6.5))
for ax, matris, bicim, baslik in [(eksen[0], cm, "d", "Kayıt sayısı"), (eksen[1], cm_oran, ".1%", "Satır yüzdesi (recall)")]:
    sns.heatmap(matris, annot=True, fmt=bicim, cmap="Blues", xticklabels=SINIFLAR, yticklabels=SINIFLAR, ax=ax)
    ax.set_title(f"Deney I – {baslik}")
    ax.set_xlabel("Tahmin edilen sınıf"); ax.set_ylabel("Gerçek sınıf")
    ax.tick_params(axis="x", rotation=30); ax.tick_params(axis="y", rotation=0)
plt.tight_layout()
fig.savefig(FIGURES / "experiment1_confusion_matrix.png", dpi=150, bbox_inches="tight")
plt.show()

# grafiğin yorumu (sayılar koddan)
kosegen = pd.Series(np.diag(cm_oran), index=SINIFLAR)
print(f"Yorum: En iyi bulunan sınıf {kosegen.idxmax()} (recall %{kosegen.max()*100:.1f}), "
      f"en zayıf sınıf {kosegen.idxmin()} (recall %{kosegen.min()*100:.1f}).")
for i, sinif in enumerate(SINIFLAR):
    hata = pd.Series(cm_oran[i], index=SINIFLAR).drop(sinif)
    print(f"  Gerçek '{sinif}' en çok '{hata.idxmax()}' ile karıştırılıyor (%{hata.max()*100:.1f}).")
print("Tahmin sayıları:", pd.Series(y_tahmin).value_counts().reindex(SINIFLAR, fill_value=0).to_dict())
""")

md("""
## 13. ROC eğrileri (one-vs-rest)
Her sınıf için "bu sınıf / diğerleri" ROC eğrisini çiziyoruz.
""")
code("""
fig, ax = plt.subplots(figsize=(8, 7))
sira = list(lr.classes_)
for sinif in SINIFLAR:
    fpr, tpr, _ = roc_curve(y_test == sinif, olasilik[:, sira.index(sinif)])
    deger = metrikler.query("metrik == 'roc_auc_ovr' and sinif == @sinif")["deger"].iloc[0]
    ax.plot(fpr, tpr, label=f"{sinif} (AUC={deger:.3f})")
ax.plot([0, 1], [0, 1], "k--", label="Rastgele (0.5)")
ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
ax.set_title("Deney I – ROC eğrileri (one-vs-rest)"); ax.legend(loc="lower right")
fig.savefig(FIGURES / "experiment1_roc_curves.png", dpi=150, bbox_inches="tight")
plt.show()

auc = metrikler[(metrikler.metrik == "roc_auc_ovr") & metrikler.sinif.isin(SINIFLAR)].set_index("sinif")["deger"]
print(f"Yorum: Eğri sol üst köşeye ne kadar yakınsa sınıf o kadar iyi ayrılıyor. "
      f"En yüksek AUC {auc.idxmax()} ({auc.max():.3f}), en düşük {auc.idxmin()} ({auc.min():.3f}).")
print("Not: AUC olasılık sıralamasını ölçer; yüksek AUC, o sınıfın recall değerinin yüksek olduğunu göstermez.")
""")

md("""
## 14. Tahminleri ve minimum düzenleme listesini kaydetme
Test tahminlerini (Aşama 7 karşılaştırması için) ve sunumda belirtilecek zorunlu düzenlemeleri kaydediyoruz.
""")
code("""
tahminler = pd.DataFrame({"visit_id": test["visit_id"].values, "gercek": y_test.values, "tahmin": y_tahmin})
for i, sinif in enumerate(lr.classes_):
    tahminler[f"olasilik_{sinif}"] = olasilik[:, i]
kaydet(tahminler, "experiment1_predictions.csv")

duzenlemeler = pd.DataFrame([
    (1, "Hedefi boş ziyaretler çıkarıldı", f"{len(veri) - len(etiketli)} satır"),
    (2, "Seçilen 6 girdiden birinde boş değer olan satırlar çıkarıldı", f"{int(bos.sum())} satır"),
    (3, "Yalnızca 6 kategorik giriş sütunu kullanıldı; diğerleri dışarıda bırakıldı", ", ".join(GIRDILER)),
    (4, "Kategorik sütunlara one-hot encoding (sparse, gruplama yok)", f"{toplam_sutun} sütun"),
    (5, "handle_unknown='ignore': eğitimde olmayan test kategorisi hata vermesin", f"{int(gorulmemis_herhangi.sum())} test satırı"),
    (6, "max_iter yükseltildi (yakınsama için)", f"max_iter={MODEL_PARAMETRELERI['max_iter']}, kullanılan={int(lr.n_iter_.max())}"),
], columns=["no", "duzenleme", "etki"])
kaydet(duzenlemeler, "experiment1_minimum_steps.csv")
print(duzenlemeler.to_string(index=False))
print()
print("Yapılmayanlar: imputation, normalizasyon, class_weight, kategori gruplama, özellik üretme/seçme, aykırı değer ve belirsiz kayıt temizliği.")
print("Sırası belirsiz ziyaret (kullanılan veride):", int(model_verisi["sira_belirsiz"].sum()),
      "| testte:", int(test["sira_belirsiz"].sum()))
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı")
