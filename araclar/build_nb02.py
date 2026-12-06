import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Aşama 1 – Veri Bütünleştirme (Data Integration)

Giriş (Intakes) ve çıkış (Outcomes) tablolarını birleştirip **her satırı bir barınak ziyareti** olan bir tablo oluşturuyoruz.
**Bu aşamada temizleme yapmıyoruz:** satır silmiyor, değer düzeltmiyor ve eksik doldurmuyoruz.
""")

md("""
## 1. Verileri okuma
İki ham dosyayı okuyoruz ve her satıra bir sıra numarası veriyoruz. Sıra numarası sayesinde hangi giriş satırının hangi çıkış satırıyla eşleştiğini izleyebilir ve bir çıkışın iki kez kullanılmadığını kontrol edebiliriz.

Konu: Data Integration.
""")
code("""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

print("Python:", sys.executable)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

KOK = Path.cwd().parent
RAW = KOK / "data" / "raw"
PROCESSED = KOK / "data" / "processed"
RESULTS = KOK / "results"

def kaydet(df, ad, index=False):
    df.to_csv(RESULTS / ad, index=index, encoding="utf-8-sig")  # utf-8-sig: Excel Türkçe karakteri doğru açsın

def boyut_yaz(ad, df):
    print(f"{ad}: {df.shape[0]} satır, {df.shape[1]} sütun, {int(df.isna().sum().sum())} eksik hücre")

intakes = pd.read_csv(RAW / "intakes.csv")
outcomes = pd.read_csv(RAW / "outcomes.csv")
intakes.insert(0, "intake_row_id", np.arange(len(intakes)))
outcomes.insert(0, "outcome_row_id", np.arange(len(outcomes)))
boyut_yaz("Intakes", intakes)
boyut_yaz("Outcomes", outcomes)
""")

md("""
## 2. Birebir tekrarlı satırlar
Tekrarları **silmeden önce** sayıyoruz (sıra numarası hariç bütün sütunlar aynı). Tekrarların eşleştirmeyi nasıl etkilediğini sonradan raporlayacağız.

Konu: Duplicate Records.
""")
code("""
intakes["giris_birebir_tekrar"] = intakes.drop(columns="intake_row_id").duplicated(keep=False)
outcomes["cikis_birebir_tekrar"] = outcomes.drop(columns=["outcome_row_id"]).duplicated(keep=False)

for ad, df, bayrak, rid in [("Intakes", intakes, "giris_birebir_tekrar", "intake_row_id"),
                           ("Outcomes", outcomes, "cikis_birebir_tekrar", "outcome_row_id")]:
    fazla = df.drop(columns=[rid, bayrak]).duplicated().sum()
    print(f"{ad}: fazla kopya = {fazla}, tekrar grubundaki tüm satırlar = {df[bayrak].sum()}")
""")

md("""
## 3. Sütun adlarını ortak biçime getirme
Sütun adlarını küçük harfli, alt çizgili hale getiriyoruz. Çıkış tablosundan gelen sütunlara `outcome_` ön eki veriyoruz. İki tabloda aynı adlı sütunlar (`DateTime`, `Breed`...) karışmasın. `outcome_` ile başlayan sütunlar çıkış bilgisidir ve **modele girdi olamaz**.

Konu: Schema Integration (Şema Bütünleştirme).
""")
code("""
giris = intakes.rename(columns={
    "Animal ID": "animal_id", "Name": "name", "DateTime": "intake_datetime", "MonthYear": "intake_monthyear",
    "Found Location": "found_location", "Intake Type": "intake_type", "Intake Condition": "intake_condition",
    "Animal Type": "animal_type", "Sex upon Intake": "sex_upon_intake", "Age upon Intake": "age_upon_intake",
    "Breed": "breed", "Color": "color"})

cikis = outcomes.rename(columns={
    "Animal ID": "animal_id", "Date of Birth": "outcome_date_of_birth", "Name": "outcome_name",
    "DateTime": "outcome_datetime", "MonthYear": "outcome_monthyear", "Outcome Type": "outcome_type",
    "Outcome Subtype": "outcome_subtype", "Animal Type": "outcome_animal_type",
    "Sex upon Outcome": "outcome_sex", "Age upon Outcome": "outcome_age",
    "Breed": "outcome_breed", "Color": "outcome_color"})
print(list(giris.columns))
print(list(cikis.columns))
""")

md("""
## 4. Tarihleri `datetime` türüne çevirme
Metin halindeki tarihleri gerçek tarih türüne çeviriyoruz. Çıkış tarihinde ilk 19 karakteri alıyoruz (sondaki `-05:00` eki atılıyor, yazan yerel saat korunuyor). Tarihleri sıralamak ve karşılaştırmak için. Çevrilemeyen değer olursa kod hata verir; sessizce boşa dönmez.

Ayrıca `..._gun` (saatsiz tarih) ve `cikis_saat_yok` (saat 00:00:00) sütunlarını oluşturuyoruz.

Konu: Data Transformation / Schema Integration.
""")
code("""
giris["intake_datetime"] = pd.to_datetime(giris["intake_datetime"], format="%m/%d/%Y %I:%M:%S %p")
cikis["outcome_datetime"] = pd.to_datetime(cikis["outcome_datetime"].str[:19], format="%Y-%m-%dT%H:%M:%S")

giris["giris_gun"] = giris["intake_datetime"].dt.normalize()
cikis["cikis_gun"] = cikis["outcome_datetime"].dt.normalize()
giris["giris_saati_00"] = giris["intake_datetime"] == giris["giris_gun"]
cikis["cikis_saat_yok"] = cikis["outcome_datetime"] == cikis["cikis_gun"]

print("Giriş: saati 00:00 olan =", giris["giris_saati_00"].sum())
print("Çıkış: saati 00:00 olan =", cikis["cikis_saat_yok"].sum())
""")

md("""
## 5. Eşleştirme kuralı
Her hayvanın girişleri ve çıkışları kronolojik sıralanır. Bir çıkış, bir girişe ancak şu **aralıktaysa** aday olur:

| Çıkışın durumu | Alt sınır | Üst sınır (aynı hayvanın sonraki girişi varsa) |
|---|---|---|
| Saati var | çıkış zamanı ≥ giriş zamanı | çıkış zamanı < sonraki giriş zamanı |
| Saati 00:00 | çıkış günü ≥ giriş günü | çıkış günü ≤ sonraki giriş günü |

- Aday yoksa giriş **eşleşmemiş** sayılır.
- Birden fazla aday varsa kronolojik olarak ilki seçilir (aynı günde saati olan, saatsizden önce gelir).
- Kullanılan çıkış bir daha kullanılmaz.
- Alt sınırda eşitliğe izin veriyoruz (aynı dakikada giriş–çıkış); bunları işaretleyip sayıyoruz.

**Sırası belirlenemeyen (`sira_belirsiz`) durumlar:**
1. `saatsiz_ayni_gun`: saatsiz çıkış, girişle aynı günde (girişten sonra mı, bilinemiyor).
2. `iki_ziyarete_uyuyor`: saatsiz çıkış, aynı hayvanın birden fazla giriş aralığına uyuyor.
3. `ayni_gunde_birden_fazla_aday`: seçilen günde birden fazla aday var ve en az biri saatsiz.
4. `ayni_anda_iki_giris`: aynı hayvanın aynı tarih-saatte birden fazla giriş satırı var.
5. `giris_cikis_ayni_an`: saatli çıkış, girişle tamamen aynı zamanda.

Konu: Entity Identification (Nesne Tanımlama).
""")
code("""
def eslestir(giris, cikis):
    # her hayvanın çıkışları: önce güne, aynı günde saatli olanlar önce, sonra saate göre
    cikis_sirali = cikis.sort_values(["animal_id", "cikis_gun", "cikis_saat_yok", "outcome_datetime", "outcome_row_id"])
    cikislar = {}
    for r in cikis_sirali[["animal_id", "outcome_row_id", "outcome_datetime", "cikis_gun", "cikis_saat_yok"]].itertuples(index=False):
        cikislar.setdefault(r.animal_id, []).append(r)

    giris_sirali = giris.sort_values(["animal_id", "intake_datetime", "intake_row_id"])
    sonuc = []
    for hayvan, grup in giris_sirali.groupby("animal_id", sort=False):
        girisler = list(grup[["intake_row_id", "intake_datetime", "giris_gun"]].itertuples(index=False))
        adaylar_cikis = cikislar.get(hayvan, [])

        # 1) her giriş için aralığa uyan çıkışları bul
        uygun = []
        for i, g in enumerate(girisler):
            sonraki = girisler[i + 1] if i + 1 < len(girisler) else None
            liste = []
            for c in adaylar_cikis:
                if c.cikis_saat_yok:   # sadece gün karşılaştır
                    ok = c.cikis_gun >= g.giris_gun and (sonraki is None or c.cikis_gun <= sonraki.giris_gun)
                else:                  # tarih + saat karşılaştır
                    ok = c.outcome_datetime >= g.intake_datetime and (sonraki is None or c.outcome_datetime < sonraki.intake_datetime)
                if ok:
                    liste.append(c)
            uygun.append(liste)

        # bir çıkış kaç girişin aralığına uyuyor?
        kac_girise_uyuyor = {}
        for liste in uygun:
            for c in liste:
                kac_girise_uyuyor[c.outcome_row_id] = kac_girise_uyuyor.get(c.outcome_row_id, 0) + 1
        zaman_sayisi = grup["intake_datetime"].value_counts()

        # 2) kronolojik sırayla, kullanılmamış ilk adayı seç
        kullanilan = set()
        for g, liste in zip(girisler, uygun):
            bos = [c for c in liste if c.outcome_row_id not in kullanilan]
            if not bos:
                continue
            c = bos[0]
            kullanilan.add(c.outcome_row_id)

            nedenler = []
            if c.cikis_saat_yok and c.cikis_gun == g.giris_gun:
                nedenler.append("saatsiz_ayni_gun")
            if c.cikis_saat_yok and kac_girise_uyuyor[c.outcome_row_id] > 1:
                nedenler.append("iki_ziyarete_uyuyor")
            ayni_gun = [a for a in bos if a.cikis_gun == c.cikis_gun]
            if len(ayni_gun) > 1 and any(a.cikis_saat_yok for a in ayni_gun):
                nedenler.append("ayni_gunde_birden_fazla_aday")
            if zaman_sayisi[g.intake_datetime] > 1:
                nedenler.append("ayni_anda_iki_giris")
            if not c.cikis_saat_yok and c.outcome_datetime == g.intake_datetime:
                nedenler.append("giris_cikis_ayni_an")

            sonuc.append((g.intake_row_id, c.outcome_row_id,
                          "sadece_gun" if c.cikis_saat_yok else "tarih_saat",
                          bool(nedenler), ";".join(nedenler)))
    return pd.DataFrame(sonuc, columns=["intake_row_id", "outcome_row_id", "eslesme_yontemi", "sira_belirsiz", "belirsizlik_nedeni"])
""")

md("""
## 6. Kuralı küçük bir örnekle test etme
Elle yazılmış küçük bir örnekte fonksiyonun beklediğimiz sonucu verdiğini kontrol ediyoruz. Bu örnek **veri setine eklenmez**, yalnızca kod testidir.

- A: iki ziyaret; ikinci girişin çıkışı yanlışlıkla birinciye gitmemeli.
- B: aynı gün giriş–çıkış ve çıkış saatsiz.
- C: ilk girişin çıkışı kayıp; ikinci girişin çıkışını **almamalı**.
""")
code("""
t = pd.to_datetime
ornek_giris = pd.DataFrame({"intake_row_id": range(5), "animal_id": list("AABCC"),
    "intake_datetime": t(["2020-01-01 10:00", "2020-02-01 10:00", "2020-03-01 10:00", "2020-04-01 10:00", "2020-05-01 10:00"])})
ornek_cikis = pd.DataFrame({"outcome_row_id": range(4), "animal_id": list("AABC"),
    "outcome_datetime": t(["2020-01-05 12:00", "2020-02-03 12:00", "2020-03-01 00:00", "2020-05-02 09:00"])})
ornek_giris["giris_gun"] = ornek_giris["intake_datetime"].dt.normalize()
ornek_cikis["cikis_gun"] = ornek_cikis["outcome_datetime"].dt.normalize()
ornek_cikis["cikis_saat_yok"] = ornek_cikis["outcome_datetime"] == ornek_cikis["cikis_gun"]

test = eslestir(ornek_giris, ornek_cikis)
display(test)
assert dict(zip(test.intake_row_id, test.outcome_row_id)) == {0: 0, 1: 1, 2: 2, 4: 3}
print("Test geçti.")
""")

md("""
## 7. Eşleştirmeyi gerçek veriye uygulama ve kontrol
Fonksiyonu çalıştırıyoruz ve kuralların ihlal edilmediğini `assert` ile doğruluyoruz. Yanlış eşleşme, sonraki bütün sonuçları bozar.
""")
code("""
eslesme = eslestir(giris, cikis)

ziyaret = (eslesme.merge(giris, on="intake_row_id", validate="one_to_one")
                  .merge(cikis.drop(columns="animal_id").assign(animal_id_cikis=cikis["animal_id"]),
                         on="outcome_row_id", validate="one_to_one"))

# Kontroller
assert eslesme["intake_row_id"].is_unique, "bir giriş iki kez kullanılmış"
assert eslesme["outcome_row_id"].is_unique, "bir çıkış iki kez kullanılmış"
assert (ziyaret["animal_id"] == ziyaret["animal_id_cikis"]).all()
saatli = ziyaret["eslesme_yontemi"] == "tarih_saat"
assert (ziyaret.loc[saatli, "outcome_datetime"] >= ziyaret.loc[saatli, "intake_datetime"]).all()
assert (ziyaret.loc[~saatli, "cikis_gun"] >= ziyaret.loc[~saatli, "giris_gun"]).all()

# sonraki giriş sınırı
sirali = giris.sort_values(["animal_id", "intake_datetime", "intake_row_id"]).copy()
sirali["sonraki_giris"] = sirali.groupby("animal_id")["intake_datetime"].shift(-1)
k = ziyaret.merge(sirali[["intake_row_id", "sonraki_giris"]], on="intake_row_id")
var = k["sonraki_giris"].notna()
s = k["eslesme_yontemi"] == "tarih_saat"
assert (k.loc[var & s, "outcome_datetime"] < k.loc[var & s, "sonraki_giris"]).all()
assert (k.loc[var & ~s, "cikis_gun"] <= k.loc[var & ~s, "sonraki_giris"].dt.normalize()).all()
ziyaret = ziyaret.drop(columns="animal_id_cikis")
print("Bütün kontroller geçti.")
print("Eşleşen ziyaret sayısı:", len(ziyaret))
""")

md("""
## 8. Eşleşme yöntemi ve belirsizlikler
Kaç eşleşmenin tarih+saat ile, kaçının yalnızca gün ile yapıldığını ve kaçının sırasının belirlenemediğini sayıyoruz.

Bir ziyarette birden fazla belirsizlik nedeni olabileceğinden neden sayılarının toplamı, belirsiz ziyaret sayısından büyük olabilir.
""")
code("""
yontem = ziyaret["eslesme_yontemi"].value_counts()
yontem_tablo = pd.DataFrame({"adet": yontem, "oran_%": (yontem / len(ziyaret) * 100).round(2)})
print(yontem_tablo)
print()
print("Sırası belirsiz ziyaret:", ziyaret["sira_belirsiz"].sum(), f"(%{ziyaret['sira_belirsiz'].mean()*100:.2f})")
nedenler = ziyaret.loc[ziyaret["sira_belirsiz"], "belirsizlik_nedeni"].str.split(";").explode().value_counts()
print(nedenler.to_string())
kaydet(yontem_tablo, "stage1_match_method.csv", index=True)
kaydet(nedenler.rename_axis("neden").rename("adet").reset_index(), "stage1_ambiguity_reasons.csv")
""")

md("""
## 9. Eşleşmeyen girişler
Çıkışı bulunamayan girişleri nedenlerine göre ayırıyoruz. Bunların bir kısmı veri döneminin sonunda hâlâ barınakta olabilir, bir kısmında çıkış kaydı eksik olabilir. Veri bize hangisi olduğunu **kesin söylemez**; yalnızca gözlenen durumu raporluyoruz.

Konu: Data Auditing / Missing Records.
""")
code("""
eslesmeyen_giris = giris[~giris["intake_row_id"].isin(eslesme["intake_row_id"])].copy()
eslesmeyen_giris = eslesmeyen_giris.merge(sirali[["intake_row_id", "sonraki_giris"]], on="intake_row_id", how="left")
cikisli_hayvan = set(cikis["animal_id"])

def giris_nedeni(r):
    if r.animal_id not in cikisli_hayvan:
        return "hayvanın hiç çıkış kaydı yok"
    if r.sonraki_giris == r.intake_datetime:
        return "aynı anda ikinci giriş satırı var"
    if pd.notna(r.sonraki_giris):
        return "sonraki girişten önce uygun çıkış yok"
    return "son girişinden sonra uygun (boşta) çıkış yok"

eslesmeyen_giris["neden"] = eslesmeyen_giris.apply(giris_nedeni, axis=1)
print("Eşleşmeyen giriş:", len(eslesmeyen_giris), "/", len(giris))
g_ozet = eslesmeyen_giris["neden"].value_counts()
print(g_ozet.to_string())
print()
print("Eşleşmeyen girişlerin yıllara dağılımı:")
print(eslesmeyen_giris["intake_datetime"].dt.year.value_counts().sort_index().to_string())
print("Veri döneminin son 90 gününde girenler:",
      (eslesmeyen_giris["intake_datetime"] >= giris["intake_datetime"].max() - pd.Timedelta(days=90)).sum())
print("Birebir tekrar grubunda olan:", eslesmeyen_giris["giris_birebir_tekrar"].sum())
kaydet(eslesmeyen_giris.drop(columns=["giris_gun"]), "stage1_unmatched_intakes.csv")
""")

md("""
## 10. Eşleşmeyen çıkışlar ve girişinden önce görünen çıkışlar
Hiçbir girişle eşleşmeyen çıkışları ayırıyoruz. "Girişinden önce görünen çıkış": hayvanın **ilk giriş kaydından önce** tarihli çıkış (saatsiz çıkışta yalnızca gün karşılaştırılır). Örneğin hayvan veri döneminden (Ekim 2013) önce girmiş olabilir ya da giriş kaydı eksik olabilir. Hangisi olduğu veriden kesin anlaşılamaz.

Konu: Inconsistent Data.
""")
code("""
eslesmeyen_cikis = cikis[~cikis["outcome_row_id"].isin(eslesme["outcome_row_id"])].copy()
ilk_giris = giris.groupby("animal_id")["intake_datetime"].min()
eslesmeyen_cikis["ilk_giris"] = eslesmeyen_cikis["animal_id"].map(ilk_giris)

giris_yok = eslesmeyen_cikis["ilk_giris"].isna()
once = np.where(eslesmeyen_cikis["cikis_saat_yok"],
                eslesmeyen_cikis["cikis_gun"] < eslesmeyen_cikis["ilk_giris"].dt.normalize(),
                eslesmeyen_cikis["outcome_datetime"] < eslesmeyen_cikis["ilk_giris"])
eslesmeyen_cikis["neden"] = np.select(
    [giris_yok, once], ["hayvanın hiç giriş kaydı yok", "ilk girişinden önce görünen çıkış"],
    default="girişi var ama boşta uygun giriş yok (fazla çıkış)")

print("Eşleşmeyen çıkış:", len(eslesmeyen_cikis), "/", len(cikis))
print(eslesmeyen_cikis["neden"].value_counts().to_string())
print()
print("Birebir tekrar grubunda olan:", eslesmeyen_cikis["cikis_birebir_tekrar"].sum())
erken = eslesmeyen_cikis[eslesmeyen_cikis["neden"] == "ilk girişinden önce görünen çıkış"]
print("'Önce görünen' çıkışların yılları:")
print(erken["outcome_datetime"].dt.year.value_counts().sort_index().to_string())

# saatsiz eşleşmelerde ham zaman girişten önce görünür (00:00 < giriş saati)
ham_once = (ziyaret["outcome_datetime"] < ziyaret["intake_datetime"]).sum()
print()
print("Eşleşenlerden ham zamanı girişten önce görünen (aynı gün, saatsiz):", ham_once)
kaydet(eslesmeyen_cikis.drop(columns=["cikis_gun"]), "stage1_unmatched_outcomes.csv")
""")

md("""
## 11. Girişte saati 00:00 olan kayıtlar
Bu kayıtları ayrıca inceliyoruz. Girişte 00:00 gerçek gece yarısı mı yoksa eksik saat mi, veriden bilinemiyor. Eşleştirmede yazılı zamanı olduğu gibi kullandık.

Ayrıca saati 00:00 olan bir **sonraki giriş**, önceki ziyaretin saatli bir çıkışını aynı gün içinde dışarıda bırakabilir; bunu da kontrol ediyoruz.
""")
code("""
g00 = giris[giris["giris_saati_00"]].merge(
    eslesme[["intake_row_id", "eslesme_yontemi", "sira_belirsiz", "belirsizlik_nedeni"]], on="intake_row_id", how="left")
g00["eslesme_yontemi"] = g00["eslesme_yontemi"].fillna("eşleşmedi")
print("00:00 saatli giriş:", len(g00))
print(g00["eslesme_yontemi"].value_counts().to_string())
print("Bunlardan sırası belirsiz:", int(g00["sira_belirsiz"].eq(True).sum()))

onceki = sirali.copy()
onceki["sonraki_00"] = onceki.groupby("animal_id")["giris_saati_00"].shift(-1).eq(True)
etkilenen = 0
bos_cikis = eslesmeyen_cikis[~eslesmeyen_cikis["cikis_saat_yok"]]
for r in onceki[onceki["sonraki_00"] & onceki["intake_row_id"].isin(eslesmeyen_giris["intake_row_id"])].itertuples():
    ayni = bos_cikis[(bos_cikis["animal_id"] == r.animal_id) & (bos_cikis["cikis_gun"] == r.sonraki_giris.normalize())]
    etkilenen += int(len(ayni) > 0)
print("00:00'lı sonraki giriş yüzünden dışarıda kalmış olabilecek önceki ziyaret:", etkilenen)
kaydet(g00.drop(columns=["giris_gun"]), "stage1_intake_midnight.csv")
""")

md("""
## 12. Birebir tekrarların eşleştirmeye etkisi
Tekrar grubundaki satırların kaçının eşleştiğini ve veri tablosunda **birbirinin aynısı olan ziyaret** oluşup oluşmadığını sayıyoruz. Hâlâ silmiyoruz.

Konu: Duplicate Records.
""")
code("""
print("Tekrar grubundaki giriş satırı:", giris["giris_birebir_tekrar"].sum(),
      "| eşleşen:", ziyaret["giris_birebir_tekrar"].sum())
print("Tekrar grubundaki çıkış satırı:", cikis["cikis_birebir_tekrar"].sum(),
      "| eşleşen:", ziyaret["cikis_birebir_tekrar"].sum())

veri_sutunlari = [c for c in ziyaret.columns if c not in ["intake_row_id", "outcome_row_id", "eslesme_yontemi",
                  "sira_belirsiz", "belirsizlik_nedeni", "giris_birebir_tekrar", "cikis_birebir_tekrar"]]
print("Birbirinin aynısı olan ziyaretlerde fazla kopya:", ziyaret.duplicated(subset=veri_sutunlari).sum())
""")

md("""
## 13. Ziyaret sayısı dağılımı
Eşleşen ziyaretlerde her hayvanın kaç ziyareti olduğunu sayıyoruz. Birden fazla ziyareti olan hayvanlar yüzünden eğitim–test ayrımını `animal_id` gruplarına göre yapacağız.
""")
code("""
ziyaret_sayisi = ziyaret.groupby("animal_id").size()
dagilim = ziyaret_sayisi.value_counts().sort_index().rename_axis("ziyaret_sayisi").rename("hayvan_sayisi").reset_index()
print(dagilim.to_string(index=False))
print()
print("Eşleşen ziyareti olan hayvan:", len(ziyaret_sayisi))
print("Birden fazla ziyareti olan hayvan:", (ziyaret_sayisi > 1).sum())
print("Bu hayvanlara ait ziyaret:", int(ziyaret_sayisi[ziyaret_sayisi > 1].sum()))
kaydet(dagilim, "stage1_visit_count_distribution.csv")
""")

md("""
## 14. Giriş–çıkış tutarlılık kontrolü
Aynı ziyarette `animal_type`, `breed`, `color` ve `name` girişte ve çıkışta aynı mı diye bakıyoruz. Metinleri **olduğu gibi** karşılaştırıyoruz (iki tarafı da boş olan isim aynı sayılır). Düzeltme yapmıyoruz.

Konu: Data Value Conflict Detection (Veri Değeri Çelişkileri).
""")
code("""
sonuclar = []
farkli_herhangi = pd.Series(False, index=ziyaret.index)
for g_s, c_s in [("animal_type", "outcome_animal_type"), ("breed", "outcome_breed"),
                 ("color", "outcome_color"), ("name", "outcome_name")]:
    farkli = ziyaret[g_s].fillna("") != ziyaret[c_s].fillna("")
    sonuclar.append((g_s, int(farkli.sum()), round(farkli.mean() * 100, 3)))
    if g_s != "name":
        farkli_herhangi |= farkli
tutarlilik = pd.DataFrame(sonuclar, columns=["ozellik", "farkli_ziyaret", "oran_%"])
print(tutarlilik.to_string(index=False))
print("animal_type / breed / color'dan en az biri farklı ziyaret:", farkli_herhangi.sum())
kaydet(tutarlilik, "stage1_consistency_summary.csv")
sutunlar = ["intake_row_id", "outcome_row_id", "animal_id", "animal_type", "outcome_animal_type",
            "breed", "outcome_breed", "color", "outcome_color"]
kaydet(ziyaret.loc[farkli_herhangi, sutunlar], "stage1_inconsistent_records.csv")
display(ziyaret.loc[farkli_herhangi, sutunlar].head())
""")

md("""
## 15. `Disposal` sınıfı hangi gruba girmeli?
**Karar kuralı (analizden önce belirlendi):** Disposal kayıtlarının büyük çoğunluğu giriş bilgilerine göre ölü getirilmiş veya ölmüş hayvanlarsa `Euthanasia/Died`, değilse `Other`. Disposal ile biten eşleşmiş ziyaretlerin `intake_type` ve `intake_condition` dağılımına bakıyoruz.

Kontrol için ham `outcome_subtype` dağılımını da gösteriyoruz (yalnızca sınıf tanımını anlamak için; modele **girmeyecek**).
""")
code("""
d = ziyaret[ziyaret["outcome_type"] == "Disposal"]
print("Ham Disposal kaydı:", (cikis["outcome_type"] == "Disposal").sum(), "| eşleşen:", len(d))
for sutun in ["intake_type", "intake_condition", "animal_type", "outcome_subtype"]:
    s = d[sutun].fillna("(boş)").value_counts()
    tablo = pd.DataFrame({"adet": s, "oran_%": (s / len(d) * 100).round(2)})
    print()
    print(f"--- Disposal: {sutun} ---")
    print(tablo.to_string())
    kaydet(tablo, f"stage1_disposal_{sutun}.csv", index=True)

print()
print("--- intake_type x intake_condition ---")
capraz = pd.crosstab(d["intake_type"], d["intake_condition"], margins=True, margins_name="Toplam")
print(capraz.to_string())
kaydet(capraz, "stage1_disposal_type_x_condition.csv", index=True)
print()
print("Veri setindeki bütün intake_condition değerleri:", sorted(giris["intake_condition"].unique()))
""")

md("""
### Karar
Giriş tablosundaki `intake_condition` değerleri arasında **"ölü" anlamına gelen bir kategori yok** (yukarıdaki listeye bakınız). Yani giriş bilgileri, Disposal hayvanlarının çoğunun ölü getirildiğini veya öldüğünü **göstermiyor**.
Belirlenen kurala göre `Disposal` → **Other**.
""")

md("""
## 16. Hedef sınıfları gruplama
Ham `outcome_type` değerlerini 5 sınıfa eşliyoruz. Boş hedefler **boş kalıyor**. Eşlemede olmayan yeni bir değer çıkarsa kod hata verir.

`Rto-Adopt → Return to Owner` bizim kararımızdır; resmi tanımı doğrulanmamıştır.

Konu: Concept Hierarchy / Data Transformation.
""")
code("""
SINIF_ESLEME = {
    "Adoption": "Adoption",
    "Transfer": "Transfer",
    "Return to Owner": "Return to Owner",
    "Rto-Adopt": "Return to Owner",
    "Euthanasia": "Euthanasia/Died",
    "Died": "Euthanasia/Died",
    "Disposal": "Other",
    "Missing": "Other",
    "Relocate": "Other",
    "Stolen": "Other",
    "Lost": "Other",
}
bilinmeyen = set(cikis["outcome_type"].dropna()) - set(SINIF_ESLEME)
assert not bilinmeyen, f"eşlemede olmayan değer: {bilinmeyen}"

ziyaret["target"] = ziyaret["outcome_type"].map(SINIF_ESLEME)

esleme_tablo = (ziyaret.assign(outcome_type=ziyaret["outcome_type"].fillna("(boş)"),
                               target=ziyaret["target"].fillna("(boş)"))
                .groupby(["target", "outcome_type"]).size().rename("ziyaret").reset_index())
print(esleme_tablo.to_string(index=False))
kaydet(esleme_tablo, "stage1_target_mapping.csv")

sayim = ziyaret["target"].value_counts(dropna=False)
dolu = ziyaret["target"].notna().sum()
sinif = pd.DataFrame({"ziyaret": sayim,
                      "oran_%_dolu_hedefler": np.where(sayim.index.isna(), np.nan, (sayim / dolu * 100).round(2))})
sinif.index = sinif.index.fillna("(boş)")
print()
print(sinif.to_string())
print("Dolu hedef sayısı:", dolu)
sayilar = ziyaret["target"].value_counts()
print(f"En büyük / en küçük sınıf oranı: {sayilar.max() / sayilar.min():.1f}")
kaydet(sinif.rename_axis("sinif"), "stage1_class_distribution.csv", index=True)
""")

md("""
## 17. Birleştirilmiş tabloyu kaydetme
Yalnızca **eşleşen** ziyaretleri `data/processed/visits_raw.csv` dosyasına yazıyoruz. Eşleşmeyenler `results/` altında ayrı dosyalarda.

Değerlerde temizleme yok. Eklenenler: sıra numaraları, eşleşme bilgisi, işaret sütunları ve `target`.

⚠️ `outcome_` ile başlayan sütunlar, `target`, `cikis_gun`, `cikis_saat_yok`, `cikis_birebir_tekrar`, `outcome_row_id`, `eslesme_yontemi`, `sira_belirsiz` ve `belirsizlik_nedeni` çıkış bilgisinden gelir; **model girdisi olamaz**.
""")
code("""
ziyaret = ziyaret.sort_values(["animal_id", "intake_datetime", "intake_row_id"]).reset_index(drop=True)
ziyaret.insert(0, "visit_id", np.arange(len(ziyaret)))
cikti = ziyaret.drop(columns=["giris_gun", "cikis_gun"])
cikti.to_csv(PROCESSED / "visits_raw.csv", index=False, encoding="utf-8")

geri = pd.read_csv(PROCESSED / "visits_raw.csv", low_memory=False)
assert geri.shape == cikti.shape
boyut_yaz("visits_raw.csv", geri)
print()
print("Eksik hücresi olan sütunlar:")
e = geri.isna().sum()
print(e[e > 0].to_string())
print()
print(list(geri.columns))

ozet = pd.DataFrame([
    ("giriş satırı", len(giris)), ("çıkış satırı", len(cikis)), ("eşleşen ziyaret", len(ziyaret)),
    ("eşleşmeyen giriş", len(eslesmeyen_giris)), ("eşleşmeyen çıkış", len(eslesmeyen_cikis)),
    ("tarih+saat ile eşleşme", int((ziyaret.eslesme_yontemi == "tarih_saat").sum())),
    ("sadece gün ile eşleşme", int((ziyaret.eslesme_yontemi == "sadece_gun").sum())),
    ("sırası belirsiz ziyaret", int(ziyaret.sira_belirsiz.sum())),
    ("hedefi boş ziyaret", int(ziyaret.target.isna().sum())),
], columns=["olcu", "deger"])
assert len(ziyaret) + len(eslesmeyen_giris) == len(giris)
assert len(ziyaret) + len(eslesmeyen_cikis) == len(cikis)
kaydet(ozet, "stage1_summary.csv")
print(ozet.to_string(index=False))
""")

md("""
## 18. Gizli eksik değerler (Disguised Missing Values) – yalnızca kayıt
Ham dosyaları her hücre yazıldığı gibi okuyup eksikliği ifade eden metinleri sütun sütun sayıyoruz. **Hiçbir değeri değiştirmiyoruz.** Aşama 3 ve 6'da kullanılacak.

- `tam_eslesme`: hücrenin tamamı bu değer.
- `icinde_geciyor`: değer daha uzun bir metnin içinde "unknown" geçiriyor (ör. karma cins yazımı); bunlar otomatik olarak eksik **sayılmamalı**, incelenmeli.
- `gercek_bos`: hücre gerçekten boş (gizli değil, karşılaştırma için).

Konu: Missing Values / Data Auditing.
""")
code("""
IZLENEN = ["null", "na", "n/a", "nan", "none", "unknown", "unk", "?", "-", "not available", "missing value"]
kayitlar = []
for tablo_adi, dosya in [("Intakes", "intakes.csv"), ("Outcomes", "outcomes.csv")]:
    ham = pd.read_csv(RAW / dosya, dtype=str, keep_default_na=False)
    for sutun in ham.columns:
        temiz = ham[sutun].str.strip()
        kucuk = temiz.str.lower()
        if (temiz == "").sum():
            kayitlar.append((tablo_adi, sutun, "(boş hücre)", "gercek_bos", int((temiz == "").sum())))
        tam = kucuk.isin(IZLENEN)
        for yazim, adet in temiz[tam].value_counts().items():
            kayitlar.append((tablo_adi, sutun, yazim, "tam_eslesme", int(adet)))
        icinde = kucuk.str.contains("unknown", regex=False) & ~tam
        if icinde.sum():
            kayitlar.append((tablo_adi, sutun, "...unknown...", "icinde_geciyor", int(icinde.sum())))

gizli = pd.DataFrame(kayitlar, columns=["tablo", "sutun", "yazilan_deger", "tur", "adet"])
satir = {"Intakes": len(giris), "Outcomes": len(cikis)}
gizli["oran_%"] = (gizli["adet"] / gizli["tablo"].map(satir) * 100).round(3)
print(gizli.to_string(index=False))
kaydet(gizli, "disguised_missing_values.csv")
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı")
