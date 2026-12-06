import sys
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Aşama 0 – Ortam ve Dosya Keşfi

Bu defterde veriyi **sadece inceliyoruz**. Temizleme, birleştirme veya modelleme yapmıyoruz.
`data/raw` içindeki orijinal dosyalar değiştirilmez.
""")

md("""
## 1. Kütüphaneler ve dosya yolları
Gerekli kütüphaneleri yüklüyoruz ve klasör yollarını tanımlıyoruz. `pandas` tablo işlemleri için, `Path` ise dosya yollarını güvenli kurmak için kullanılır.

Konu: Data Understanding (Veriyi Tanıma).
""")
code("""
import sys
from pathlib import Path
import pandas as pd

print("Python:", sys.executable)
print("pandas:", pd.__version__)

pd.set_option("display.max_columns", None)  # tüm sütunlar görünsün
pd.set_option("display.width", 200)

# Defter notebooks/ klasöründe olduğu için bir üst klasör proje köküdür
KOK = Path.cwd().parent
RAW = KOK / "data" / "raw"
RESULTS = KOK / "results"

sorted(p.name for p in RAW.glob("*.csv"))
""")

md("""
## 2. Dosyaları okuma
İki CSV dosyasını okuyoruz. Hangi dosyanın giriş (Intakes), hangisinin çıkış (Outcomes) olduğunu dosya adına değil **sütunlarına** bakarak belirliyoruz.
`Intake Type` sütunu olan dosya giriş, `Outcome Type` sütunu olan dosya çıkış tablosudur.

Konu: Data Collection / Data Understanding.
""")
code("""
tablolar = {}
for dosya in sorted(RAW.glob("*.csv")):
    df = pd.read_csv(dosya)
    if "Intake Type" in df.columns:
        tablolar["Intakes"] = df
        print(dosya.name, "-> Intakes (giriş)")
    elif "Outcome Type" in df.columns:
        tablolar["Outcomes"] = df
        print(dosya.name, "-> Outcomes (çıkış)")

intakes = tablolar["Intakes"]
outcomes = tablolar["Outcomes"]
""")

md("""
## 3. Boyut, sütun adları ve veri tipleri
Satır/sütun sayısını ve her sütunun pandas veri tipini (dtype) yazdırıyoruz. Tarih ya da yaş gibi sütunların metin olarak okunup okunmadığını görmek için.

Konu: Attribute Types (Öznitelik Türleri) – ayrıntılı sınıflandırma Aşama 3'te yapılacak.
""")
code("""
for ad, df in tablolar.items():
    print(f"=== {ad}: {df.shape[0]} satır, {df.shape[1]} sütun ===")
    print(df.dtypes.to_string())
    print()
""")

md("""
## 4. İlk 5 satır
Her tablodan ilk 5 kaydı gösteriyoruz. Değerlerin biçimini (tarih, yaş, cins, renk) gözle görmek için.

Konu: Data Matrix (Veri Matrisi): satırlar nesne, sütunlar öznitelik.
""")
code("""
print("INTAKES")
display(intakes.head())
print("OUTCOMES")
display(outcomes.head())
""")

md("""
## 5. Eksik değer sayısı ve oranı
Her sütundaki boş (NaN) değerleri sayıyoruz. Hangi sütunlarda eksik veri problemi olduğunu görmek için.

**Dikkat:** `pandas.read_csv` boş hücrelerin yanında `NULL`, `NA`, `N/A` gibi bazı **metinleri de** otomatik olarak NaN sayar.

Konu: Missing Values (Eksik Değerler).
""")
code("""
eksik_listesi = []
for ad, df in tablolar.items():
    tablo = pd.DataFrame({
        "tablo": ad,
        "sutun": df.columns,
        "eksik_sayisi": df.isna().sum().values,
        "eksik_orani_%": (df.isna().mean() * 100).round(3).values,
    })
    eksik_listesi.append(tablo)
    print(f"=== {ad} ===")
    print(tablo.drop(columns="tablo").to_string(index=False))
    print()

pd.concat(eksik_listesi).to_csv(RESULTS / "stage0_missing_values.csv", index=False, encoding="utf-8-sig")
""")

md("""
## 6. Gizli eksik değerler
Dosyaları bu kez otomatik NaN dönüşümü **olmadan** (`keep_default_na=False`) okuyup eksikliği ifade eden metinleri sayıyoruz. Gerçek boş hücre ile `"NULL"` ya da `"Unknown"` yazılmış hücreyi ayırmak için.
`Unknown` pandas tarafından NaN sayılmaz; anlamına Aşama 6'da karar vereceğiz.

Konu: Data Auditing (Veri Denetimi).
""")
code("""
aranan = ["", "NULL", "NA", "N/A", "NaN", "nan", "None", "null", "Unknown"]
dosya_adlari = {"Intakes": "intakes.csv", "Outcomes": "outcomes.csv"}

gizli = []
for ad, dosya in dosya_adlari.items():
    ham = pd.read_csv(RAW / dosya, dtype=str, keep_default_na=False)  # her hücre yazıldığı gibi
    for sutun in ham.columns:
        sayim = ham[sutun].str.strip().value_counts()
        for deger in aranan:
            if deger in sayim.index:
                gizli.append((ad, sutun, "(boş hücre)" if deger == "" else deger, int(sayim[deger])))

gizli_df = pd.DataFrame(gizli, columns=["tablo", "sutun", "yazilan_deger", "adet"])
gizli_df.to_csv(RESULTS / "stage0_hidden_missing.csv", index=False, encoding="utf-8-sig")
print(gizli_df.to_string(index=False))
""")

md("""
## 7. Birebir tekrarlı satırlar
Bütün sütunları aynı olan satırları sayıyoruz.
`fazla_kopya`: ilk örnek dışındaki tekrarlar. `gruptaki_tum_satirlar`: ilk örnek dahil tekrar grubundaki tüm satırlar. Aynı kaydın iki kez girilmiş olması istatistikleri ve modeli yanlı hale getirebilir. Şimdilik **silmiyoruz**.

Ayrıca aynı `Animal ID` + `DateTime` çiftinin tekrarını da sayıyoruz; bunlar birebir aynı olmasa da şüpheli kayıtlardır.

Konu: Duplicate Records (Tekrarlanan Kayıtlar).
""")
code("""
for ad, df in tablolar.items():
    print(f"=== {ad} ===")
    print("Birebir tekrar - fazla_kopya          :", df.duplicated().sum())
    print("Birebir tekrar - gruptaki_tum_satirlar:", df.duplicated(keep=False).sum())
    print("Aynı Animal ID + DateTime (fazla)     :", df.duplicated(subset=["Animal ID", "DateTime"]).sum())
    print("Benzersiz Animal ID sayısı            :", df["Animal ID"].nunique())
    print("Birden fazla kaydı olan hayvan sayısı :", (df["Animal ID"].value_counts() > 1).sum())
    print()
""")

md("""
## 8. Tarih aralığı
Tarih metinlerini yalnızca **kontrol amacıyla** `datetime` türüne çevirip en eski ve en yeni tarihi buluyoruz. Tablolardaki sütunları değiştirmiyoruz. Giriş dosyasında `10/01/2013 07:51:00 AM`, çıkış dosyasında `2013-12-02T00:00:00-05:00` biçimi var.
Çıkış dosyasının bazı satırlarının sonunda `-05:00` saat dilimi eki var. Bütün satırları aynı biçimde okumak için metnin ilk 19 karakterini kullanıyoruz.

`errors="coerce"`: çevrilemeyen değer hata vermek yerine boş (NaT) olur; bunları ayrıca sayıyoruz.

Konu: Data Understanding / Inconsistent Data.
""")
code("""
giris_tarihi = pd.to_datetime(intakes["DateTime"], format="%m/%d/%Y %I:%M:%S %p", errors="coerce")
cikis_tarihi = pd.to_datetime(outcomes["DateTime"].str[:19], format="%Y-%m-%dT%H:%M:%S", errors="coerce")
dogum_tarihi = pd.to_datetime(outcomes["Date of Birth"], format="%Y-%m-%d", errors="coerce")

for ad, seri, ham in [("Intakes DateTime", giris_tarihi, intakes["DateTime"]),
                      ("Outcomes DateTime", cikis_tarihi, outcomes["DateTime"]),
                      ("Outcomes Date of Birth", dogum_tarihi, outcomes["Date of Birth"])]:
    cevrilemeyen = (seri.isna() & ham.notna()).sum()
    print(f"{ad:24s} en eski: {seri.min()} | en yeni: {seri.max()} | çevrilemeyen: {cevrilemeyen}")
""")

md("""
## 9. Tarih sütunlarında saat bilgisi var mı?
Saati tam `00:00:00` olan kayıtların oranına ve saat dilimi eklerine bakıyoruz. Aşama 1'de her girişi, giriş tarihinden **sonraki** ilk çıkışla eşleştireceğiz.
Bir tabloda saat var, diğerinde yoksa aynı gün giriş–çıkış yapan hayvanlarda çıkış, girişten önceymiş gibi görünür.

Konu: Inconsistent Data / Schema Integration.
""")
code("""
for ad, seri in [("Intakes", giris_tarihi), ("Outcomes", cikis_tarihi)]:
    gece_yarisi = (seri == seri.dt.normalize())
    print(f"{ad:9s}: saati 00:00:00 olan {gece_yarisi.sum()} / {seri.notna().sum()} (%{gece_yarisi.mean()*100:.2f})")

print()
print("Çıkış tarihindeki saat dilimi ekleri:")
print(outcomes["DateTime"].str[19:].value_counts(dropna=False).to_string())
""")

md("""
## 9b. Saat dilimi eki ve imkânsız doğum tarihleri
(1) Saat dilimi eki olan satırlarla saati 00:00 olan satırları çapraz tabloda karşılaştırıyoruz. (2) Doğum tarihi çıkış tarihinden sonra olan kayıtları sayıyoruz. İlki çıkış kayıtlarının iki farklı biçimde tutulup tutulmadığını, ikincisi hatalı veri girişini gösterir. `Date of Birth` modele **girmeyecek**; burada yalnızca veri kalitesi için bakıyoruz.

Konu: Data Auditing / Incorrect Data.
""")
code("""
ek = outcomes["DateTime"].str[19:].replace("", "(ek yok)").rename("saat_dilimi_eki")
saat_00 = (cikis_tarihi == cikis_tarihi.dt.normalize()).rename("saat_00:00")
display(pd.crosstab(ek, saat_00))

print("Doğum tarihi > çıkış tarihi olan kayıt:", (dogum_tarihi > cikis_tarihi.dt.normalize()).sum())
print("Doğum tarihi veri döneminden (2025-05-05) sonra:", (dogum_tarihi > "2025-05-05").sum())
""")

md("""
## 10. İki tarih sütunu aynı bilgiyi mi taşıyor?
`MonthYear` sütununun `DateTime` sütunundan üretilip üretilemeyeceğini kontrol ediyoruz. Üretilebiliyorsa `MonthYear` fazlalık (redundant) bir özelliktir.

Konu: Redundant Features (Fazlalık Özellikler).
""")
code("""
uretilen_giris = giris_tarihi.dt.strftime("%B %Y")   # ör. October 2013
uretilen_cikis = cikis_tarihi.dt.strftime("%m-%Y")   # ör. 12-2013
print("Intakes : MonthYear uyuşmayan satır =", (uretilen_giris != intakes["MonthYear"]).sum())
print("Outcomes: MonthYear uyuşmayan satır =", (uretilen_cikis != outcomes["MonthYear"]).sum())
""")

md("""
## 11. Hedef sütununun ham değerleri
`Outcome Type` değerlerini sayıyoruz. **Henüz gruplamıyoruz.** Aşama 1'de 5 sınıfa gruplarken hiçbir ham değeri gözden kaçırmamak için.

Konu: Class Distribution / Imbalanced Data.
""")
code("""
hedef = outcomes["Outcome Type"].value_counts(dropna=False)
print(pd.DataFrame({"adet": hedef, "oran_%": (hedef / len(outcomes) * 100).round(3)}).to_string())
""")

md("""
## 12. Şema eşleme tablosu (Schema Mapping)
İki tablonun sütunlarını yan yana koyuyoruz: hangileri ortak, hangileri tek tabloda, modelde nasıl kullanılacak. Aşama 1'deki birleştirmenin planı ve veri sızıntısını (data leakage) önlemenin kontrol listesidir.

Aynı adlı sütun, iki tabloda aynı anlama gelmek zorunda değildir: `DateTime` birinde giriş, diğerinde çıkış zamanıdır.

Konu: Data Integration – Schema Integration ve Entity Identification.
""")
code("""
# (ortak_ad, intake sütunu, outcome sütunu, ilişki, model kullanımı)
esleme = [
    ("animal_id", "Animal ID", "Animal ID", "ortak - birleştirme anahtarı", "Girdi değil; eşleştirme ve gruplu ayırma"),
    ("name", "Name", "Name", "ortak", "Yalnızca intake değeri kullanılabilir"),
    ("datetime", "DateTime", "DateTime", "aynı ad, farklı olay", "Giriş zamanı kullanılabilir; çıkış zamanı yalnızca eşleştirme"),
    ("monthyear", "MonthYear", "MonthYear", "aynı ad, farklı olay ve format", "Çıkış değeri yasak; giriş değeri DateTime'dan üretilebilir"),
    ("animal_type", "Animal Type", "Animal Type", "ortak", "Intake değeri; outcome değeri tutarlılık kontrolü"),
    ("breed", "Breed", "Breed", "ortak", "Intake değeri; outcome değeri tutarlılık kontrolü"),
    ("color", "Color", "Color", "ortak", "Intake değeri; outcome değeri tutarlılık kontrolü"),
    ("sex", "Sex upon Intake", "Sex upon Outcome", "benzer, farklı zaman", "Intake girdi olabilir; outcome YASAK"),
    ("age", "Age upon Intake", "Age upon Outcome", "benzer, farklı zaman", "Intake girdi olabilir; outcome YASAK"),
    ("found_location", "Found Location", None, "yalnızca intake", "Girdi olabilir"),
    ("intake_type", "Intake Type", None, "yalnızca intake", "Girdi olabilir"),
    ("intake_condition", "Intake Condition", None, "yalnızca intake", "Girdi olabilir"),
    ("date_of_birth", None, "Date of Birth", "yalnızca outcome", "YASAK"),
    ("outcome_type", None, "Outcome Type", "yalnızca outcome", "HEDEF (girdi değil)"),
    ("outcome_subtype", None, "Outcome Subtype", "yalnızca outcome", "YASAK"),
]
mapping = pd.DataFrame(esleme, columns=["ortak_ad", "intake_sutunu", "outcome_sutunu", "iliski", "model_kullanimi"])

# Kontrol: tabloda unutulan sütun var mı?
assert set(mapping["intake_sutunu"].dropna()) == set(intakes.columns)
assert set(mapping["outcome_sutunu"].dropna()) == set(outcomes.columns)

mapping.to_csv(RESULTS / "schema_mapping.csv", index=False, encoding="utf-8-sig")
display(mapping.fillna("-"))
""")

nb["cells"] = cells
nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("yazıldı")
