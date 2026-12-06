"""Sunumdaki 13 veri problemi için gerçek sayılar ve gerçek örnek kayıtlar.

Proje klasöründen çalıştırılır. Çıktı: results/final_veri_problemi_ornekleri.txt
"""
import sys
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]
sys.path.append(str(KOK / "src"))
from ozellikler import yas_gune_cevir
from onisleme import metin_temizle  # noqa: F401  (varlığı kontrol edilir)

cikti = []


def yaz(*a):
    s = " ".join(str(v) for v in a)
    cikti.append(s)
    print(s)


i = pd.read_csv(KOK / "data/raw/intakes.csv", dtype=str, keep_default_na=False)
o = pd.read_csv(KOK / "data/raw/outcomes.csv", dtype=str, keep_default_na=False)
v = pd.read_csv(KOK / "data/processed/visits_raw.csv", low_memory=False)
ay = pd.read_csv(KOK / "data/processed/train_test_split.csv")
e = v[v.visit_id.isin(ay.loc[ay.split == "train", "visit_id"])]

yaz("== eksik")
yaz("giriş Name boş:", (i.Name == "").sum(), f"%{(i.Name == '').mean()*100:.2f}", "| Outcome Type boş:", (o["Outcome Type"] == "").sum())
yaz("giriş Sex=Unknown:", (i["Sex upon Intake"] == "Unknown").sum())
yaz(i[i.Name == ""].head(1).to_dict("records"))

yaz("== gürültü (yuvarlama)")
birim = e.age_upon_intake.str.split().str[1].str.rstrip("s")
yaz("eğitim yıl birimi %:", round((birim == "year").mean() * 100, 2),
    "| tam 1 veya 2 yıl %:", round(e.age_upon_intake.isin(["1 year", "2 years"]).mean() * 100, 2))
yaz("12/23/24 months sayısı:", int(e.age_upon_intake.isin(["12 months", "23 months", "24 months"]).sum()))

yaz("== aykırı")
gun = yas_gune_cevir(e.age_upon_intake)
q1, q3 = gun.quantile([.25, .75])
ust = q3 + 1.5 * (q3 - q1)
yaz("IQR üst sınır:", ust, "| üstünde:", int((gun > ust).sum()), "| toplam IQR aykırı:",
    int(((gun > ust) | (gun < q1 - 1.5 * (q3 - q1))).sum()))
yaz(e.loc[gun.idxmax(), ["animal_id", "animal_type", "breed", "age_upon_intake"]].to_dict())

yaz("== tutarsız")
yaz("giriş tarih örneği:", i.DateTime.iloc[0], "| çıkış tarih örneği:", o.DateTime.iloc[0])
for ad in ["Pit Bull/Boxer", "Boxer/Pit Bull"]:
    yaz(ad, "eğitimde:", int((e.breed == ad).sum()))

yaz("== hatalı")
neg = i[i["Age upon Intake"].str.startswith("-")]
yaz("ham giriş negatif yaş:", len(neg))
yaz(neg[["Animal ID", "Animal Type", "DateTime", "Age upon Intake"]].head(3).to_dict("records"))
dogum = pd.to_datetime(o["Date of Birth"], errors="coerce", format="mixed")
cikis = pd.to_datetime(o["DateTime"].str[:19], errors="coerce", format="mixed")
hata = dogum.dt.normalize() > cikis.dt.normalize()
yaz("doğum > çıkış:", int(hata.sum()))
yaz(o.loc[hata, ["Animal ID", "Date of Birth", "DateTime"]].head(2).to_dict("records"))
yaz(o.loc[dogum.idxmax(), ["Animal ID", "Date of Birth", "DateTime"]].to_dict())

yaz("== tekrar")
yaz("birebir fazla kopya giriş/çıkış:", int(i.duplicated().sum()), int(o.duplicated().sum()))
yaz(i[i.duplicated(keep=False)].sort_values(["Animal ID", "DateTime"]).head(2).to_dict("records"))

yaz("== gereksiz")
yaz("Animal ID benzersiz (giriş):", i["Animal ID"].nunique(), "| satır:", len(i))
yaz("MonthYear örnek:", i[["DateTime", "MonthYear"]].iloc[0].to_dict())

yaz("== fazlalık")
yaz("cins -> tür: birden fazla türde görülen cins (eğitim):",
    int((e.groupby("breed").animal_type.nunique() > 1).sum()), "/", e.breed.nunique())

yaz("== ölçek")
yaz("eğitim yaş gün min/max:", gun.min(), gun.max(), "| ay 1-12, saat 0-23")

yaz("== dengesiz")
t = v.target.value_counts()
yaz(t.to_dict(), "| oran:", round(t.max() / t.min(), 1))

yaz("== yüksek boyut")
yaz("benzersiz cins/renk/adres (eğitim):", e.breed.nunique(), e.color.nunique(), e.found_location.nunique())

yaz("== farklı türler")
yaz(e[["intake_datetime", "intake_type", "age_upon_intake", "breed", "found_location"]].iloc[0].to_dict())

yaz("== çok kaynak")
yaz("giriş satır:", len(i), "| çıkış satır:", len(o), "| eşleşen ziyaret:", len(v))
g = v.groupby("animal_id").size()
yaz("birden fazla ziyaretli hayvan:", int((g > 1).sum()), "| en çok:", g.max())
hid = g[g == 3].index[0]
yaz(v[v.animal_id == hid][["animal_id", "intake_datetime", "outcome_datetime" if "outcome_datetime" in v else "outcome_type", "outcome_type"]].to_dict("records"))

(KOK / "results/final_veri_problemi_ornekleri.txt").write_text("\n".join(cikti), encoding="utf-8")
