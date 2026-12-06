"""İstatistik ve görselleştirmede tekrar kullanılan hesaplar.

Aşama 3'teki (04_statistics.ipynb) hesapların aynısıdır; veriyi temizlemez.
"""
import numpy as np
import pandas as pd
from scipy import stats

# yaklaşık dönüşüm katsayıları
YAS_KATSAYI = {"day": 1, "week": 7, "month": 30, "year": 365}


def yas_gune_cevir(seri):
    """'2 years' gibi metni güne çevirir. Negatifler düzeltilmez; desene uymayan NaN olur."""
    parca = seri.str.strip().str.extract(r"^(-?\d+)\s+(day|week|month|year)s?$")
    return pd.to_numeric(parca[0]) * parca[1].map(YAS_KATSAYI)


def ziyaret_numarasi_ekle(df, ham_intake_yolu):
    """visit_number: bu giriş dahil, hayvanın o ana kadarki farklı giriş zamanı sayısı."""
    ham = pd.read_csv(ham_intake_yolu, usecols=["Animal ID", "DateTime"])
    ham["intake_datetime"] = pd.to_datetime(ham["DateTime"], format="%m/%d/%Y %I:%M:%S %p")
    sira = (ham.rename(columns={"Animal ID": "animal_id"})[["animal_id", "intake_datetime"]]
            .drop_duplicates().sort_values(["animal_id", "intake_datetime"]))
    sira["visit_number"] = sira.groupby("animal_id").cumcount() + 1
    return df.merge(sira, on=["animal_id", "intake_datetime"], how="left", validate="many_to_one")


def sayisal_ozellikler_ekle(df, ham_intake_yolu):
    """age_days, intake_hour, intake_month, intake_weekday, visit_number sütunlarını ekler."""
    df = df.copy()
    df["age_days"] = yas_gune_cevir(df["age_upon_intake"])
    df["intake_hour"] = df["intake_datetime"].dt.hour
    df["intake_month"] = df["intake_datetime"].dt.month
    df["intake_weekday"] = df["intake_datetime"].dt.day_of_week   # 0 = Pazartesi
    return ziyaret_numarasi_ekle(df, ham_intake_yolu)


def cramers_v_duzeltilmis(x, y):
    """Bergsma düzeltmeli Cramér's V (0 = ilişki yok, 1 = tam ilişki)."""
    tablo = pd.crosstab(x, y)
    chi2 = stats.chi2_contingency(tablo, correction=False)[0]
    n = tablo.values.sum()
    r, k = tablo.shape
    phi2 = max(0, chi2 / n - (r - 1) * (k - 1) / (n - 1))
    rd, kd = r - (r - 1) ** 2 / (n - 1), k - (k - 1) ** 2 / (n - 1)
    return float(np.sqrt(phi2 / (min(rd, kd) - 1)))


def cramers_v_matrisi(df, sutunlar):
    m = pd.DataFrame(1.0, index=sutunlar, columns=sutunlar)
    for i, a in enumerate(sutunlar):
        for b in sutunlar[i + 1:]:
            m.loc[a, b] = m.loc[b, a] = cramers_v_duzeltilmis(df[a], df[b])
    return m
