"""Deney II ön işleme adımları (Aşama 6).

İki tür işlem var:
1. Veriden ÖĞRENMEYEN, satır bazında kurallar (metin temizliği, yaşı güne çevirme...).
2. Veriden ÖĞRENEN işlemler (nadir kategori listesi, doldurma değerleri, sınırlama eşikleri).
   Bunlar yalnızca `fit` sırasında, yani yalnızca eğitim (katı) verisinden öğrenilir.
"""
import re

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ortak import model_olustur
from ozellikler import yas_gune_cevir

YAS_UST_SINIR_GUN = 25 * 365        # köpek ve kedide bundan büyük yaş geçersiz sayılır
# üst sınır yalnızca bu türlere uygulanır; kuş, sürüngen ve diğerleri uzun yaşayabilir
YAS_SINIRLI_TURLER = ("Dog", "Cat")
NADIR_ESIK = 50                    # eğitimde bundan az görülen kategori "other ..." olur


# ------------------------------------------------------------ satır bazında kurallar
def metin_temizle(seri):
    """küçük harf + baştaki/sondaki ve tekrarlı boşlukları temizle"""
    return seri.str.lower().str.strip().str.replace(r"\s+", " ", regex=True)


def parcalar(metin):
    """'pit bull/boxer mix' -> ['pit bull', 'boxer']  (' mix' ifadesi çıkarılır)"""
    return [re.sub(r"\s*\bmix\b", "", p).strip() for p in metin.split("/")]


def cins_standart(metin):
    """Parçaları alfabetik sıralar: 'pit bull/boxer' == 'boxer/pit bull'."""
    return "/".join(sorted(parcalar(metin)))


def renk_standart(metin):
    return "/".join(sorted(p.strip() for p in metin.split("/")))


def sehir_cikar(metin):
    """'7201 Levander Loop in Austin (TX)' -> 'austin (tx)'
    'Austin (TX)' -> 'austin (tx)';  ' in ' yoksa metnin tamamı kalır."""
    return metin.rsplit(" in ", 1)[-1].strip().lower()


def temel_ozellikler(df, sinirli_turler=YAS_SINIRLI_TURLER):
    """Bütün satırlara aynı kuralla uygulanır; veriden hiçbir şey öğrenmez.

    sinirli_turler: 25 yaş üst sınırının uygulanacağı türler; None ise bütün türler
    (yalnızca eski kuralla karşılaştırma için).
    """
    d = pd.DataFrame(index=df.index)
    for s in ["intake_type", "intake_condition", "animal_type", "breed", "color"]:
        d[s] = df[s]
    d["sex_upon_intake"] = df["sex_upon_intake"].fillna("Unknown")

    cins_ham = metin_temizle(df["breed"])
    renk_ham = metin_temizle(df["color"])
    d["is_mix"] = (cins_ham.str.contains(r"\bmix\b", regex=True) | cins_ham.str.contains("/", regex=False)).astype(int)
    d["cins_std"] = cins_ham.map(cins_standart)
    d["renk_std"] = renk_ham.map(renk_standart)
    d["ana_cins_alfabetik"] = d["cins_std"].str.split("/").str[0]
    d["ana_cins_ozgun_sira"] = cins_ham.map(lambda m: parcalar(m)[0])
    d["ana_renk_alfabetik"] = d["renk_std"].str.split("/").str[0]
    d["ana_renk_ozgun_sira"] = renk_ham.str.split("/").str[0].str.strip()
    d["renk_sayisi"] = renk_ham.str.split("/").str.len()
    d["sehir"] = df["found_location"].map(sehir_cikar)

    # cinsiyet ve kısırlaştırma durumu ayrı özellikler (' female' önce aranmalı değil: tam kelime eşleşmesi)
    s = d["sex_upon_intake"].str.lower()
    d["cinsiyet"] = np.select([s.str.endswith(" female"), s.str.endswith(" male")], ["female", "male"], "unknown")
    d["kisirlik"] = np.select([s.str.startswith("intact"), s.str.startswith(("neutered", "spayed"))],
                              ["intact", "neutered"], "unknown")

    # yaş: MANTIK KONTROLÜ ile geçersiz (NaN):
    # negatif değerler (bütün türler) ve köpek/kedide 25 yıldan büyük değerler
    yas = yas_gune_cevir(df["age_upon_intake"])
    d["yas_ham"] = yas
    sinir_uygulanir = True if sinirli_turler is None else df["animal_type"].isin(sinirli_turler)
    d["yas_gecersiz"] = ((yas < 0) | ((yas > YAS_UST_SINIR_GUN) & sinir_uygulanir)).astype(int)
    d["age_days"] = yas.where(d["yas_gecersiz"] == 0)

    t = df["intake_datetime"]
    d["intake_hour"] = t.dt.hour
    d["intake_month"] = t.dt.month
    d["intake_weekday"] = t.dt.day_of_week
    d["is_weekend"] = (d["intake_weekday"] >= 5).astype(int)
    d["visit_number"] = df["visit_number"]
    # YALNIZCA ek deney için (olası sızıntı): ana yapılandırmada kullanılmaz
    if "name" in df.columns:
        ad = df["name"].fillna("").str.strip()
        d["has_name"] = ((ad != "") & (ad.str.lower() != "unknown")).astype(int)
    return d


# ------------------------------------------------------------ veriden öğrenen dönüştürücü
class Hazirlayici(BaseEstimator, TransformerMixin):
    """temel_ozellikler çıktısına veriden öğrenilen adımları uygular.

    sifir_yas : 'oldugu_gibi' | 'bir_yas_alti' | 'eksik'
    doldurma  : 'ortalama' | 'medyan' | 'mod' | 'grup'   (grup: tür + cins grubu medyanı)
    cinsiyet_bilinmeyen : 'kategori' | 'mod'
    yas_aykiri : 'birak' | 'sinirla_iqr' | 'sinirla_z' | 'log'
    nadir_birlestir : ana cins ve şehirde nadir değerler birleştirilsin mi
    """

    def __init__(self, sifir_yas="bir_yas_alti", doldurma="medyan", cinsiyet_bilinmeyen="kategori",
                 yas_aykiri="birak", nadir_esik=NADIR_ESIK, ana_cins="ana_cins_alfabetik",
                 nadir_birlestir=True):
        self.sifir_yas = sifir_yas
        self.doldurma = doldurma
        self.cinsiyet_bilinmeyen = cinsiyet_bilinmeyen
        self.yas_aykiri = yas_aykiri
        self.nadir_esik = nadir_esik
        self.ana_cins = ana_cins
        self.nadir_birlestir = nadir_birlestir

    # --- yardımcılar
    def _cins_grubu(self, d):
        cins = d[self.ana_cins]
        if not self.nadir_birlestir:
            return cins
        return cins.where(cins.isin(self.sik_cinsler_), "other " + d["animal_type"].str.lower())

    def _sifir_uygula(self, d):
        yas = d["age_days"].astype(float)      # geçersiz yaş yoksa sütun tam sayı kalabilir
        sifir = d["yas_ham"] == 0
        if self.sifir_yas == "eksik":
            yas[sifir] = np.nan
        elif self.sifir_yas == "bir_yas_alti":
            yas[sifir] = self.bir_yas_alti_degeri_
        return yas

    def fit(self, d, y=None):
        sayim = d[self.ana_cins].value_counts()
        self.sik_cinsler_ = set(sayim[sayim >= self.nadir_esik].index)
        sehir = d["sehir"].value_counts()
        self.sik_sehirler_ = set(sehir[sehir >= self.nadir_esik].index)

        # '1 yaşından küçük' temsil değeri: eğitimde 0 < yaş < 365 olanların medyanı
        kucuk = d["age_days"][(d["age_days"] > 0) & (d["age_days"] < 365)]
        self.bir_yas_alti_degeri_ = float(kucuk.median())

        yas = self._sifir_uygula(d)
        self.ortalama_ = float(yas.mean())
        self.medyan_ = float(yas.median())
        self.mod_ = float(yas.mode().iloc[0])
        grup = pd.DataFrame({"tur": d["animal_type"], "cins": self._cins_grubu(d), "yas": yas})
        self.grup_medyan_ = grup.groupby(["tur", "cins"])["yas"].median().dropna()
        self.tur_medyan_ = grup.groupby("tur")["yas"].median().dropna()

        self.cinsiyet_mod_ = d.loc[d["cinsiyet"] != "unknown", "cinsiyet"].mode().iloc[0]
        self.kisirlik_mod_ = d.loc[d["kisirlik"] != "unknown", "kisirlik"].mode().iloc[0]

        dolu = self._doldur(d, yas)
        q1, q3 = dolu.quantile([0.25, 0.75])
        self.iqr_sinir_ = (max(q1 - 1.5 * (q3 - q1), 0), q3 + 1.5 * (q3 - q1))
        self.z_sinir_ = (max(dolu.mean() - 3 * dolu.std(), 0), dolu.mean() + 3 * dolu.std())
        return self

    def _doldur(self, d, yas):
        if self.doldurma == "ortalama":
            return yas.fillna(self.ortalama_)
        if self.doldurma == "medyan":
            return yas.fillna(self.medyan_)
        if self.doldurma == "mod":
            return yas.fillna(self.mod_)
        if self.doldurma == "grup":
            anahtar = pd.MultiIndex.from_arrays([d["animal_type"], self._cins_grubu(d)])
            tahmin = pd.Series(self.grup_medyan_.reindex(anahtar).to_numpy(), index=d.index)
            tahmin = tahmin.fillna(d["animal_type"].map(self.tur_medyan_)).fillna(self.medyan_)
            return yas.fillna(tahmin)
        raise ValueError(self.doldurma)

    def transform(self, d):
        c = d.copy()
        c["cins_grubu"] = self._cins_grubu(d)
        if self.nadir_birlestir:
            c["sehir_grubu"] = c["sehir"].where(c["sehir"].isin(self.sik_sehirler_), "other location")
        else:
            c["sehir_grubu"] = c["sehir"]
        if self.cinsiyet_bilinmeyen == "mod":
            c["cinsiyet"] = c["cinsiyet"].replace("unknown", self.cinsiyet_mod_)
            c["kisirlik"] = c["kisirlik"].replace("unknown", self.kisirlik_mod_)

        yas = self._doldur(d, self._sifir_uygula(d))
        if self.yas_aykiri == "sinirla_iqr":
            yas = yas.clip(*self.iqr_sinir_)
        elif self.yas_aykiri == "sinirla_z":
            yas = yas.clip(*self.z_sinir_)
        elif self.yas_aykiri == "log":
            yas = np.log1p(yas)
        c["age_days"] = yas

        # döngüsel gösterim
        for ad, periyot, kayma in [("hour", 24, 0), ("month", 12, 1), ("weekday", 7, 0)]:
            aci = 2 * np.pi * (c[f"intake_{ad}"] - kayma) / periyot
            c[f"{ad}_sin"], c[f"{ad}_cos"] = np.sin(aci), np.cos(aci)
        return c


def pipeline_kur(kategorik, sayisal=(), ikili=(), olcekleyici=None,
                 yas_ayristirici=None, ornekleyici=None, **hazirlik):
    """Hazırlayıcı -> (one-hot + ölçekleme + ikili) -> [örnekleme] -> Logistic Regression.

    olcekleyici     : verilmezse sayısallar için z-score; "passthrough" ölçeklemesiz.
    yas_ayristirici : verilirse age_days sürekli yerine aralık numarası olup one-hot yapılır.
    ornekleyici     : imbalanced-learn örnekleyicisi. Yalnızca `fit` sırasında (eğitim katında)
                      çalışır; predict sırasında doğrulama/test verisine dokunmaz.
    Model parametreleri her durumda aynıdır (ortak.model_olustur).
    """
    adimlar = [("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True), list(kategorik))]
    sayisal = list(sayisal)
    if yas_ayristirici is not None:
        sayisal.remove("age_days")
        adimlar.append(("yas_bin", Pipeline([("ayristir", yas_ayristirici),
                                             ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["age_days"]))
    if sayisal:
        adimlar.append(("sayisal", olcekleyici if olcekleyici is not None else StandardScaler(), sayisal))
    if ikili:
        adimlar.append(("ikili", "passthrough", list(ikili)))
    zincir = [("hazirla", Hazirlayici(**hazirlik)),
              ("sutunlar", ColumnTransformer(adimlar, sparse_threshold=1.0))]
    if ornekleyici is None:
        return Pipeline(zincir + [("lr", model_olustur())])
    from imblearn.pipeline import Pipeline as OrneklemePipeline
    return OrneklemePipeline(zincir + [("ornekle", ornekleyici), ("lr", model_olustur())])
