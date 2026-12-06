"""Aşama 6B: normalizasyon, ayrıklaştırma ve düzleştirme.

Veriden öğrenen her sınıf `fit`'te yalnızca eğitim (katı) verisini kullanır.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.tree import DecisionTreeClassifier

from ortak import RANDOM_STATE


# ------------------------------------------------------------ normalizasyon
class DecimalOlcekleyici(BaseEstimator, TransformerMixin):
    """x' = x / 10^j ; j: max(|x'|) < 1 yapan en küçük tam sayı (sütun bazında)."""

    def fit(self, X, y=None):
        enb = np.abs(np.asarray(X, dtype=float)).max(axis=0)
        j = np.where(enb > 0, np.floor(np.log10(np.where(enb > 0, enb, 1))) + 1, 0)
        self.j_ = np.maximum(j, 0).astype(int)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) / (10.0 ** self.j_)


class OMSOlcekleyici(BaseEstimator, TransformerMixin):
    """Ortalama mutlak sapma ile standardizasyon: x' = (x - ortalama) / s,
    s = mean(|x - ortalama|)."""

    def fit(self, X, y=None):
        A = np.asarray(X, dtype=float)
        self.ortalama_ = A.mean(axis=0)
        s = np.abs(A - self.ortalama_).mean(axis=0)
        self.s_ = np.where(s > 0, s, 1.0)
        return self

    def transform(self, X):
        return (np.asarray(X, dtype=float) - self.ortalama_) / self.s_


# ------------------------------------------------------------ ayrıklaştırma
def kikare_komsu(a, b):
    """İki komşu aralığın sınıf sayıları için ki-kare (toplamı 0 olan sınıf atlanır)."""
    tablo = np.vstack([a, b]).astype(float)
    tablo = tablo[:, tablo.sum(axis=0) > 0]
    beklenen = np.outer(tablo.sum(axis=1), tablo.sum(axis=0)) / tablo.sum()
    return float(((tablo - beklenen) ** 2 / beklenen).sum())


def chimerge_sinirlari(x, y, max_aralik):
    """ChiMerge: her benzersiz değer bir aralıkla başlar; ki-karesi EN KÜÇÜK komşu çift
    (sınıf dağılımı en benzer olan) birleştirilir; aralık sayısı max_aralik olana kadar.

    Dönen: her aralığın üst sınırı (son aralık hariç); aralıklar (a, b] biçimindedir.
    """
    tablo = pd.crosstab(np.asarray(x), np.asarray(y)).sort_index()
    ust_degerler = list(tablo.index)
    sayilar = [satir for satir in tablo.to_numpy()]
    kikareler = [kikare_komsu(sayilar[i], sayilar[i + 1]) for i in range(len(sayilar) - 1)]
    while len(sayilar) > max_aralik:
        i = int(np.argmin(kikareler))
        sayilar[i] = sayilar[i] + sayilar[i + 1]
        ust_degerler[i] = ust_degerler[i + 1]
        del sayilar[i + 1], ust_degerler[i + 1], kikareler[i]
        if i < len(kikareler):
            kikareler[i] = kikare_komsu(sayilar[i], sayilar[i + 1])
        if i > 0:
            kikareler[i - 1] = kikare_komsu(sayilar[i - 1], sayilar[i])
    return np.array(ust_degerler[:-1], dtype=float)


class YasAyristirici(BaseEstimator, TransformerMixin):
    """Tek sayısal sütunu aralık numarasına çevirir. Aralıklar (a, b] biçimindedir.

    yontem: 'esit_genislik' | 'esit_frekans' | 'karar_agaci' | 'chimerge'
    k: en fazla aralık sayısı
    """

    def __init__(self, yontem="esit_genislik", k=10, min_yaprak=500):
        self.yontem = yontem
        self.k = k
        self.min_yaprak = min_yaprak

    def fit(self, X, y=None):
        x = np.asarray(X, dtype=float).ravel()
        self.n_fit_ = len(x)      # sızıntı kontrolü: fit kaç satır gördü?
        if self.yontem == "esit_genislik":
            sinir = np.linspace(x.min(), x.max(), self.k + 1)[1:-1]
        elif self.yontem == "esit_frekans":
            sinir = np.quantile(x, np.linspace(0, 1, self.k + 1)[1:-1])
        elif self.yontem == "karar_agaci":      # denetimli: hedefi kullanır
            agac = DecisionTreeClassifier(max_leaf_nodes=self.k, min_samples_leaf=self.min_yaprak,
                                          random_state=RANDOM_STATE).fit(x.reshape(-1, 1), y)
            sinir = agac.tree_.threshold[agac.tree_.children_left != -1]
        elif self.yontem == "chimerge":         # denetimli: hedefi kullanır
            sinir = chimerge_sinirlari(x, y, self.k)
        else:
            raise ValueError(self.yontem)
        sinir = np.unique(sinir)                 # yığılmış veride aynı sınırlar tekilleşir
        self.sinirlar_ = sinir[sinir < x.max()]
        return self

    def transform(self, X):
        x = np.asarray(X, dtype=float).ravel()
        return np.searchsorted(self.sinirlar_, x, side="left").reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["yas_araligi"], dtype=object)


# ------------------------------------------------------------ düzleştirme
def duzlestir(sirali, aralik_no, yontem):
    """sirali: küçükten büyüğe değerler; aralik_no: her değerin bin numarası.
    yontem: 'ortalama' | 'medyan' | 'sinir' (en yakın bin sınırı; eşitlikte alt sınır)"""
    s = pd.Series(sirali, dtype=float)
    g = s.groupby(np.asarray(aralik_no))
    if yontem == "ortalama":
        return g.transform("mean").to_numpy()
    if yontem == "medyan":
        return g.transform("median").to_numpy()
    alt, ust = g.transform("min"), g.transform("max")
    return np.where((s - alt) <= (ust - s), alt, ust)
