"""Benzerlik ve uzaklık ölçüleri (formüller açıkça yazılmıştır).

Bütün fonksiyonlar n x n'lik matris döndürür; n = örneklemdeki ziyaret sayısı.
"""
import re

import numpy as np
import pandas as pd

SAYISAL = ["age_days", "intake_hour", "intake_month", "visit_number"]
ASIMETRIK = ["is_dog", "is_cat", "is_injured_or_sick", "is_stray"]
SIMETRIK = ["is_intact", "is_mix"]
IKILI = ASIMETRIK + SIMETRIK
NOMINAL = ["intake_type", "intake_condition", "animal_type", "sex_upon_intake"]

YAS_GRUPLARI = ["yavru", "genç", "yetişkin", "yaşlı"]     # sıralı: 1, 2, 3, 4
# sınırlar (gün): yavru < 180 <= genç < 730 <= yetişkin < 2555 <= yaşlı
YAS_SINIRLARI = [-np.inf, 180, 730, 2555, np.inf]


def ikili_ozellikler_ekle(df):
    df = df.copy()
    df["is_dog"] = (df["animal_type"] == "Dog").astype(int)
    df["is_cat"] = (df["animal_type"] == "Cat").astype(int)
    df["is_injured_or_sick"] = df["intake_condition"].isin(["Injured", "Sick"]).astype(int)
    df["is_stray"] = (df["intake_type"] == "Stray").astype(int)
    # 0 = kısırlaştırılmış VEYA bilinmiyor
    df["is_intact"] = df["sex_upon_intake"].isin(["Intact Male", "Intact Female"]).astype(int)
    df["is_mix"] = (df["breed"].str.endswith(" Mix") | df["breed"].str.contains("/", regex=False)).astype(int)
    return df


def yas_grubu_ekle(df):
    """Yaş grubu ve rank -> [0,1] dönüşümü: z = (r - 1) / (M - 1)."""
    df = df.copy()
    df["yas_grubu"] = pd.cut(df["age_days"], bins=YAS_SINIRLARI, labels=YAS_GRUPLARI, right=False).astype(str)
    rank = df["yas_grubu"].map({g: i + 1 for i, g in enumerate(YAS_GRUPLARI)})
    df["yas_rank"] = rank
    df["yas_z"] = (rank - 1) / (len(YAS_GRUPLARI) - 1)
    return df


def min_max(X):
    """Her sütunu (x - min) / (max - min) ile 0-1'e çeker."""
    return (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))


def farklar(X):
    """n x n x p boyutunda mutlak fark dizisi."""
    X = np.asarray(X, dtype=float)
    return np.abs(X[:, None, :] - X[None, :, :])


def minkowski(X, p):
    """p=1 Manhattan, p=2 Euclidean."""
    return (farklar(X) ** p).sum(axis=2) ** (1 / p)


def supremum(X):
    return farklar(X).max(axis=2)


def ikili_sayimlar(B):
    """q: ikisi de 1, r: i=1 j=0, s: i=0 j=1, t: ikisi de 0."""
    B = np.asarray(B, dtype=float)
    q = B @ B.T
    r = B @ (1 - B).T
    s = (1 - B) @ B.T
    t = (1 - B) @ (1 - B).T
    return q, r, s, t


def simetrik_ikili(B):
    q, r, s, t = ikili_sayimlar(B)
    return (r + s) / (q + r + s + t)


def asimetrik_ikili(B):
    """(r+s)/(q+r+s). q+r+s=0 (ikisinde de hiçbir özellik yok) ise ortak olumlu kanıt
    olmadığı için uzaklık 1 kabul edilir (bizim tercihimiz). Köşegen 0'dır."""
    q, r, s, _ = ikili_sayimlar(B)
    payda = q + r + s
    D = np.where(payda > 0, (r + s) / np.where(payda > 0, payda, 1), 1.0)
    np.fill_diagonal(D, 0)
    return D


def hamming(B):
    """Farklı olan konum SAYISI."""
    B = np.asarray(B)
    return (B[:, None, :] != B[None, :, :]).sum(axis=2)


def basit_eslestirme(df):
    """Nominal: d = (p - m) / p ; m = eşleşen özellik sayısı."""
    A = df.to_numpy(dtype=object)
    m = (A[:, None, :] == A[None, :, :]).sum(axis=2)
    return (A.shape[1] - m) / A.shape[1]


def sirali_uzaklik(z):
    z = np.asarray(z, dtype=float)
    return np.abs(z[:, None] - z[None, :])


def cins_kelimeleri(metin):
    """'Labrador Retriever Mix' -> ['labrador', 'retriever', 'mix']"""
    return [k for k in re.split(r"[\s/]+", metin.lower()) if k]


def kelime_torbasi(metinler):
    sozluk = sorted({k for m in metinler for k in cins_kelimeleri(m)})
    konum = {k: i for i, k in enumerate(sozluk)}
    M = np.zeros((len(metinler), len(sozluk)))
    for i, m in enumerate(metinler):
        for k in cins_kelimeleri(m):
            M[i, konum[k]] += 1
    return M, sozluk


def kosinus_benzerligi(M):
    """cos(x, y) = x.y / (||x|| ||y||)"""
    birim = M / np.linalg.norm(M, axis=1, keepdims=True)
    return np.clip(birim @ birim.T, 0, 1)


def gower_kendi(df, sayisal=(), nominal=(), simetrik=(), asimetrik=(), hazir_uzakliklar=()):
    """d(i,j) = sum_f delta_f * d_f / sum_f delta_f

    sayisal:   |xi - xj| / (max - min)
    nominal ve simetrik ikili: eşitse 0, değilse 1
    asimetrik ikili: ikisi de 0 ise delta = 0 (özellik hesaba katılmaz)
    hazir_uzakliklar: 0-1 aralığında hazır n x n matrisler (ör. cins için 1 - kosinüs)
    """
    n = len(df)
    pay = np.zeros((n, n))
    payda = np.zeros((n, n))
    for s in sayisal:
        x = df[s].to_numpy(dtype=float)
        aralik = x.max() - x.min()
        pay += np.abs(x[:, None] - x[None, :]) / aralik if aralik > 0 else 0
        payda += 1
    for s in list(nominal) + list(simetrik):
        x = df[s].to_numpy(dtype=object)
        pay += (x[:, None] != x[None, :]).astype(float)
        payda += 1
    for s in asimetrik:
        x = df[s].to_numpy()
        delta = ~((x[:, None] == 0) & (x[None, :] == 0))
        pay += delta * (x[:, None] != x[None, :])
        payda += delta
    for D in hazir_uzakliklar:
        pay += D
        payda += 1
    sonuc = pay / payda
    np.fill_diagonal(sonuc, 0)
    return sonuc


def komsu_ayni_sinif_orani(D, y, k=5, tolerans=1e-9):
    """Her kayıt için en yakın k komşunun aynı sınıfta olma oranı.

    Eşit uzaklık varsa dosya sırasına göre seçmek yanlı olur; sınırdaki eşit grubun
    BEKLENEN katkısı kullanılır (rastgele eşitlik bozmanın ortalaması).
    """
    n = len(y)
    y = np.asarray(y)
    sonuc = np.zeros(n)
    esit_grup = np.zeros(n)
    for i in range(n):
        d = np.delete(D[i], i)
        ayni = np.delete(y, i) == y[i]
        sinir = np.sort(d)[k - 1]                      # k. en yakın komşunun uzaklığı
        yakin = d < sinir - tolerans
        esit = np.abs(d - sinir) <= tolerans
        kalan = k - yakin.sum()
        sonuc[i] = (ayni[yakin].sum() + kalan * ayni[esit].mean()) / k
        esit_grup[i] = esit.sum()
    return sonuc, esit_grup
