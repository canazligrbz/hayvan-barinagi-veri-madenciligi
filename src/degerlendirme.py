"""Yalnızca eğitim verisi içinde, hayvan kimliğine göre gruplu çapraz doğrulama."""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from ortak import RANDOM_STATE, SINIFLAR, metrikleri_hesapla

BLAS_THREAD = 3      # 6A-6B'nin çalıştığı değer


def katlari_olustur(X, y, gruplar):
    """Bütün seçeneklerde AYNI 5 kat kullanılır."""
    bolucu = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    katlar = list(bolucu.split(X, y, groups=gruplar))
    for egitim, dogrulama in katlar:
        assert not set(gruplar.iloc[egitim]) & set(gruplar.iloc[dogrulama])
    return katlar


def _tek_kat(pipeline, X, y, egitim, dogrulama, egitimden_cikar):
    if egitimden_cikar is not None:          # yalnızca EĞİTİM katından satır çıkarılır
        egitim = egitim[~egitimden_cikar[egitim]]
    model = clone(pipeline)
    basla = time.perf_counter()
    with warnings.catch_warnings(record=True) as uyarilar:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X.iloc[egitim], y.iloc[egitim])
    sure = time.perf_counter() - basla
    yakinsadi = not any(issubclass(w.category, ConvergenceWarning) for w in uyarilar)
    tahmin = model.predict(X.iloc[dogrulama])
    gercek = y.iloc[dogrulama]

    # bütün metrikler (genel, macro ve sınıf bazında) + confusion matrix
    m = metrikleri_hesapla(gercek, tahmin, model.predict_proba(X.iloc[dogrulama]), model.classes_)
    ek = {f"{r.metrik}|{r.sinif}": r.deger for r in m.itertuples() if r.metrik != "destek"}
    ek["confusion"] = confusion_matrix(gercek, tahmin, labels=SINIFLAR).ravel().tolist()
    # örnekleme varsa modelin gerçekte gördüğü eğitim sınıf sayıları
    egitim_y = y.iloc[egitim]
    if "ornekle" in model.named_steps:
        egitim_y = egitim_y.iloc[model.named_steps["ornekle"].sample_indices_]
    ek["egitim_sinif_sayilari"] = egitim_y.value_counts().reindex(SINIFLAR).astype(int).tolist()
    ek["dogrulama_sinif_sayilari"] = gercek.value_counts().reindex(SINIFLAR).astype(int).tolist()

    return {**ek, "macro_f1": f1_score(gercek, tahmin, labels=SINIFLAR, average="macro", zero_division=0),
            "balanced_accuracy": balanced_accuracy_score(gercek, tahmin),
            "accuracy": accuracy_score(gercek, tahmin),
            "sutun_sayisi": int(model.named_steps["lr"].coef_.shape[1]),
            "iterasyon": int(model.named_steps["lr"].n_iter_.max()),
            "yakinsadi": yakinsadi, "egitim_satiri": len(egitim), "dogrulama_satiri": len(dogrulama),
            "sure_sn": sure}


def paralel_calistir(isler, n_jobs):
    """İşçi başına BLAS iş parçacığı SABİT tutulur.

    İş parçacığı sayısı kayan noktalı toplama sırasını, dolayısıyla lbfgs'in durduğu noktayı
    çok az değiştirebiliyor (ölçüldü: Macro F1'de 4. ondalıkta fark). Sabitlenmezse sonuç
    paralel iş sayısına bağlı olur.
    """
    with parallel_config(backend="loky", inner_max_num_threads=BLAS_THREAD):
        return Parallel(n_jobs=n_jobs)(isler)


def cv_degerlendir(pipeline, X, y, katlar, egitimden_cikar=None, n_jobs=5):
    sonuc = paralel_calistir(
        (delayed(_tek_kat)(pipeline, X, y, e, d, egitimden_cikar) for e, d in katlar), n_jobs)
    t = pd.DataFrame(sonuc)
    t.insert(0, "kat", np.arange(1, len(t) + 1))
    return t


def ozetle(t):
    return {"macro_f1_ort": t.macro_f1.mean(), "macro_f1_std": t.macro_f1.std(ddof=1),
            "bal_acc_ort": t.balanced_accuracy.mean(), "bal_acc_std": t.balanced_accuracy.std(ddof=1),
            "accuracy_ort": t.accuracy.mean(), "sutun_sayisi": int(round(t.sutun_sayisi.mean())),
            "max_iterasyon": int(t.iterasyon.max()), "hepsi_yakinsadi": bool(t.yakinsadi.all()),
            "ort_fit_sn": t.sure_sn.mean()}
