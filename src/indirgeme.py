"""Aşama 6C: özellik seçimi, boyut indirgeme, toplu CV ve test değerlendirmesi.

Veriden öğrenen her adım pipeline içindedir; her zaman yalnızca eğitim (katı) satırlarıyla fit edilir.
"""
import time
import warnings

import numpy as np
import pandas as pd
from joblib import delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from degerlendirme import _tek_kat, paralel_calistir
from donusturme import YasAyristirici
from onisleme import Hazirlayici, pipeline_kur
from ortak import RANDOM_STATE, model_olustur

# özellik GRUPLARI: one-hot sütunları değil, özgün özellik düzeyi
GRUPLAR = {
    "intake_type": {"kat": ["intake_type"]}, "intake_condition": {"kat": ["intake_condition"]},
    "cins_grubu": {"kat": ["cins_grubu"]}, "ana_renk": {"kat": ["ana_renk_alfabetik"]},
    "sehir_grubu": {"kat": ["sehir_grubu"]}, "cinsiyet": {"kat": ["cinsiyet"]}, "kisirlik": {"kat": ["kisirlik"]},
    "yas": {"yas": True}, "giris_saati": {"say": ["hour_sin", "hour_cos"]},
    "giris_ayi": {"say": ["month_sin", "month_cos"]}, "hafta_gunu": {"say": ["weekday_sin", "weekday_cos"]},
    "visit_number": {"say": ["visit_number"]}, "renk_sayisi": {"say": ["renk_sayisi"]},
    "is_mix": {"ikili": ["is_mix"]},
}
TUM_GRUPLAR = list(GRUPLAR)


def grup_pipeline(gruplar, hazirlik, **ek):
    """Seçilen gruplarla 6B pipeline'ı. Sütun sırası her zaman GRUPLAR sırasıdır."""
    secili = [g for g in TUM_GRUPLAR if g in gruplar]
    kat = [s for g in secili for s in GRUPLAR[g].get("kat", [])]
    say = [s for g in secili for s in GRUPLAR[g].get("say", [])]
    ikili = [s for g in secili for s in GRUPLAR[g].get("ikili", [])]
    ayristirici = None
    if "yas" in secili:
        say = ["age_days"] + say
        ayristirici = YasAyristirici("karar_agaci", k=10)
    return pipeline_kur(kat, sayisal=say, ikili=ikili, yas_ayristirici=ayristirici, **ek, **hazirlik)


def chi2_pipeline(cfg, hazirlik, k):
    """Chi-square seçimi yalnızca negatif OLMAYAN sütunlara (one-hot, yaş aralıkları, ikili) uygulanır.
    Ölçeklenmiş sürekli sayısallar (negatif değerli) seçime girmeden aynen geçer."""
    sayisal = [s for s in cfg["sayisal"] if s != "age_days"]
    kodla = ColumnTransformer([
        ("onehot", OneHotEncoder(handle_unknown="ignore"), cfg["kategorik"]),
        ("yas_bin", Pipeline([("ayristir", YasAyristirici("karar_agaci", k=10)),
                              ("onehot", OneHotEncoder(handle_unknown="ignore"))]), ["age_days"]),
        ("ikili", "passthrough", cfg["ikili"])], sparse_threshold=1.0)
    secim = Pipeline([("kodla", kodla), ("chi2", SelectKBest(chi2, k=k))])
    sutunlar = ColumnTransformer([
        ("secim", secim, cfg["kategorik"] + ["age_days"] + cfg["ikili"]),
        ("sayisal", StandardScaler(), sayisal)], sparse_threshold=1.0)
    return Pipeline([("hazirla", Hazirlayici(**hazirlik)), ("sutunlar", sutunlar), ("lr", model_olustur())])


def svd_ekle(pipeline, n):
    """Kodlanmış sparse matrisin tamamına TruncatedSVD (sparse veri için PCA benzeri; veriyi ortalamaz)."""
    adimlar = list(pipeline.steps)
    return Pipeline(adimlar[:-1] + [("svd", TruncatedSVD(n_components=n, random_state=RANDOM_STATE)), adimlar[-1]])


def cv_coklu(pipelinelar, X, y, katlar, n_jobs=4):
    """{ad: pipeline} sözlüğündeki bütün modelleri aynı katlarda değerlendirir; {ad: kat tablosu} döndürür."""
    isler = [(ad, p, tr, va) for ad, p in pipelinelar.items() for tr, va in katlar]
    sonuc = paralel_calistir((delayed(_tek_kat)(p, X, y, tr, va, None) for _, p, tr, va in isler), n_jobs)
    cikti = {}
    for (ad, *_), r in zip(isler, sonuc):
        cikti.setdefault(ad, []).append(r)
    tablolar = {}
    for ad, liste in cikti.items():
        t = pd.DataFrame(liste)
        t.insert(0, "kat", np.arange(1, len(t) + 1))
        tablolar[ad] = t
    return tablolar


def egit_ve_uygula(pipeline, X_egitim, y_egitim, X_test):
    """pipeline.fit + predict ile aynı işi adım adım yapar; süreleri ayrı ölçer.
    Örnekleyici varsa yalnızca eğitim matrisine uygulanır."""
    adimlar = dict(pipeline.steps)
    on = Pipeline([(a, clone(m)) for a, m in pipeline.steps if a not in ("ornekle", "lr")])
    lr = clone(adimlar["lr"])
    t0 = time.perf_counter()
    Z = on.fit_transform(X_egitim, y_egitim)
    y_model = y_egitim
    if "ornekle" in adimlar:
        Z, y_model = clone(adimlar["ornekle"]).fit_resample(Z, y_egitim)
    t1 = time.perf_counter()
    with warnings.catch_warnings(record=True) as uyarilar:
        warnings.simplefilter("always", ConvergenceWarning)
        lr.fit(Z, y_model)
    t2 = time.perf_counter()
    Z_test = on.transform(X_test)
    tahmin, olasilik = lr.predict(Z_test), lr.predict_proba(Z_test)
    return {"on": on, "lr": lr, "tahmin": tahmin, "olasilik": olasilik, "siniflar": list(lr.classes_),
            "hazirlik_sn": t1 - t0, "model_sn": t2 - t1, "n_iter": int(lr.n_iter_.max()),
            "yakinsadi": not any(issubclass(w.category, ConvergenceWarning) for w in uyarilar),
            "sutun": int(lr.coef_.shape[1]), "egitim_satiri": Z.shape[0]}


def kume_bootstrap(y, tahmin_a, tahmin_b, gruplar, siniflar, tekrar=1000, tohum=RANDOM_STATE):
    """İki modelin test farkı (b - a) için hayvan kümeli eşli bootstrap: hayvanlar yerine koyarak örneklenir.
    Döndürür: {metrik: (fark, %2.5, %97.5)}"""
    kod = {s: i for i, s in enumerate(siniflar)}
    n_s = len(siniflar)
    g = pd.factorize(np.asarray(gruplar))[0]
    n_g = g.max() + 1
    yk = np.array([kod[v] for v in y])

    def hayvan_basina(tahmin):
        h = np.array([kod[v] for v in tahmin])
        M = np.zeros((n_g, n_s * n_s))
        np.add.at(M, (g, yk * n_s + h), 1)
        return M

    A, B = hayvan_basina(tahmin_a), hayvan_basina(tahmin_b)

    def metrik(sayim):
        cm = sayim.reshape(n_s, n_s)
        dogru, gercek, tahminli = np.diag(cm), cm.sum(1), cm.sum(0)
        f1 = np.divide(2 * dogru, gercek + tahminli, out=np.zeros(n_s), where=(gercek + tahminli) > 0)
        recall = dogru[gercek > 0] / gercek[gercek > 0]
        return np.array([f1.mean(), recall.mean(), dogru.sum() / cm.sum()])

    rng = np.random.default_rng(tohum)
    farklar = np.empty((tekrar, 3))
    for r in range(tekrar):
        agirlik = np.bincount(rng.integers(0, n_g, n_g), minlength=n_g)
        farklar[r] = metrik(agirlik @ B) - metrik(agirlik @ A)
    nokta = metrik(B.sum(0)) - metrik(A.sum(0))
    return {ad: (nokta[i], *np.quantile(farklar[:, i], [0.025, 0.975]))
            for i, ad in enumerate(["macro_f1", "balanced_accuracy", "accuracy"])}
