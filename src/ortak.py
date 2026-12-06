"""Deney I ve Deney II'nin ORTAK kullandığı ayarlar ve fonksiyonlar.

Model ayarları, sınıf sırası ve metrik hesabı tek yerde durur;
böylece iki deney farklı ölçülmez.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             precision_recall_fscore_support, roc_auc_score)

RANDOM_STATE = 42

# Sınıfların tablo ve grafiklerdeki sabit sırası
SINIFLAR = ["Adoption", "Transfer", "Return to Owner", "Euthanasia/Died", "Other"]

# İki ana deneyde AYNI model parametreleri
# (lbfgs çözücüsü, 3 ve daha fazla sınıfta multinomial kayıp kullanır)
MODEL_PARAMETRELERI = {
    "C": 1.0,              # düzenlileştirmenin tersi (sklearn varsayılanı)
    "solver": "lbfgs",
    "max_iter": 5000,      # yakınsama için yeterince yüksek
    "tol": 1e-4,           # sklearn varsayılanı
    "class_weight": None,
    "random_state": RANDOM_STATE,
}


def model_olustur():
    return LogisticRegression(**MODEL_PARAMETRELERI)


def metrikleri_hesapla(y_gercek, y_tahmin, olasilik, model_siniflari):
    """Genel ve sınıf bazındaki metrikleri uzun tablo olarak döndürür.

    olasilik: predict_proba çıktısı; sütun sırası model_siniflari ile aynı olmalı.
    """
    satirlar = [
        ("accuracy", "genel", accuracy_score(y_gercek, y_tahmin)),
        ("balanced_accuracy", "genel", balanced_accuracy_score(y_gercek, y_tahmin)),
    ]
    p, r, f, destek = precision_recall_fscore_support(
        y_gercek, y_tahmin, labels=SINIFLAR, zero_division=0)
    satirlar += [("precision", "macro", p.mean()),
                 ("recall", "macro", r.mean()),
                 ("f1", "macro", f.mean())]

    sirali = list(model_siniflari)
    aucler = []
    for i, sinif in enumerate(SINIFLAR):
        # one-vs-rest: bu sınıf = 1, diğer hepsi = 0
        auc = roc_auc_score(y_gercek == sinif, olasilik[:, sirali.index(sinif)])
        aucler.append(auc)
        satirlar += [("precision", sinif, p[i]), ("recall", sinif, r[i]),
                     ("f1", sinif, f[i]), ("roc_auc_ovr", sinif, auc),
                     ("destek", sinif, destek[i])]
    satirlar.append(("roc_auc_ovr", "macro", sum(aucler) / len(aucler)))
    return pd.DataFrame(satirlar, columns=["metrik", "sinif", "deger"])
