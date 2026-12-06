"""Aşama 7: final tablolar. Yeni hesap/model yok; mevcut sonuç CSV'lerinden derlenir.

Çalıştırma (proje klasöründen):  python araclar/final_tablolar.py
"""
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
SINIFLAR = ["Adoption", "Transfer", "Return to Owner", "Euthanasia/Died", "Other"]


def oku(ad):
    return pd.read_csv(R / ad, encoding="utf-8-sig")


def yaz(t, ad):
    t.to_csv(R / ad, index=False, encoding="utf-8-sig")
    print(f"\n== {ad}\n{t.to_string(index=False)}")


k = oku("stage6c_experiment1_vs_experiment2.csv")

# 1) Deney I vs Deney II (genel)
adlar = {("accuracy", "genel"): "Accuracy", ("balanced_accuracy", "genel"): "Balanced Accuracy",
         ("precision", "macro"): "Macro Precision", ("recall", "macro"): "Macro Recall", ("f1", "macro"): "Macro F1",
         ("roc_auc_ovr", "macro"): "Macro ROC-AUC (OvR)", ("model_sn", "genel"): "Model eğitim süresi (sn, tek ölçüm)",
         ("hazirlik_sn", "genel"): "Hazırlık süresi (sn, tek ölçüm)", ("n_iter", "genel"): "İterasyon sayısı",
         ("sutun", "genel"): "Model sütunu", ("egitim_satiri", "genel"): "Eğitim satırı"}
satirlar = []
for (m, s), ad in adlar.items():
    r = k[(k.metrik == m) & (k.sinif == s)].iloc[0]
    satirlar.append({"olcut": ad, "deney_I": round(r.deney_I, 4), "deney_II": round(r.deney_II, 4), "fark": round(r.fark, 4)})
yaz(pd.DataFrame(satirlar), "final_1_deney1_vs_deney2.csv")

# 2) Ek deney (ablation): CV ve test
yaz(oku("stage6c_ablation_cv_and_test.csv"), "final_2_ablation.csv")

# 3) Sınıf bazında metrikler
satirlar = []
for s in SINIFLAR:
    satir = {"sinif": s}
    for m, kisa in [("precision", "precision"), ("recall", "recall"), ("f1", "f1"), ("roc_auc_ovr", "auc")]:
        r = k[(k.metrik == m) & (k.sinif == s)].iloc[0]
        satir[f"{kisa}_I"], satir[f"{kisa}_II"] = round(r.deney_I, 4), round(r.deney_II, 4)
    satirlar.append(satir)
yaz(pd.DataFrame(satirlar), "final_3_sinif_bazinda.csv")

# 4) Ek deneyler (test)
yaz(oku("stage6c_alternatives_cv_and_test.csv"), "final_4_ek_deneyler.csv")
oku("stage6c_alternatives_class_metrics_test.csv").to_csv(R / "final_4b_ek_deneyler_sinif.csv", index=False, encoding="utf-8-sig")

# 5) Veri kalitesi: öncesi / sonrası
yaz(oku("stage6c_data_quality_before_after.csv"), "final_5_veri_kalitesi_once_sonra.csv")
