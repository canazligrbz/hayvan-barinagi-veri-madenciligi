"""Other sınıfı neden tanınmıyor? Teşhis (model/seçim değiştirmez).
Çalıştır: python araclar/other_sinifi_inceleme.py > results/other_sinifi_inceleme.txt
Hücre analizleri yalnız eğitim verisiyle; olasılık incelemesi test tahminleri üzerinde yalnızca betimleyicidir.
"""
import pandas as pd, numpy as np
p = pd.read_csv("data/processed/visits_processed.csv")
v = pd.read_csv("data/processed/visits_raw.csv", usecols=["visit_id","animal_type","outcome_type"], low_memory=False)
tr = p[p.split=="train"].merge(v, on="visit_id")
print("train", len(tr), "Other:", (tr.target=="Other").sum())
# 1) özellik kombinasyonlarında Other payı
for kolonlar in (["intake_type","animal_type"], ["intake_type","animal_type","intake_condition"], ["intake_type","cins_grubu","intake_condition","kisirlik"]):
    g = tr.groupby(kolonlar).target.agg(n="size", other=lambda s:(s=="Other").sum(), euth=lambda s:(s=="Euthanasia/Died").sum())
    g["other_pay"] = g.other/g.n; g["euth_pay"] = g.euth/g.n
    g = g[g.n>=30]
    print("\n==", kolonlar, "| hücre (n>=30):", len(g), "| en yüksek Other payı:", round(g.other_pay.max(),3))
    print(g.sort_values("other_pay",ascending=False).head(4).round(3).to_string())
# 2) tahmin olasılıkları (test, yalnızca betimleyici)
pr = pd.read_csv("results/experiment2_predictions.csv")
o = pr[pr.gercek=="Other"]; d = pr[pr.gercek!="Other"]
pc = [c for c in pr.columns if c.startswith("olasilik_")]
sira = o[pc].rank(axis=1, ascending=False)["olasilik_Other"]
print("\ntest Other n:", len(o), "| ort P(Other) gerçek Other:", o.olasilik_Other.mean().round(4), "| diğerleri:", d.olasilik_Other.mean().round(4))
print("P(Other) max (tüm test):", pr.olasilik_Other.max().round(3), "| gerçek Other'larda max:", o.olasilik_Other.max().round(3), "| medyan:", o.olasilik_Other.median().round(4))
print("gerçek Other'larda Other kaçıncı olasılık (sayı):", sira.value_counts().sort_index().to_dict())
print("tahmin dağılımı (gerçek Other):", o.tahmin.value_counts().to_dict())
pr["ust"] = pr.olasilik_Other >= pr.olasilik_Other.quantile(0.99)
t = pr[pr.ust]; print("P(Other) en yüksek %1:", len(t), "kayıt | içinde gerçek Other:", (t.gercek=="Other").sum(), "→ precision", round((t.gercek=="Other").mean(),3), "| tüm Other'ların", round((t.gercek=="Other").sum()/len(o),3), "'ü")
# 3) Other'ın dağılımı
print("\nOther içinde outcome_type:", tr[tr.target=="Other"].outcome_type.value_counts().to_dict())
print("Other içinde intake_type %:", (tr[tr.target=='Other'].intake_type.value_counts(normalize=True)*100).round(1).to_dict())
print("Other içinde animal_type %:", (tr[tr.target=='Other'].animal_type.value_counts(normalize=True)*100).round(1).to_dict())
w = tr[(tr.intake_type=="Wildlife")]
print("Wildlife eğitimde sonuç %:", (w.target.value_counts(normalize=True)*100).round(1).to_dict(), "n=",len(w))
