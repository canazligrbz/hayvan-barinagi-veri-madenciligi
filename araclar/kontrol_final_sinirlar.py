import sys, json
from pathlib import Path
import numpy as np, pandas as pd, nbformat

KOK = Path.cwd()
sys.path.append(str(KOK / "src"))
from onisleme import temel_ozellikler, pipeline_kur
from donusturme import YasAyristirici
from ozellikler import ziyaret_numarasi_ekle
from indirgeme import egit_ve_uygula

veri = pd.read_csv("data/processed/visits_raw.csv", low_memory=False, parse_dates=["intake_datetime"])
ayrim = pd.read_csv("data/processed/train_test_split.csv")
def oku(b):
    d = veri[veri.visit_id.isin(ayrim.loc[ayrim.split == b, "visit_id"])].reset_index(drop=True)
    return ziyaret_numarasi_ekle(d, KOK / "data/raw/intakes.csv")
tr, te = oku("train"), oku("test")
X, Xt = temel_ozellikler(tr), temel_ozellikler(te)
cfg = json.load(open("results/stage6b_chosen_config.json", encoding="utf-8"))
p = pipeline_kur(cfg["kategorik"], sayisal=cfg["sayisal"], ikili=cfg["ikili"],
                 yas_ayristirici=YasAyristirici("karar_agaci", k=10), **cfg["hazirlik"])
r = egit_ve_uygula(p, X, tr["target"], Xt)
a = r["on"].named_steps["sutunlar"].named_transformers_["yas_bin"].named_steps["ayristir"]
print("final fit satiri:", a.n_fit_, "| egitim:", len(X), "| test:", len(Xt))
print("final sinirlar:", a.sinirlar_.tolist())
d2 = pd.read_csv("results/experiment2_predictions.csv")
print("experiment2 tahminleri ile ayni:", bool((d2.tahmin.to_numpy() == r["tahmin"]).all()))

print("\n--- defter hucreleri (In[n], ilk anlamli satir) ---")
for yol in sorted(Path("notebooks").glob("*.ipynb")):
    nb = nbformat.read(yol, 4)
    print("\n#####", yol.name)
    baslik = ""
    for c in nb.cells:
        if c.cell_type == "markdown":
            h = [s for s in c.source.splitlines() if s.startswith("#")]
            if h:
                baslik = h[-1].lstrip("# ")
        else:
            s = [x for x in c.source.splitlines() if x.strip() and not x.startswith(("import", "from"))]
            print(f"In[{c.execution_count}] | {baslik[:60]} | {s[0][:80] if s else ''}")
