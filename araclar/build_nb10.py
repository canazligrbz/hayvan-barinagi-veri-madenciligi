"""notebooks/10_dwt_gosterim.ipynb üretir (çalıştırmak için nbconvert ayrıca kullanılır)."""
import nbformat as nbf
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Ek gösterim – Dalgacık Dönüşümü (Haar DWT) ile veri sıkıştırma

- **Amaç:** Ders konusu "veri azaltma" içindeki *Discrete Wavelet Transform (DWT)* yöntemini göstermek.
- **Veri:** Yalnızca **eğitim** ziyaretlerinden çıkarılan **günlük giriş sayısı** zaman serisi.
- **Model yok:** Bu defter modele girdi üretmez, Deney I ve Deney II sonuçlarını etkilemez. Yalnızca sıkıştırma gösterimidir.
- **Yöntem:** Seriyi uzunluğu 2'nin kuvveti olacak şekilde sonuna 0 ekleyerek tamamla → Haar DWT → katsayıların yalnızca en büyük mutlak değerli kısmını tut, kalanı 0 yap → seriyi geri oluştur → hata (RMSE) hesapla.
""")

md("""
## 0. Hazırlık
Kütüphaneleri yüklüyor, eğitim ziyaretlerini ve çıkış sonucu tablosunu okuyoruz. Test hayvanlarına hiç bakmamak için önce kayıtlı ayrımdan yalnızca `split == "train"` satırlarını alıyoruz.
""")
code("""
from pathlib import Path
import numpy as np
import pandas as pd
import pywt
import matplotlib
import matplotlib.pyplot as plt

KOK = Path.cwd().parent
RESULTS, FIGURES = KOK / "results", KOK / "figures"
print("PyWavelets sürümü:", pywt.__version__)

ziyaret = pd.read_csv(KOK / "data/processed/visits_raw.csv", usecols=["visit_id", "intake_datetime"], parse_dates=["intake_datetime"])
ayrim = pd.read_csv(KOK / "data/processed/train_test_split.csv", usecols=["visit_id", "split"])
egitim = ziyaret.merge(ayrim, on="visit_id", validate="one_to_one").query("split == 'train'")
print("Eğitim ziyareti:", len(egitim), "| ilk giriş:", egitim.intake_datetime.min(), "| son giriş:", egitim.intake_datetime.max())
""")

md("""
## 1. Günlük giriş sayısı zaman serisi
Her ziyareti giriş tarihine göre günlere sayıyoruz. İlk günden son güne kadar **her gün** tabloda olsun diye `reindex` ile aralık tamamlanıyor; kayıt olmayan gün 0 sayılır.

**Dikkat:** Seri yalnızca giriş–çıkış eşleşen eğitim ziyaretlerini içerir; barınağın tüm girişleri değildir. 2013 ve 2025 kısmi yıllardır.
""")
code("""
gun = egitim.intake_datetime.dt.normalize()
seri = gun.value_counts().sort_index()
tam_aralik = pd.date_range(seri.index.min(), seri.index.max(), freq="D")
seri = seri.reindex(tam_aralik, fill_value=0)
x = seri.to_numpy(dtype=float)
N0 = len(x)
print("Gün sayısı (N):", N0, "| toplam ziyaret:", int(x.sum()), "| günlük ortalama:", round(x.mean(), 2),
      "| en az/en çok:", int(x.min()), int(x.max()), "| hiç kaydı olmayan gün:", int((x == 0).sum()))
print(seri.head(3).to_string())
""")

md("""
## 2. Uzunluğu 2'nin kuvvetine tamamlama
Haar DWT her adımda seriyi ikiye böler; tam derinlikte inebilmek için uzunluğun 2'nin kuvveti olması istenir. Seriyi **sonuna 0 ekleyerek** bir sonraki 2'nin kuvvetine tamamlıyoruz.

**Not:** Eklenen sıfırlar gerçek gün değildir. Seri sonunda yapay bir "düşüş" oluşturur; bu yüzden hata yalnızca **gerçek N günlük kısımda** hesaplanır.
""")
code("""
N = 1 << (N0 - 1).bit_length()          # N0'dan küçük olmayan en küçük 2'nin kuvveti
xp = np.concatenate([x, np.zeros(N - N0)])
assert len(xp) == N and (N & (N - 1)) == 0 and np.all(xp[:N0] == x)
print(f"Gerçek uzunluk {N0}  →  tamamlanmış uzunluk {N} (= 2^{int(np.log2(N))}); eklenen sıfır: {N - N0}")
""")

md("""
## 3. Haar DWT
`pywt.wavedec` ile Haar dalgacığıyla **tam derinlikte** dönüşüm uyguluyoruz. Çıktı: bir yaklaşıklık (düşük frekans) katsayı grubu ve seviye başına ayrıntı (yüksek frekans) grupları.

**Kontrol:** Toplam katsayı sayısı seri uzunluğuna (N) eşit olmalı, yani dönüşüm bilgi kaybetmez; hiç katsayı atmadan geri oluşturma orijinale eşit olmalı.
""")
code("""
DALGA = "haar"
seviye = pywt.dwt_max_level(N, DALGA)
katsayilar = pywt.wavedec(xp, DALGA, level=seviye)
duz, dilim = pywt.coeffs_to_array(katsayilar)       # tüm katsayıları tek vektöre diz
assert duz.size == N
tam = pywt.waverec(katsayilar, DALGA)[:N]
print("Seviye sayısı:", seviye, "| katsayı grupları:", len(katsayilar), "| toplam katsayı:", duz.size)
print("Katsayı atmadan geri oluşturma, en büyük mutlak fark:", float(np.abs(tam - xp).max()))
print("Seviye boyutları (yaklaşıklık + ayrıntılar):", [len(k) for k in katsayilar])
""")

md("""
## 4. Katsayıların yalnızca en büyük %10'unu tutma
Katsayıları mutlak değerce büyükten küçüğe sıralıyor, en büyük %10'unu bırakıp kalan %90'ı 0 yapıyoruz. Sonra `waverec` ile seriyi geri oluşturuyor ve eklediğimiz sıfırları kırpıyoruz. Büyük katsayılar serinin enerjisinin çoğunu taşır; küçükleri atmak en az bilgi kaybı verir.
""")
code("""
def sikistir_geri_olustur(duz, dilim, oran):
    \"\"\"Mutlak değerce en büyük `oran` kadar katsayıyı tutar, gerisini 0 yapar ve seriyi geri oluşturur.\"\"\"
    k = max(1, int(round(oran * duz.size)))
    en_buyuk = np.argsort(np.abs(duz))[::-1][:k]
    tutulan = np.zeros_like(duz)
    tutulan[en_buyuk] = duz[en_buyuk]
    geri = pywt.waverec(pywt.array_to_coeffs(tutulan, dilim, output_format="wavedec"), DALGA)
    return geri, k

geri10, k10 = sikistir_geri_olustur(duz, dilim, 0.10)
geri10_gercek = geri10[:N0]                          # eklenen sıfırlar kırpılır
rmse10 = float(np.sqrt(np.mean((x - geri10_gercek) ** 2)))
print(f"Tutulan katsayı: {k10} / {N} (%{k10 / N * 100:.1f}) | RMSE (gerçek {N0} gün): {rmse10:.3f} ziyaret/gün")
print("Orijinal serinin standart sapması:", round(x.std(), 3))
""")

md("""
## 5. Orijinal ve geri oluşturulmuş seri
Aynı grafikte orijinal (gri) ve %10 katsayıyla geri oluşturulmuş seri (turuncu) üst üste çiziliyor. Üstte bütün dönem, altta okunabilirlik için bir yıllık dilim var. Serinin genel seviyesi ve uzun dönemli değişim (ör. 2020 başındaki düşüş) korunuyor. Günlük küçük oynaklık düzleşiyor ve Haar'ın doğası gereği eğri basamaklı görünüyor; bazı büyük sivri günler tutuluyor, bazıları kayboluyor. Bunlar atılan küçük katsayıların sonucudur.
""")
code("""
tarih = seri.index
fig, eksen = plt.subplots(2, 1, figsize=(15, 8))
eksen[0].plot(tarih, x, color="#9aa5b1", lw=0.8, label="Orijinal")
eksen[0].plot(tarih, geri10_gercek, color="#f28c28", lw=1.2, label=f"Geri oluşturulan (en büyük %10 katsayı, RMSE {rmse10:.2f})")
eksen[0].set_title("Günlük giriş sayısı (eğitim): bütün dönem"); eksen[0].set_ylabel("Giriş sayısı / gün"); eksen[0].legend(loc="upper left")
dilim_baslangic, dilim_bitis = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-12-31")
sec = (tarih >= dilim_baslangic) & (tarih <= dilim_bitis)
eksen[1].plot(tarih[sec], x[sec], color="#9aa5b1", lw=1.2, marker="o", ms=3, label="Orijinal")
eksen[1].plot(tarih[sec], geri10_gercek[sec], color="#f28c28", lw=1.8, label="Geri oluşturulan (%10)")
eksen[1].set_title("Yakın görünüm: 2019"); eksen[1].set_ylabel("Giriş sayısı / gün"); eksen[1].legend(loc="upper left")
plt.tight_layout()
fig.savefig(FIGURES / "dwt_orijinal_vs_geri.png", dpi=150)
plt.show()
""")

md("""
## 6. Tutulan katsayı oranı ve hata (RMSE) tablosu
Aynı işlemi birkaç farklı oran için tekrarlıyoruz. Her oran için tutulan katsayı sayısı, RMSE (ziyaret/gün), RMSE'nin serinin standart sapmasına oranı ve korunan enerji yüzdesi hesaplanıyor. Oran küçüldükçe depolanan sayı azalır, hata artar. `%100` satırı kontrol amaçlıdır (hata ≈ 0 olmalı).

**Not:** Oran, tamamlanmış N uzunluğuna göre alınmıştır; orijinal N0 uzunluğuna göre karşılığı ayrı sütunda.

**Dikkat – `korunan_enerji_%`:** Enerji ortalama düzeyi de içerdiği için hızla %90'ın üstüne çıkar ve hatanın iyi ölçüsü değildir. Asıl ölçüt **RMSE** ve **RMSE/std**'dir. Ayrıca %50 satırındaki küçük hata, tamamlama sıfırlarının birçok katsayıyı zaten 0 yapmasından gelir (sıkıştırma kazancı gerçek değil).
""")
code("""
satirlar = []
toplam_enerji = float(np.sum(duz ** 2))
for oran in [1.0, 0.5, 0.25, 0.10, 0.05, 0.02, 0.01]:
    geri, k = sikistir_geri_olustur(duz, dilim, oran)
    hata = float(np.sqrt(np.mean((x - geri[:N0]) ** 2)))
    tutulan_enerji = float(np.sum(np.sort(duz ** 2)[::-1][:k])) / toplam_enerji * 100
    satirlar.append({"tutulan_oran_%": oran * 100, "tutulan_katsayi": k, "N0_gore_oran_%": round(k / N0 * 100, 1),
                     "RMSE": round(hata, 3), "RMSE/std": round(hata / x.std(), 3), "korunan_enerji_%": round(tutulan_enerji, 2)})
dwt_tablo = pd.DataFrame(satirlar)
print(dwt_tablo.to_string(index=False))
dwt_tablo.to_csv(RESULTS / "dwt_oran_rmse.csv", index=False, encoding="utf-8-sig")
assert dwt_tablo.loc[0, "RMSE"] < 1e-6, "%100 katsayıyla geri oluşturma orijinale eşit olmalı"
""")

md("""
## 7. Hata ve oran ilişkisi grafiği
Tablodaki RMSE'yi tutulan katsayı oranına karşı çiziyoruz. Katsayıların küçük bir kısmı hatayı hızla düşürüyor; sonraki katsayıların katkısı azalıyor. Sıkıştırmanın işe yaramasının nedeni budur.
""")
code("""
fig, ax = plt.subplots(figsize=(8, 4.8))
t = dwt_tablo[dwt_tablo["tutulan_oran_%"] < 100]
ax.plot(t["tutulan_oran_%"], t["RMSE"], marker="o", color="#1b998b")
for _, r in t.iterrows():
    ax.annotate(f'{r["RMSE"]:.2f}', (r["tutulan_oran_%"], r["RMSE"]), textcoords="offset points", xytext=(0, 8), ha="center")
ax.set_xlabel("Tutulan katsayı oranı (%)"); ax.set_ylabel("RMSE (giriş sayısı / gün)")
ax.set_title("Haar DWT: tutulan katsayı oranına göre hata")
ax.axhline(x.std(), color="#9aa5b1", ls="--", label=f"Serinin std'si ({x.std():.2f})"); ax.legend()
plt.tight_layout(); fig.savefig(FIGURES / "dwt_oran_rmse.png", dpi=150); plt.show()
""")

md("""
## 8. Özet ve sınırlılıklar
- Seri N0 gündür; sıfır ekleyerek 2'nin kuvveti olan N uzunluğuna tamamlandı.
- Haar DWT uzunluğu değiştirmez (N katsayı). **Sıkıştırma**, katsayıların büyük kısmının atılıp yalnızca en büyük mutlak değerlilerin (ve konumlarının) saklanmasıyla olur.
- En büyük %10 katsayı (819 sayı), orijinal 4.234 günlük serinin yaklaşık %19'una karşılık gelir; hata serinin standart sapmasının yaklaşık %43'ü kadardır (tablo). Yani genel eğilim korunur, günlük oynaklık büyük ölçüde kaybolur.
- **Sınırlılıklar:** (1) Seri yalnızca eşleşen eğitim ziyaretlerinden kuruldu. (2) Tek dalgacık (Haar) ve tek eşikleme kuralı denendi; başka dalgacıklar denenmedi. (3) Saklama maliyeti, seçilen katsayıların konumunu da içerir; burada yalnızca katsayı sayısı raporlandı. (4) Bu gösterim modele girmez.
""")

nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
yol = KOK / "notebooks" / "10_dwt_gosterim.ipynb"
nbf.write(nb, yol)
print("yazıldı:", yol)
