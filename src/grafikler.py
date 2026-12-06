"""Yeniden kullanılabilir çizim fonksiyonları.

Her fonksiyon bir veri alır, grafiği çizer, `dosya` yoluna PNG olarak kaydeder.
Deney II'deki "öncesi / sonrası" grafikleri aynı fonksiyonlara farklı veri,
başlık ve dosya adı verilerek çizilecek.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Ellipse, Patch, Polygon, Rectangle
from scipy import stats
from wordcloud import WordCloud

from ortak import RANDOM_STATE, SINIFLAR

# her sınıfın bütün grafiklerde aynı rengi
SINIF_RENKLERI = {"Adoption": "#0072B2", "Transfer": "#E69F00", "Return to Owner": "#009E73",
                  "Euthanasia/Died": "#D55E00", "Other": "#CC79A7"}


def bitir(fig, dosya):
    """Grafiği kaydeder ve ekranda gösterir."""
    fig.savefig(dosya, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


# ---------------------------------------------------------------- temel grafikler
def sinif_dagilimi(y, baslik, dosya):
    sayim = y.value_counts().reindex(SINIFLAR, fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    cubuk = ax.bar(sayim.index, sayim.values, color=[SINIF_RENKLERI[s] for s in sayim.index])
    ax.bar_label(cubuk, labels=[f"{v:,}\n(%{v / sayim.sum() * 100:.2f})" for v in sayim.values])
    ax.set_ylim(0, sayim.max() * 1.18)
    ax.set_ylabel("Ziyaret sayısı")
    ax.set_title(baslik)
    bitir(fig, dosya)


def histogramlar(paneller, baslik, dosya, bins=60):
    """paneller: [(seri, panel_basligi, x_etiketi), ...]"""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(7 * len(paneller), 5), squeeze=False)
    for ax, (x, ad, xlab) in zip(eksen[0], paneller):
        x = x.dropna()
        ax.hist(x, bins=bins, color="#4C72B0", edgecolor="white", linewidth=0.3)
        ax.axvline(x.mean(), color="red", linestyle="--", label=f"ortalama {x.mean():.1f}")
        ax.axvline(x.median(), color="black", label=f"medyan {x.median():.1f}")
        ax.set_title(ad); ax.set_xlabel(xlab); ax.set_ylabel("Frekans"); ax.legend()
    fig.suptitle(baslik)
    bitir(fig, dosya)


def kutu_grafikleri(paneller, baslik, dosya):
    fig, eksen = plt.subplots(len(paneller), 1, figsize=(12, 2.8 * len(paneller)), squeeze=False)
    for ax, (x, ad, xlab) in zip(eksen[:, 0], paneller):
        ax.boxplot(x.dropna(), orientation="horizontal", widths=0.6,
                   flierprops={"markersize": 3, "alpha": 0.3})
        ax.set_title(ad); ax.set_xlabel(xlab); ax.set_yticks([])
    fig.suptitle(baslik)
    fig.tight_layout()
    bitir(fig, dosya)


def quantile_grafikleri(paneller, baslik, dosya):
    """Quantile plot: sıralı değerler, f_i = (i - 0.5) / n karşısında."""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(7 * len(paneller), 5), squeeze=False)
    for ax, (x, ad, ylab) in zip(eksen[0], paneller):
        x = np.sort(x.dropna().to_numpy())
        f = (np.arange(1, len(x) + 1) - 0.5) / len(x)
        ax.plot(f, x, ".", markersize=2)
        for q, etiket in [(0.25, "Q1"), (0.5, "Medyan"), (0.75, "Q3")]:
            deger = np.quantile(x, q)
            ax.plot(q, deger, "ro"); ax.annotate(f"{etiket}={deger:.1f}", (q, deger), textcoords="offset points", xytext=(-55, 8))
        ax.set_title(ad); ax.set_xlabel("f (verinin bu değere kadar olan oranı)"); ax.set_ylabel(ylab)
    fig.suptitle(baslik)
    bitir(fig, dosya)


def qq_grafikleri(paneller, baslik, dosya):
    """Normal dağılıma karşı Q-Q grafiği; noktalar doğru üzerindeyse dağılım normale yakındır."""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(7 * len(paneller), 5.5), squeeze=False)
    for ax, (x, ad, ylab) in zip(eksen[0], paneller):
        stats.probplot(x.dropna(), dist="norm", plot=ax)
        ax.get_lines()[0].set_markersize(2)
        ax.set_title(ad); ax.set_xlabel("Normal dağılımın teorik kantilleri"); ax.set_ylabel(ylab)
    fig.suptitle(baslik)
    bitir(fig, dosya)


def sinif_orantili_orneklem(df, hedef, n):
    """Sınıf oranlarını koruyan rastgele örneklem."""
    return df.groupby(hedef).sample(frac=n / len(df), random_state=RANDOM_STATE)


def sacilim(df, ciftler, hedef, baslik, dosya, n=5000):
    """ciftler: [(x, y), ...]. Üst üste binen kesikli değerler görülsün diye yalnızca ÇİZİMDE titreşim eklenir."""
    ornek = sinif_orantili_orneklem(df, hedef, n).sample(frac=1, random_state=RANDOM_STATE)
    rng = np.random.default_rng(RANDOM_STATE)
    fig, eksen = plt.subplots(1, len(ciftler), figsize=(7 * len(ciftler), 5.5), squeeze=False)
    for ax, (x, y) in zip(eksen[0], ciftler):
        ax.scatter(ornek[x] + rng.uniform(-0.3, 0.3, len(ornek)) * (x != "age_days"),
                   ornek[y] + rng.uniform(-0.3, 0.3, len(ornek)) * (y != "age_days"),
                   c=ornek[hedef].map(SINIF_RENKLERI), s=7, alpha=0.4)
        ax.set_xlabel(x); ax.set_ylabel(y)
    fig.legend(handles=[Patch(color=SINIF_RENKLERI[s], label=s) for s in SINIFLAR], loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.05))
    fig.suptitle(f"{baslik} (sınıf orantılı örneklem, n={len(ornek):,})")
    bitir(fig, dosya)


def sacilim_matrisi(df, sutunlar, hedef, baslik, dosya, n=3000):
    # son çizilen sınıf baskın görünmesin diye satırlar karıştırılır
    ornek = sinif_orantili_orneklem(df, hedef, n).sample(frac=1, random_state=RANDOM_STATE)
    cizim = ornek[sutunlar].astype(float)
    rng = np.random.default_rng(RANDOM_STATE)
    for s in sutunlar:
        if s != "age_days":                       # titreşim yalnızca çizim için
            cizim[s] = cizim[s] + rng.uniform(-0.3, 0.3, len(cizim))
    renk = ornek[hedef].map(SINIF_RENKLERI)

    k = len(sutunlar)
    fig, eksen = plt.subplots(k, k, figsize=(2.7 * k, 2.7 * k))
    for i, ys in enumerate(sutunlar):
        for j, xs in enumerate(sutunlar):
            ax = eksen[i, j]
            if i == j:   # köşegen: tek değişkenin histogramı
                ax.hist(ornek[xs], bins=30, color="#777777")
            else:        # bütün sınıflar tek çağrıda, karışık sırayla
                ax.scatter(cizim[xs], cizim[ys], c=renk, s=5, alpha=0.35, linewidths=0)
            if i == k - 1:
                ax.set_xlabel(xs)
            if j == 0:
                ax.set_ylabel(ys)
    fig.legend(handles=[Patch(color=SINIF_RENKLERI[s], label=s) for s in SINIFLAR],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(f"{baslik} (sınıf orantılı örneklem, n={len(ornek):,}; köşegen: histogram)", y=0.995)
    fig.tight_layout()
    bitir(fig, dosya)


def isi_haritalari(paneller, baslik, dosya, vmin=0, vmax=1, cmap="Blues"):
    """paneller: [(matris, panel_basligi), ...]"""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(9 * len(paneller), 7), squeeze=False)
    for ax, (m, ad) in zip(eksen[0], paneller):
        sns.heatmap(m, annot=True, fmt=".2f", vmin=vmin, vmax=vmax, cmap=cmap, square=True, ax=ax)
        ax.set_title(ad)
        ax.tick_params(axis="x", rotation=40); ax.tick_params(axis="y", rotation=0)
    fig.suptitle(baslik)
    fig.tight_layout()
    bitir(fig, dosya)


def eksik_deger_grafigi(paneller, baslik, dosya):
    """paneller: [(tablo, panel_basligi), ...]; tablo: satır = sütun adı, sütun = eksiklik türü, değer = yüzde."""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(9 * len(paneller), 5.5), squeeze=False)
    renkler = {"gerçek boş": "#4D4D4D", "NULL": "#D55E00", "Unknown": "#E69F00", "0 years": "#0072B2"}
    for ax, (tablo, ad) in zip(eksen[0], paneller):
        sol = np.zeros(len(tablo))
        for tur in tablo.columns:
            ax.barh(tablo.index, tablo[tur], left=sol, color=renkler[tur], label=tur)
            sol += tablo[tur].to_numpy()
        for i, toplam in enumerate(sol):
            ax.text(toplam + 0.5, i, "<0,01%" if 0 < toplam < 0.01 else f"%{toplam:.2f}", va="center")
        ax.set_xlim(0, max(sol.max() * 1.2, 1)); ax.invert_yaxis()
        ax.set_title(ad); ax.set_xlabel("Satırların yüzdesi"); ax.legend(loc="lower right")
    fig.suptitle(baslik)
    fig.tight_layout()
    bitir(fig, dosya)


def adet_cubuklari(seri, baslik, dosya, log=True):
    """Farklı büyüklükteki sorun sayıları için yatay çubuk (log ölçek)."""
    fig, ax = plt.subplots(figsize=(12, 0.45 * len(seri) + 1.5))
    cubuk = ax.barh(seri.index, seri.values, color="#4C72B0")
    ax.bar_label(cubuk, labels=[f"{int(v):,}" for v in seri.values], padding=3)
    if log:
        ax.set_xscale("log"); ax.set_xlabel("Adet (LOGARİTMİK ölçek)")
        ax.set_xlim(0.8, seri.max() * 6)
    ax.invert_yaxis(); ax.set_title(baslik)
    bitir(fig, dosya)


def yigilmis_sonuc(df, kategori, hedef, baslik, dosya):
    """Her kategori için sonuç sınıflarının yüzdesi (%100 yığılmış çubuk)."""
    n = df[kategori].value_counts()
    oran = pd.crosstab(df[kategori], df[hedef], normalize="index").reindex(index=n.index, columns=SINIFLAR) * 100
    etiket = [f"{k} (n={n[k]:,})" for k in oran.index]
    fig, ax = plt.subplots(figsize=(13, 0.65 * len(oran) + 2))
    sol = np.zeros(len(oran))
    for s in SINIFLAR:
        deger = oran[s].to_numpy()
        ax.barh(etiket, deger, left=sol, color=SINIF_RENKLERI[s], label=s)
        for i, v in enumerate(deger):
            if v >= 5:
                ax.text(sol[i] + v / 2, i, f"%{v:.0f}", ha="center", va="center", color="white", fontsize=9)
        sol += deger
    ax.set_xlim(0, 100); ax.invert_yaxis(); ax.set_xlabel("Yüzde (her satır %100)"); ax.set_title(baslik)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=5)
    bitir(fig, dosya)


# ---------------------------------------------------------------- ileri düzey grafikler
def paralel_koordinat(df, sutunlar, hedef, baslik, dosya, sinif_basina=150):
    """Solda her sınıftan eşit sayıda örnek çizgi, sağda sınıf medyanları (eğitimin tamamından)."""
    alt, ust = df[sutunlar].quantile(0.0), df[sutunlar].quantile(0.99)
    alt["age_days"] = max(alt.get("age_days", 0), 0)
    olcekle = lambda t: ((t - alt) / (ust - alt)).clip(0, 1)        # yalnızca çizim için 0-1
    ornek = df.groupby(hedef).sample(sinif_basina, random_state=RANDOM_STATE).sample(frac=1, random_state=RANDOM_STATE)
    x = np.arange(len(sutunlar))
    rng = np.random.default_rng(RANDOM_STATE)

    fig, (sol, sag) = plt.subplots(1, 2, figsize=(18, 6))
    for deger, sinif in zip(olcekle(ornek[sutunlar]).to_numpy(), ornek[hedef]):
        sol.plot(x, deger + rng.uniform(-0.012, 0.012, len(x)), color=SINIF_RENKLERI[sinif], alpha=0.15, linewidth=0.8)
    sol.set_title(f"Örnek ziyaretler (her sınıftan {sinif_basina}; oranlar GERÇEK DEĞİL)")
    medyan = df.groupby(hedef)[sutunlar].mean()
    for sinif in SINIFLAR:
        sag.plot(x, olcekle(medyan.loc[sinif]).to_numpy(), "o-", color=SINIF_RENKLERI[sinif], linewidth=2.2)
    sag.set_title("Sınıf ORTALAMALARI (eğitimin tamamı)")
    for ax in (sol, sag):
        ax.set_xticks(x, sutunlar, rotation=15); ax.set_ylim(-0.03, 1.03)
        ax.set_ylabel("0-1 ölçeklenmiş değer (üst sınır: %99'luk dilim)")
    fig.legend(handles=[Line2D([], [], color=SINIF_RENKLERI[s], linewidth=3, label=s) for s in SINIFLAR],
               loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(baslik)
    bitir(fig, dosya)


def _dilimle(degerler, x, y, g, h):
    """Dikdörtgeni uzun kenarı boyunca, değerlerle orantılı dilimlere böler (slice-and-dice)."""
    toplam = sum(degerler)
    kutular = []
    for d in degerler:
        pay = d / toplam
        if g >= h:
            kutular.append((x, y, g * pay, h)); x += g * pay
        else:
            kutular.append((x, y, g, h * pay)); y += h * pay
    return kutular


def treemap(df, seviye1, seviye2, hedef, baslik, dosya):
    """3 seviyeli tree-map: dış kutu seviye1, iç kutu seviye2, renkli dilimler sonuç sınıfı.
    Her kutunun ALANI ziyaret sayısıyla orantılıdır."""
    fig, ax = plt.subplots(figsize=(18, 11))
    n1 = df[seviye1].value_counts()
    for (ad1, adet1), (x, y, g, h) in zip(n1.items(), _dilimle(list(n1.values), 0, 0, 160, 100)):
        d1 = df[df[seviye1] == ad1]
        n2 = d1[seviye2].value_counts()
        for (ad2, adet2), (x2, y2, g2, h2) in zip(n2.items(), _dilimle(list(n2.values), x, y, g, h)):
            n3 = d1.loc[d1[seviye2] == ad2, hedef].value_counts().reindex(SINIFLAR).dropna()
            for (ad3, _), (x3, y3, g3, h3) in zip(n3.items(), _dilimle(list(n3.values), x2, y2, g2, h2)):
                ax.add_patch(Rectangle((x3, y3), g3, h3, facecolor=SINIF_RENKLERI[ad3], edgecolor="white", linewidth=0.4))
            ax.add_patch(Rectangle((x2, y2), g2, h2, fill=False, edgecolor="white", linewidth=2))
            yatay, dikey = g2 > 14 and h2 > 6, g2 > 4 and h2 > 18
            if yatay or dikey:      # yalnızca sığan kutulara yazı; dar kutuda dik yaz
                ax.text(x2 + g2 / 2, y2 + h2 / 2, f"{ad2}\n{adet2:,}", ha="center", va="center", fontsize=9,
                        rotation=0 if yatay else 90,
                        bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        ax.add_patch(Rectangle((x, y), g, h, fill=False, edgecolor="black", linewidth=3))
        if g > 4 and h > 6:
            ax.text(x + 0.8, y + h - 1.2, f"{ad1} ({adet1:,})", fontsize=13, fontweight="bold", va="top",
                    rotation=0 if g > 20 else 90,
                    bbox={"facecolor": "yellow", "alpha": 0.9, "edgecolor": "black"})
    ax.set_xlim(0, 160); ax.set_ylim(0, 100); ax.axis("off")
    ax.legend(handles=[Patch(color=SINIF_RENKLERI[s], label=s) for s in SINIFLAR], loc="upper center", bbox_to_anchor=(0.5, 0), ncol=5)
    kucuk = ", ".join(f"{k} n={v:,}" for k, v in n1.items() if v / n1.sum() < 0.03)
    ax.set_title(f"{baslik}\nÇok küçük (etiketsiz) türler: {kucuk}")
    bitir(fig, dosya)


def kelime_bulutlari(paneller, baslik, dosya):
    """paneller: [(frekans_serisi, panel_basligi), ...]; yazı boyutu sıklıkla ilişkilidir."""
    fig, eksen = plt.subplots(1, len(paneller), figsize=(11 * len(paneller), 6), squeeze=False)
    for ax, (frekans, ad) in zip(eksen[0], paneller):
        bulut = WordCloud(width=1200, height=700, background_color="white", max_words=80,
                          random_state=RANDOM_STATE, prefer_horizontal=0.95, relative_scaling=0.6,
                          colormap="viridis").generate_from_frequencies(frekans.to_dict())
        ax.imshow(bulut, interpolation="bilinear"); ax.axis("off"); ax.set_title(ad)
    fig.suptitle(baslik)
    bitir(fig, dosya)


def piksel_gorsellestirme(df, siralama, sayisal_pencereler, kategorik_pencereler, baslik, dosya):
    """Her pencere bir özellik, her piksel bir ziyaret. Bütün pencerelerde piksel konumu aynı ziyarettir.
    Ziyaretler `siralama` sütununa göre küçükten büyüğe, soldan sağa ve yukarıdan aşağıya dizilir."""
    d = df.sort_values([siralama, "visit_id"], kind="stable")
    genislik = int(np.ceil(np.sqrt(len(d))))

    def izgara(v):
        dolgu = np.full(genislik * genislik, np.nan)
        dolgu[:len(v)] = v
        return dolgu.reshape(genislik, genislik)

    adet = len(sayisal_pencereler) + len(kategorik_pencereler)
    satir = int(np.ceil(adet / 3))
    fig, eksen = plt.subplots(satir, 3, figsize=(18, 6.3 * satir))
    eksen = eksen.ravel()
    i = 0
    for sutun, ad, ust in sayisal_pencereler:
        v = d[sutun].to_numpy(dtype=float)
        if sutun == "age_days":   # çarpık olduğu için renk ölçeği logaritmik
            im = eksen[i].imshow(izgara(np.clip(v, 1, None)), cmap="viridis", norm=LogNorm(), interpolation="nearest")
        else:
            im = eksen[i].imshow(izgara(v), cmap="viridis", vmax=ust, interpolation="nearest")
        fig.colorbar(im, ax=eksen[i], fraction=0.046)
        eksen[i].set_title(ad); i += 1
    for sutun, ad, renkler in kategorik_pencereler:
        kodlar = d[sutun].map({k: j for j, k in enumerate(renkler)}).to_numpy(dtype=float)
        im = eksen[i].imshow(izgara(kodlar), cmap=ListedColormap(list(renkler.values())), vmin=-0.5,
                             vmax=len(renkler) - 0.5, interpolation="nearest")
        # sayısal pencerelerle aynı boyutta olsun diye görünmez renk çubuğu yeri
        fig.colorbar(im, ax=eksen[i], fraction=0.046).ax.set_visible(False)
        eksen[i].legend(handles=[Patch(color=c, label=k) for k, c in renkler.items()],
                        loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=3, fontsize=8)
        eksen[i].set_title(ad); i += 1
    for ax in eksen:
        ax.set_xticks([]); ax.set_yticks([])
    for ax in eksen[i:]:
        ax.axis("off")
    fig.suptitle(baslik, fontsize=14)
    fig.tight_layout()
    bitir(fig, dosya)


def _yuz_ciz(ax, d, renk):
    """d: 0-1 arasında 7 değer içeren sözlük."""
    yuz_g = 1.3 + 0.7 * d["yuz_genisligi"]
    ax.add_patch(Ellipse((0, 0), yuz_g, 2.0, facecolor=renk, alpha=0.25, edgecolor="black", linewidth=1.5))
    goz = 0.10 + 0.22 * d["goz_boyu"]
    for yon in (-1, 1):
        ax.add_patch(Ellipse((yon * 0.32, 0.28), goz, goz * 0.7, facecolor="white", edgecolor="black"))
        ax.add_patch(Ellipse((yon * 0.32, 0.28), goz * 0.35, goz * 0.35, facecolor="black"))
        egim = (d["kas_egimi"] - 0.5) * 0.28
        ax.plot([yon * 0.17, yon * 0.49], [0.52 - egim / 2, 0.52 + egim / 2], color="black", linewidth=2.5)
    burun = 0.12 + 0.35 * d["burun_boyu"]
    ax.add_patch(Polygon([(0, 0.15), (-0.09, 0.15 - burun), (0.09, 0.15 - burun)], fill=False, edgecolor="black"))
    ag_g = 0.3 + 0.55 * d["agiz_genisligi"]
    egri = (d["gulumseme"] - 0.5) * 2                      # -1 (üzgün) ... +1 (gülen)
    if abs(egri) < 0.05:
        ax.plot([-ag_g / 2, ag_g / 2], [-0.52, -0.52], color="black", linewidth=2)
    else:
        yukseklik = 0.35 * abs(egri)
        aci = (200, 340) if egri > 0 else (20, 160)
        ax.add_patch(Arc((0, -0.52), ag_g, yukseklik, theta1=aci[0], theta2=aci[1], linewidth=2))
    kulak = 0.15 + 0.3 * d["kulak_boyu"]
    for yon in (-1, 1):
        ax.add_patch(Ellipse((yon * (yuz_g / 2 + kulak / 4), 0.1), kulak / 2, kulak, fill=False, edgecolor="black"))
    ax.set_xlim(-1.35, 1.35); ax.set_ylim(-1.15, 1.15); ax.set_aspect("equal"); ax.axis("off")


def chernoff_yuzleri(profil, esleme, baslik, dosya):
    """profil: satır = sınıf, sütun = özellik (ortalama/oran).
    esleme: {yüz_parçası: (profil_sütunu, açıklama)}.
    Her özellik sınıflar arasında min-max ile 0-1'e çekilir (farklar BÜYÜTÜLÜR)."""
    olcekli = (profil - profil.min()) / (profil.max() - profil.min())
    olcekli = olcekli.fillna(0.5)
    fig, eksen = plt.subplots(2, 3, figsize=(16, 10))
    eksen = eksen.ravel()
    for ax, sinif in zip(eksen, SINIFLAR):
        _yuz_ciz(ax, {parca: olcekli.loc[sinif, sutun] for parca, (sutun, _) in esleme.items()}, SINIF_RENKLERI[sinif])
        ax.set_title(sinif, fontweight="bold")
    eksen[5].axis("off")
    metin = "Yüz parçası → özellik\n(büyük = o özellik sınıflar içinde yüksek)\n\n" + "\n".join(
        f"• {aciklama}" for _, aciklama in esleme.values())
    eksen[5].text(0, 0.5, metin, va="center", fontsize=11)
    fig.suptitle(baslik, fontsize=14)
    bitir(fig, dosya)
