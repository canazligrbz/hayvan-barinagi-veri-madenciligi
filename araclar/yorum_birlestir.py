"""Yorumlu (çalıştırılmamış) deftere, çalışmış defterdeki kod çıktılarını kopyalar.

Kullanım: python yorum_birlestir.py calismis.ipynb yorumlu.ipynb   (sonuç calismis.ipynb'ye yazılır)
Kod hücrelerinin kaynağı birebir aynı değilse durur.
"""
import sys
import nbformat

calismis = nbformat.read(sys.argv[1], 4)
yorumlu = nbformat.read(sys.argv[2], 4)
a = [c for c in calismis.cells if c.cell_type == "code"]
b = [c for c in yorumlu.cells if c.cell_type == "code"]
assert len(a) == len(b) and all(x.source == y.source for x, y in zip(a, b)), "kod hücreleri farklı"
for x, y in zip(a, b):
    y.outputs, y.execution_count = x.outputs, x.execution_count
yorumlu.metadata = calismis.metadata
nbformat.validate(yorumlu)
nbformat.write(yorumlu, sys.argv[1])
print("kod hücresi:", len(a), "| çıktılı:", sum(bool(c.outputs) for c in b),
      "| yorum hücresi:", sum(c.cell_type == "markdown" and "**Yorum" in c.source for c in yorumlu.cells))
