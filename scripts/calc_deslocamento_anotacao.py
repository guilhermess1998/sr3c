"""Dice da anotação do DCA1 contra ela mesma deslocada em um pixel (Seção 5.5).

    python scripts/calc_deslocamento_anotacao.py

Para cada uma das 134 imagens, desloca a anotação em 1 pixel em cada uma das quatro
direções e mede o Dice contra a original; a imagem entra com a média das quatro. Dá a
ordem de grandeza da sensibilidade do Dice a um erro de borda de um pixel em vasos finos.
Saída: `results/deslocamento_anotacao_dca1.csv`.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.metrics import dice  # noqa: E402


def desloca(m: np.ndarray, dy: int, dx: int) -> np.ndarray:
    out = np.zeros_like(m)
    h, w = m.shape
    ys = slice(max(dy, 0), h + min(dy, 0))
    xs = slice(max(dx, 0), w + min(dx, 0))
    yo = slice(max(-dy, 0), h + min(-dy, 0))
    xo = slice(max(-dx, 0), w + min(-dx, 0))
    out[ys, xs] = m[yo, xo]
    return out


def main() -> None:
    ds = PairedDataset("dca1")
    linhas = []
    for i in ds.ids:
        g = np.asarray(ds[i].mask, bool)
        ds_ = [dice(desloca(g, dy, dx), g) for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)]]
        linhas.append({"id": i, "dice_desloc_1px": float(np.mean(ds_))})
    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "deslocamento_anotacao_dca1.csv"
    df.to_csv(out, index=False)
    print(f"{len(df)} imagens; Dice médio {df.dice_desloc_1px.mean():.4f} "
          f"(mediana {df.dice_desloc_1px.median():.4f}); salvo: {out}")


if __name__ == "__main__":
    main()
