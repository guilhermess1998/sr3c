"""Calibração das três U-Nets na validação do DCA1 (ADR 0019, E6).

    python scripts/run_revisao_calibracao.py

ECE com 15 faixas de largura igual sobre todos os pixels do campo de visão das 19 imagens
de validação, e a curva de confiabilidade (fração de vaso por faixa de p). Descritivo.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

FAIXAS = 15


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    bordas = np.linspace(0, 1, FAIXAS + 1)
    linhas, resumo = [], []
    for nome, ck, base in [("U-Net fraca", "unet_fraca.pt", 8),
                           ("U-Net treinada", "unet_dca1.pt", 16),
                           ("U-Net forte", "unet_forte.pt", 24)]:
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        P, Y = [], []
        for i in ids:
            s = ds[i]
            p = seg.predict(s.image)
            P.append(p[s.fov]), Y.append(s.mask[s.fov])
        p, y = np.concatenate(P), np.concatenate(Y).astype(float)
        k = np.clip(np.digitize(p, bordas[1:-1]), 0, FAIXAS - 1)
        ece = 0.0
        for f in range(FAIXAS):
            sel = k == f
            if not sel.any():
                continue
            conf, frac, n = p[sel].mean(), y[sel].mean(), int(sel.sum())
            ece += n / p.size * abs(conf - frac)
            linhas.append({"classificador": nome, "faixa": f, "p_medio": conf,
                           "fracao_vaso": frac, "n": n})
        # Só a faixa de vão interessa ao método: pixels com 0,15 <= p <= 0,5.
        vao = (p >= 0.15) & (p <= 0.5)
        resumo.append({"classificador": nome, "ece": ece, "pixels": p.size,
                       "p_medio_vao": p[vao].mean(), "fracao_vaso_vao": y[vao].mean(),
                       "brier": float(np.mean((p - y) ** 2))})
        r = resumo[-1]
        print(f"{nome}: ECE {ece:.4f}  Brier {r['brier']:.4f}  faixa 0,15-0,5: p médio "
              f"{r['p_medio_vao']:.3f}, fração de vaso {r['fracao_vaso_vao']:.3f}", flush=True)
    pd.DataFrame(linhas).to_csv(ROOT / "results/revisao_calibracao_curva_dca1_val.csv", index=False)
    pd.DataFrame(resumo).to_csv(ROOT / "results/revisao_calibracao_dca1_val.csv", index=False)
    print("salvo: results/revisao_calibracao_{,curva_}dca1_val.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
