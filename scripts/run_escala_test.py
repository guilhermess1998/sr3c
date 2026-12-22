"""Teste do descompasso de escala DCA1 → XCAD (ADR 0015).

    python scripts/run_escala_test.py

Cada imagem do XCAD é reduzida a 300×300, a rede (treinada no DCA1) prediz nessa escala e o
mapa de probabilidade é ampliado de volta a 512×512. O fator é a razão de resolução entre
os conjuntos, fixado antes — não ajustado.

Compara, para cada rede, a inferência na escala nativa com a inferência na escala do DCA1,
na saída direta e com o pós-processamento completo (caminho → poda por semente), este
aplicado na escala 300×300, onde seus parâmetros foram escolhidos.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from skimage.transform import resize

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
ESCALA = 300  # lado da imagem do DCA1
REDES = [("U-Net fraca", "unet_fraca.pt", 8), ("U-Net treinada", "unet_dca1.pt", 16),
         ("U-Net forte", "unet_forte.pt", 24)]


def ampliar(m: np.ndarray, forma) -> np.ndarray:
    return resize(m.astype(np.float32), forma, order=1, preserve_range=True, anti_aliasing=False)


def main() -> int:
    ds = PairedDataset("xcad")
    linhas = []
    for nome, ck, base in REDES:
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        for i in ds.ids:
            s = ds[i]
            ref = reference_landmarks(s.mask)
            H, W = s.image.shape
            p_nat = seg.predict(s.image) * s.fov
            img_r = resize(s.image, (ESCALA, ESCALA), order=1, anti_aliasing=True,
                           preserve_range=True).astype(np.float32)
            fov_r = resize(s.fov.astype(np.float32), (ESCALA, ESCALA), order=0) > 0.5
            p_r = seg.predict(img_r) * fov_r
            p_up = ampliar(p_r, (H, W)) * s.fov

            b_r = p_r > 0.5
            final_r = seed_prune(recursive_path_refine(b_r, p_r, CAMINHO, valid=fov_r).mask, p_r, 0.95)
            b_nat = p_nat > 0.5
            final_nat = seed_prune(recursive_path_refine(b_nat, p_nat, CAMINHO, valid=s.fov).mask,
                                   p_nat, 0.95)
            saidas = {
                "nativa": b_nat,
                "escala DCA1": p_up > 0.5,
                "nativa + pos": final_nat,
                "escala DCA1 + pos": (ampliar(final_r, (H, W)) > 0.5) & s.fov,
            }
            for m, mask in saidas.items():
                linhas.append({"id": s.id, "rede": nome, "m": m, "px": int(mask.sum()),
                               **evaluate(mask, s.mask),
                               "pairs_reachable": evaluate_graph(mask, ref)["pairs_reachable"]})
        print(f"{nome}: ok", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "escala_xcad_test.csv"
    df.to_csv(out, index=False)

    for nome, _, _ in REDES:
        d = df[df.rede == nome]
        print(f"\n=== {nome} (XCAD, 126 imagens) ===")
        print(f"{'saída':<20}{'Dice':>8}{'clDice':>8}{'prec':>7}{'revoc':>7}{'T_sens':>8}{'alcance':>9}{'comp':>7}")
        for m in ("nativa", "escala DCA1", "nativa + pos", "escala DCA1 + pos"):
            r = d[d.m == m]
            print(f"{m:<20}{r.dice.mean():8.4f}{r.cldice.mean():8.4f}{r.precision.mean():7.3f}"
                  f"{r.recall.mean():7.3f}{r.cl_sensitivity.mean():8.3f}{r.pairs_reachable.mean():9.4f}"
                  f"{r.n_components.mean():7.1f}")
        for a, b in (("escala DCA1", "nativa"), ("escala DCA1 + pos", "nativa + pos")):
            x = d[d.m == a].set_index("id")
            y = d[d.m == b].set_index("id")
            dd = (x.dice - y.dice).dropna()
            gap_x = (x.cl_sensitivity - x.recall).mean()
            gap_y = (y.cl_sensitivity - y.recall).mean()
            print(f"  {a} - {b}: Dice {dd.mean():+.4f} (p={stats.wilcoxon(dd).pvalue:.1e})  "
                  f"revocação {(x.recall - y.recall).mean():+.3f}  "
                  f"distância T_sens−revocação {gap_y:.3f} → {gap_x:.3f}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
