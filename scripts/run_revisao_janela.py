"""Varredura do tamanho da janela, com os critérios de aceitação, na validação (ADR 0019, E5).

    python scripts/run_revisao_janela.py

Grade: janela {15, 25, 35} x custo máximo {0,75; 0,85; 0,92} x direção mínima
{0,3; 0,6; 0,8}, na validação do DCA1 (19 imagens) com a U-Net fraca, como a
tab:sensibilidade. Regra da Seção de parâmetros: o maior ganho de cobertura com perda de
Dice menor que 0,002 contra a máscara inicial.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.metrics import dice, largest_component_coverage, n_components  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    seg = UNetSegmenter(ROOT / "experiments/checkpoints/unet_fraca.pt", base=8)
    amostras = []
    for i in ids:
        s = ds[i]
        p = seg.predict(s.image) * s.fov
        amostras.append((s, p, p > 0.5))
    base_cob = sum(largest_component_coverage(b, s.mask) for s, _, b in amostras) / len(amostras)
    base_dice = sum(dice(b, s.mask) for s, _, b in amostras) / len(amostras)
    print(f"validação: {len(ids)} imagens | máscara inicial: cobertura {base_cob:.4f} "
          f"Dice {base_dice:.4f}", flush=True)

    linhas = []
    for jan in (15, 25, 35):
        for mc in (0.75, 0.85, 0.92):
            for md in (0.3, 0.6, 0.8):
                t0 = time.time()
                cfg = LinkConfig(max_gap=jan, max_mean_cost=mc, min_direction=md)
                cob, dc, comp, ac, px = [], [], [], [], []
                for s, p, b in amostras:
                    r = recursive_path_refine(b, p, cfg, valid=s.fov)
                    cob.append(largest_component_coverage(r.mask, s.mask))
                    dc.append(dice(r.mask, s.mask))
                    comp.append(n_components(r.mask))
                    ac.append(r.n_aceitos)
                    px.append(r.mask.sum() / max(1, b.sum()) - 1)
                n = len(amostras)
                linhas.append({"janela": jan, "max_cost": mc, "min_dir": md,
                               "cobertura": sum(cob) / n, "ganho": sum(cob) / n - base_cob,
                               "dice": sum(dc) / n, "d_dice": sum(dc) / n - base_dice,
                               "componentes": sum(comp) / n, "aceitos": sum(ac) / n,
                               "px_acrescidos_pct": 100 * sum(px) / n})
                r_ = linhas[-1]
                print(f"janela {jan:2d} custo {mc:.2f} dir {md:.1f}: ganho {r_['ganho']:+.4f} "
                      f"dDice {r_['d_dice']:+.4f} comp {r_['componentes']:.1f} "
                      f"px+ {r_['px_acrescidos_pct']:.1f}% ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "revisao_janela_dca1_val.csv"
    df.to_csv(out, index=False)
    ok = df[df.d_dice > -0.002]
    esc = ok.loc[ok.ganho.idxmax()]
    print(f"\nregra (maior ganho com perda de Dice < 0,002): janela {int(esc.janela)}, "
          f"custo {esc.max_cost}, direção {esc.min_dir} -> ganho {esc.ganho:+.4f}, "
          f"dDice {esc.d_dice:+.4f}")
    print(f"salvo: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
