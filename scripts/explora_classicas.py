"""Exploração, na VALIDAÇÃO, de refinamentos que possam melhorar as métricas clássicas.

    python scripts/explora_classicas.py

## Motivação

O método por caminho melhora conectividade e a tarefa de grafo, mas deixa Dice e clDice
estatisticamente inalterados: acrescenta poucos pixels (4,6%) e não remove nenhum. O Dice
é limitado por duas coisas que ele não ataca:

- ruído que permanece na máscara — a maior parte das componentes preditas não toca vaso;
- vaso fino perdido abaixo do limiar ao longo do ramo, e não apenas nos vãos.

## Candidatos, todos baseados em conectividade

- **histerese (lo, hi)**: um pixel com p > lo só entra se estiver conectado, em
  8-vizinhança, a um pixel com p > hi. É crescimento de região sobre o mapa de
  probabilidade — a propagação **sequencial** do ELEMENT, que o R3C trocou por
  reavaliação paralela. Recupera vaso sub-limiar conectado e elimina manchas sem
  semente forte.
- **poda s**: remove componentes com menos de `s` pixels. É o pós-processamento clássico
  e serve de **controle**: a histerese precisa superá-lo para que o ganho seja atribuído
  à conectividade e não apenas à remoção de manchas.
- **caminho**: o método do ADR 0005, sobre a máscara de partida de cada linha.

## O controle que decide

Mudar o limiar muda o Dice. Se 0,5 não for o limiar de melhor Dice para uma rede, qualquer
método que desloque o número de pixels pode parecer ganhar. Por isso o termo de
comparação é o **melhor limiar único escolhido nesta mesma validação**, por rede — o
controle mais forte que um limiar consegue oferecer.

Nada aqui toca o teste. As configurações promissoras serão congeladas e avaliadas depois.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.metrics import cl_precision_sensitivity, dice, largest_component_coverage  # noqa: E402
from sr3c.metrics import n_components, precision_recall  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

_K8 = np.ones((3, 3), dtype=int)
CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
REDES = [("U-Net fraca", "unet_fraca.pt", 8), ("U-Net treinada", "unet_dca1.pt", 16),
         ("U-Net forte", "unet_forte.pt", 24)]


def histerese(prob: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Componentes de `prob > lo` que contêm ao menos um pixel com `prob > hi`.

    Implementada aqui, e não com `skimage.filters.apply_hysteresis_threshold`, porque
    aquela rotula em 4-vizinhança: um vaso diagonal de 1 px seria partido em pixels
    soltos e cada um precisaria da sua própria semente.
    """
    baixo = prob > lo
    lab, n = ndimage.label(baixo, structure=_K8)
    if n == 0:
        return baixo
    tem_semente = np.zeros(n + 1, dtype=bool)
    tem_semente[np.unique(lab[prob > hi])] = True
    tem_semente[0] = False
    return tem_semente[lab]


def poda(mask: np.ndarray, s: int) -> np.ndarray:
    lab, n = ndimage.label(mask, structure=_K8)
    if n == 0:
        return mask
    tam = np.bincount(lab.ravel())
    manter = tam >= s
    manter[0] = False
    return manter[lab]


def medir(m: np.ndarray, gt: np.ndarray) -> dict:
    p, r = precision_recall(m, gt)
    tp, ts = cl_precision_sensitivity(m, gt)
    return {"dice": dice(m, gt), "cldice": 2 * tp * ts / (tp + ts) if tp + ts else 0.0,
            "precisao": p, "revocacao": r, "cobertura": largest_component_coverage(m, gt),
            "componentes": n_components(m), "px": int(m.sum())}


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    amostras = [ds[i] for i in ids]

    linhas = []
    for nome, ck, base in REDES:
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        probs = [seg.predict(s.image) * s.fov for s in amostras]

        configs: dict[str, list[np.ndarray]] = {}
        for t in np.round(np.arange(0.20, 0.851, 0.05), 2):
            configs[f"limiar {t:.2f}"] = [p > t for p in probs]
        for s in (10, 20, 30, 50, 80):
            configs[f"poda {s}"] = [poda(p > 0.5, s) for p in probs]
        for lo in (0.2, 0.3, 0.4, 0.5):
            for hi in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                if hi > lo or (lo == 0.5 and hi == 0.5):
                    configs[f"histerese {lo:.2f}/{hi:.2f}"] = [histerese(p, lo, hi) for p in probs]
        configs["caminho"] = [recursive_path_refine(p > 0.5, p, CAMINHO, valid=s.fov).mask
                              for p, s in zip(probs, amostras)]
        for s in (20, 50):
            configs[f"caminho + poda {s}"] = [poda(m, s) for m in configs["caminho"]]

        for cfg, mascaras in configs.items():
            ms = pd.DataFrame([medir(m, s.mask) for m, s in zip(mascaras, amostras)])
            linhas.append({"rede": nome, "config": cfg, **ms.mean().to_dict()})
        print(f"{nome}: {len(configs)} configurações avaliadas", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "explora_classicas_dca1_val.csv"
    df.to_csv(out, index=False)

    for nome, _, _ in REDES:
        d = df[df.rede == nome].copy()
        lim = d[d.config.str.startswith("limiar")]
        melhor = lim.loc[lim.dice.idxmax()]
        base05 = d[d.config == "limiar 0.50"].iloc[0]
        print(f"\n=== {nome} (validação, {len(ids)} imagens) ===")
        print(f"limiar 0.50: Dice {base05.dice:.4f}  |  melhor limiar único: {melhor.config} "
              f"Dice {melhor.dice:.4f}")
        d["vs_melhor_limiar"] = d.dice - melhor.dice
        top = d.sort_values("dice", ascending=False).head(12)
        print(f"{'config':<22}{'Dice':>8}{'Δ vs melhor':>12}{'clDice':>8}{'prec':>7}{'revoc':>7}"
              f"{'cobert':>8}{'comp':>6}{'px':>7}")
        for _, r in top.iterrows():
            print(f"{r.config:<22}{r.dice:8.4f}{r.vs_melhor_limiar:+12.4f}{r.cldice:8.4f}"
                  f"{r.precisao:7.3f}{r.revocacao:7.3f}{r.cobertura:8.4f}{r.componentes:6.1f}{r.px:7.0f}")
        for ref in ("poda 20", "caminho", "caminho + poda 20"):
            r = d[d.config == ref].iloc[0]
            print(f"  ref {ref:<18}{r.dice:8.4f}{r.vs_melhor_limiar:+12.4f}{r.cldice:8.4f}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
