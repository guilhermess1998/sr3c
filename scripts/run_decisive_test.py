"""Teste decisivo do ADR 0003, com o controle de dilatação obrigatório.

    python scripts/run_decisive_test.py --segmenter unet
    python scripts/run_decisive_test.py --segmenter frangi     # comparação

Pergunta: **a recursão de conectividade supera o controle de dilatação casada em
pixels quando o classificador é uma rede treinada, em vez de um filtro fixo?**

Com o Frangi a resposta foi não — dilatar era melhor e muito mais barato. A
hipótese é que um filtro fixo não pode propagar conectividade porque não tem
noção aprendida de vaso; uma rede talvez possa.

Cada configuração é comparada com **dois controles casados em número de pixels**:

  dilatação    dilatação morfológica do baseline até o mesmo total de pixels
  limiar baixo redução do limiar sobre o mesmo mapa até o mesmo total de pixels

Sem esses controles, qualquer ganho de conectividade é ambíguo: pode ser apenas
o efeito de segmentar mais. Este script existe para tornar impossível reportar o
ganho sem o controle ao lado.

Avaliado no split de TESTE (27 imagens), nunca visto no treino.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sr3c.connectivity.recursion import RecursionConfig, recursive_refine
from sr3c.data.dataset import PairedDataset
from sr3c.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
_C8 = ndimage.generate_binary_structure(2, 2)


def controle_dilatacao(base: np.ndarray, alvo_px: int, fov: np.ndarray) -> np.ndarray:
    """Dilata `base` até o número de pixels mais próximo de `alvo_px`."""
    melhor, melhor_d = base, abs(int(base.sum()) - alvo_px)
    m = base
    for _ in range(12):
        m = ndimage.binary_dilation(m, _C8) & fov
        d = abs(int(m.sum()) - alvo_px)
        if d < melhor_d:
            melhor, melhor_d = m, d
        if int(m.sum()) > alvo_px * 1.5:
            break
    return melhor


def controle_limiar(prob: np.ndarray, alvo_px: int, t0: float, fov: np.ndarray) -> np.ndarray:
    """Reduz o limiar até o número de pixels mais próximo de `alvo_px`."""
    melhor, melhor_d = (prob > t0) & fov, None
    melhor_d = abs(int(melhor.sum()) - alvo_px)
    for t in np.linspace(t0, 1e-4, 60):
        m = (prob > t) & fov
        d = abs(int(m.sum()) - alvo_px)
        if d < melhor_d:
            melhor, melhor_d = m, d
    return melhor


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--segmenter", default="unet", choices=["unet", "frangi"])
    ap.add_argument("--checkpoint", default="experiments/checkpoints/unet_dca1.pt")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--alphas", default="0.05,0.25,0.5")
    ap.add_argument("--max-iters", type=int, default=15)
    # "all" cobre o conjunto inteiro: a Tabela 6 caracteriza a limitação do R3C, e não
    # avalia o método proposto, de modo que não há por que restringi-la ao teste.
    ap.add_argument("--split", default="test",
                    choices=["test", "val", "train", "all"])
    args = ap.parse_args()

    ds = PairedDataset("dca1")
    with (ROOT / "configs" / "datasets" / "dca1_splits.yaml").open(encoding="utf-8") as fh:
        split = yaml.safe_load(fh)
    amostras = list(ds) if args.split == "all" else [ds[str(i)] for i in split[args.split]]

    if args.segmenter == "unet":
        from sr3c.segmenters.unet import UNetSegmenter

        seg = UNetSegmenter(ROOT / args.checkpoint)
        limiar = args.threshold if args.threshold is not None else 0.5
    else:
        from sr3c.segmenters.frangi import FrangiSegmenter

        seg = FrangiSegmenter()
        limiar = args.threshold if args.threshold is not None else 0.04

    print(f"{seg}\nsplit={args.split} ({len(amostras)} imagens)  limiar={limiar}\n")

    alphas = [float(a) for a in args.alphas.split(",")]
    linhas: list[dict] = []

    for s in amostras:
        def predict(img, _f=s.fov):
            return seg.predict(img) * _f

        prob = predict(s.image)
        base = prob > limiar
        linhas.append({"id": s.id, "metodo": "baseline", "alpha": 0.0, "px": int(base.sum()),
                       **evaluate(base, s.mask)})

        for a in alphas:
            cfg = RecursionConfig(
                alpha=a, threshold=limiar, max_iters=args.max_iters,
                use_skeleton=False, polarity=-1,
            )
            r = recursive_refine(s.image, predict, cfg, valid=s.fov)
            alvo = int(r.mask.sum())
            linhas.append({"id": s.id, "metodo": "recursao", "alpha": a, "px": alvo,
                           **evaluate(r.mask, s.mask)})

            d = controle_dilatacao(base, alvo, s.fov)
            linhas.append({"id": s.id, "metodo": "CTRL dilatacao", "alpha": a, "px": int(d.sum()),
                           **evaluate(d, s.mask)})

            t = controle_limiar(prob, alvo, limiar, s.fov)
            linhas.append({"id": s.id, "metodo": "CTRL limiar", "alpha": a, "px": int(t.sum()),
                           **evaluate(t, s.mask)})

    df = pd.DataFrame(linhas)
    cols = ["px", "dice", "cldice", "lcc_coverage", "precision", "recall", "n_components"]

    print(f"{'metodo':<18}{'alpha':>6}{'px':>8}{'Dice':>8}{'clDice':>8}"
          f"{'cobertura':>11}{'prec':>8}{'rec':>8}{'ncomp':>8}")
    print("-" * 82)
    base_row = df[df.metodo == "baseline"][cols].mean()
    print(f"{'baseline':<18}{'':>6}{base_row.px:8.0f}{base_row.dice:8.4f}"
          f"{base_row.cldice:8.4f}{base_row.lcc_coverage:11.4f}"
          f"{base_row.precision:8.4f}{base_row.recall:8.4f}{base_row.n_components:8.1f}")

    veredito: list[str] = []
    for a in alphas:
        print()
        sub = df[(df.alpha == a) & (df.metodo != "baseline")]
        for m in ("recursao", "CTRL dilatacao", "CTRL limiar"):
            r = sub[sub.metodo == m][cols].mean()
            print(f"{m:<18}{a:6.2f}{r.px:8.0f}{r.dice:8.4f}{r.cldice:8.4f}"
                  f"{r.lcc_coverage:11.4f}{r.precision:8.4f}{r.recall:8.4f}{r.n_components:8.1f}")
        rec = sub[sub.metodo == "recursao"][cols].mean()
        dil = sub[sub.metodo == "CTRL dilatacao"][cols].mean()
        ganhou = rec.lcc_coverage > dil.lcc_coverage and rec.dice > dil.dice
        veredito.append(
            f"  alpha={a:4.2f}: recursao {'SUPERA' if ganhou else 'NAO supera'} a dilatacao "
            f"(cobertura {rec.lcc_coverage:.4f} vs {dil.lcc_coverage:.4f}, "
            f"Dice {rec.dice:.4f} vs {dil.dice:.4f})"
        )

    print("\n" + "=" * 82)
    print("VEREDITO — a recursao propaga conectividade, ou so acrescenta pixels?")
    print("=" * 82)
    for v in veredito:
        print(v)

    out = ROOT / "results" / f"decisive_{args.segmenter}_{args.split}.csv"
    out.parent.mkdir(exist_ok=True)
    df.to_csv(out, index=False)
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
