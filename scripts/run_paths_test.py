"""Avalia a conectividade por caminho contra R3C e o controle de dilatação.

    python scripts/run_paths_test.py
    python scripts/run_paths_test.py --sweep     # sensibilidade dos parâmetros

Produz a tabela central da dissertação: para cada classificador do leque, o ganho
da ligação por caminho, sempre ao lado do controle de dilatação casado em pixels.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage, stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine
from sr3c.connectivity.recursion import RecursionConfig, recursive_refine
from sr3c.data.dataset import PairedDataset
from sr3c.metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
_C8 = ndimage.generate_binary_structure(2, 2)
C = ["dice", "cldice", "lcc_coverage", "precision", "recall", "n_components"]


def dil_match(base: np.ndarray, alvo: int, fov: np.ndarray) -> np.ndarray:
    melhor, dmin, m = base, abs(int(base.sum()) - alvo), base
    for _ in range(15):
        m = ndimage.binary_dilation(m, _C8) & fov
        d = abs(int(m.sum()) - alvo)
        if d < dmin:
            melhor, dmin = m, d
        if m.sum() > alvo * 1.6:
            break
    return melhor


def carregar_modelos():
    from sr3c.segmenters.frangi import FrangiSegmenter
    from sr3c.segmenters.unet import UNetSegmenter

    mods = [("Frangi", FrangiSegmenter(), 0.04)]
    for nome, ck, base in [
        ("U-Net fraca", "unet_fraca.pt", 8),
        ("U-Net treinada", "unet_dca1.pt", 16),
        ("U-Net forte", "unet_forte.pt", 24),
    ]:
        p = ROOT / "experiments" / "checkpoints" / ck
        if p.exists():
            mods.append((nome, UNetSegmenter(p, base=base), 0.5))
    return mods


def avaliar(seg, limiar, amostras, cfg: LinkConfig, com_r3c: bool = True):
    """`amostras` pode ser uma lista ou um iterável que carrega sob demanda.

    Em 512×512 (XCAD) materializar as 126 amostras custa ~200 MB só de arrays, e o
    Frangi multiescala aloca vários temporários por sigma. Com treino rodando em
    paralelo isso estourou a RAM — daí a avaliação aceitar iterável preguiçoso.
    """
    linhas = []
    for s in amostras:
        def pr(im, _f=s.fov):
            return seg.predict(im) * _f

        prob = pr(s.image)
        base = prob > limiar
        linhas.append({"id": s.id, "m": "baseline", "px": int(base.sum()),
                       **evaluate(base, s.mask)})

        r = recursive_path_refine(base, prob, cfg, valid=s.fov)
        linhas.append({"id": s.id, "m": "caminho", "px": int(r.mask.sum()),
                       "aceitos": r.n_aceitos, **evaluate(r.mask, s.mask)})

        d = dil_match(base, int(r.mask.sum()), s.fov)
        linhas.append({"id": s.id, "m": "CTRL dilatacao", "px": int(d.sum()),
                       **evaluate(d, s.mask)})

        if com_r3c:
            g = recursive_refine(
                s.image, pr,
                RecursionConfig(alpha=0.005, threshold=limiar, max_iters=15,
                                use_skeleton=False, polarity=-1),
                valid=s.fov,
            ).mask
            linhas.append({"id": s.id, "m": "R3C global", "px": int(g.sum()),
                           **evaluate(g, s.mask)})
    return pd.DataFrame(linhas)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dca1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-gap", type=int, default=25)
    ap.add_argument("--max-cost", type=float, default=0.75)
    ap.add_argument("--min-dir", type=float, default=0.3)
    ap.add_argument("--sweep", action="store_true", help="varredura de sensibilidade")
    args = ap.parse_args()

    ds = PairedDataset(args.dataset)
    split_file = ROOT / "configs" / "datasets" / f"{args.dataset}_splits.yaml"
    if split_file.exists():
        with split_file.open(encoding="utf-8") as fh:
            sp = yaml.safe_load(fh)
        ids_teste = [str(i) for i in sp[args.split]]
        ids_val = [str(i) for i in sp["val"]]
    else:
        # Sem arquivo de split: usa o dataset inteiro como teste. É o caso do XCAD,
        # cujas 126 anotadas são, por protocolo, o conjunto de teste — treinar nelas
        # exigiria a decisão do ADR 0002, ainda em aberto.
        ids_teste = ids_val = list(ds.ids)
        print(f"(sem arquivo de split; usando as {len(ids_teste)} imagens como teste)")

    def amostras_de(ids):
        """Gerador: carrega uma amostra por vez, sem materializar o dataset."""
        for i in ids:
            yield ds[str(i)]

    amostras = lambda: amostras_de(ids_teste)
    n_amostras = len(ids_teste)
    modelos = carregar_modelos()
    print(f"{args.dataset}/{args.split}: {n_amostras} imagens  |  "
          f"{len(modelos)} classificadores\n")

    if args.sweep:
        from sr3c.segmenters.unet import UNetSegmenter

        # A varredura roda no split de VALIDAÇÃO, nunca no de teste. Escolher
        # hiperparâmetro olhando o teste é ajuste-oráculo e invalidaria a tabela
        # final — mesmo cuidado que o ADR 0002 exige para os splits.
        seg = UNetSegmenter(ROOT / "experiments/checkpoints/unet_fraca.pt", base=8)
        print(f"Sensibilidade na VALIDAÇÃO ({len(ids_val)} imagens), U-Net fraca.")
        print("Dice mostrado junto: cobertura sozinha não revela onde o método "
              "começa a inventar vaso.\n")
        print(f"{'max_cost':>9}{'min_dir':>9}{'cobert':>9}{'d_ctrl':>9}{'p_cob':>8}"
              f"{'Dice':>9}{'d_Dice':>9}{'prec':>8}{'px+':>7}{'aceit':>7}")
        print("-" * 84)
        # A varredura alimenta uma tabela da dissertação, então precisa deixar
        # arquivo: imprimir e não gravar foi o que tornou aquela tabela irrastreável.
        linhas_sweep: list[dict] = []
        for mc in (0.50, 0.65, 0.75, 0.85, 0.92, 0.97):
            for md in (0.0, 0.3, 0.6):
                cfg = LinkConfig(max_gap=args.max_gap, max_mean_cost=mc, min_direction=md)
                df = avaliar(seg, 0.5, amostras_de(ids_val), cfg, com_r3c=False)
                cam = df[df.m == "caminho"].set_index("id")
                ctl = df[df.m == "CTRL dilatacao"].set_index("id")
                bas = df[df.m == "baseline"].set_index("id")
                dcob = (cam.lcc_coverage - ctl.lcc_coverage).dropna()
                ddice = (cam.dice - ctl.dice).dropna()
                p = stats.wilcoxon(dcob).pvalue if dcob.abs().sum() > 0 else 1.0
                linhas_sweep.append({
                    "max_cost": mc, "min_dir": md, "n_val": len(cam),
                    "cobertura": cam.lcc_coverage.mean(), "d_ctrl": dcob.mean(),
                    "p_cobertura": p, "dice": cam.dice.mean(), "d_dice": ddice.mean(),
                    "precisao": cam.precision.mean(),
                    "px_acrescidos_pct": 100 * (cam.px.mean() / bas.px.mean() - 1),
                    "aceitos": cam.aceitos.mean(),
                })
                r = linhas_sweep[-1]
                print(f"{mc:9.2f}{md:9.2f}{r['cobertura']:9.4f}{r['d_ctrl']:+9.4f}"
                      f"{p:8.4f}{r['dice']:9.4f}{r['d_dice']:+9.4f}"
                      f"{r['precisao']:8.4f}"
                      f"{r['px_acrescidos_pct']:6.1f}%{r['aceitos']:7.1f}")

        out = ROOT / "results" / f"sweep_criterios_{args.dataset}_val.csv"
        out.parent.mkdir(exist_ok=True)
        pd.DataFrame(linhas_sweep).to_csv(out, index=False)
        print(f"\nsalvo: {out.relative_to(ROOT)}")
        return 0

    cfg = LinkConfig(max_gap=args.max_gap, max_mean_cost=args.max_cost,
                     min_direction=args.min_dir)
    print(f"{cfg}\n")

    todos = []
    for nome, seg, limiar in modelos:
        df = avaliar(seg, limiar, amostras(), cfg)
        df["classificador"] = nome
        todos.append(df)

        b = df[df.m == "baseline"].set_index("id")
        cam = df[df.m == "caminho"].set_index("id")
        ctl = df[df.m == "CTRL dilatacao"].set_index("id")

        print(f"=== {nome} ===")
        print(f"{'metodo':<16}{'px':>7}{'Dice':>8}{'clDice':>8}{'cobert':>8}"
              f"{'prec':>8}{'ncomp':>7}")
        for m in ("baseline", "R3C global", "caminho", "CTRL dilatacao"):
            d = df[df.m == m].set_index("id")
            if d.empty:
                continue
            r = d[C].mean()
            print(f"{m:<16}{d.px.mean():7.0f}{r.dice:8.4f}{r.cldice:8.4f}"
                  f"{r.lcc_coverage:8.4f}{r.precision:8.4f}{r.n_components:7.1f}")

        partes = []
        for met in ("dice", "cldice", "lcc_coverage", "n_components"):
            delta = (cam[met] - ctl[met]).dropna()
            p = stats.wilcoxon(delta).pvalue if delta.abs().sum() > 0 else 1.0
            partes.append(f"{met} {delta.mean():+.4f}(p={p:.3f}{'*' if p < 0.05 else ''})")
        print("caminho - dilatacao:  " + "  ".join(partes))
        print(f"caminhos aceitos/imagem: {cam.aceitos.mean():.1f}\n")

    out = ROOT / "results" / f"paths_{args.dataset}_{args.split}.csv"
    pd.concat(todos).to_csv(out, index=False)
    print(f"salvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
