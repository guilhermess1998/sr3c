"""Dilatação de orçamento exato na recursão do R3C e nos modelos externos (ADR 0020, E8).

    python scripts/run_revisao_r3c_externos.py --parte externos
    python scripts/run_revisao_r3c_externos.py --parte r3c --dataset dca1
    python scripts/run_revisao_r3c_externos.py --parte r3c --dataset xcad

Parte `externos`: FR-UNet (DCA1, imagens 101–134) e DeepSA (XCAD, 126) — máscara inicial,
caminho, dilatação exata e limiar pareados ao orçamento do caminho. Saída:
`results/revisao_externos_test.csv`.

Parte `r3c`: U-Nets fraca, intermediária e forte — máscara inicial, recursão do R3C (mesma
configuração de `run_graph_test.py --r3c`), dilatação exata e limiar pareados ao orçamento
da recursão. Saída: `results/revisao_r3c_{dataset}_test.csv`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.controls import dilatacao_exata, limiar_pareado  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.recursion import RecursionConfig, recursive_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
MET = [("pairs_reachable", "alcance"), ("lcc_coverage", "cobert"), ("dice", "Dice"),
       ("cldice", "clDice"), ("n_components", "comp")]


def ids_teste(ds_nome: str, ds) -> list[str]:
    split = ROOT / "configs" / "datasets" / f"{ds_nome}_splits.yaml"
    if split.exists():
        with split.open(encoding="utf-8") as fh:
            return [str(i) for i in yaml.safe_load(fh)["test"]]
    return list(ds.ids)


def linha(s, ref, grupo, m_nome, m):
    return {"id": s.id, "classificador": grupo, "m": m_nome, "px": int(m.sum()),
            **evaluate(m, s.mask), **evaluate_graph(m, ref)}


def resumo(df: pd.DataFrame, metodo: str, ordem: list[str]) -> None:
    for g, d in df.groupby("classificador", sort=False):
        print(f"=== {g}")
        print(f"{'método':<16}{'px':>8}" + "".join(f"{r:>9}" for _, r in MET))
        for m in ordem:
            x = d[d.m == m]
            print(f"{m:<16}{x.px.mean():8.0f}" + "".join(
                f"{x[c].mean():9.1f}" if c == "n_components" else f"{x[c].mean():9.4f}"
                for c, _ in MET))
        for b in ("CTRL dil exata", "CTRL limiar", "baseline"):
            a = d[d.m == metodo].set_index("id")["pairs_reachable"]
            c = d[d.m == b].set_index("id")["pairs_reachable"]
            dd = (a - c).dropna()
            p = stats.wilcoxon(dd).pvalue if dd.abs().sum() > 0 else 1.0
            print(f"  {metodo} − {b}: alcance {dd.mean():+.4f} (p={p:.2g})")
        print(flush=True)


def parte_externos() -> None:
    from sr3c.segmenters.externos import DeepSASegmenter, FRUNetSegmenter

    todos = []
    for modelo, ds_nome in [("FR-UNet", "dca1"), ("DeepSA", "xcad")]:
        ds = PairedDataset(ds_nome)
        if modelo == "FR-UNet":
            ids = [str(i) for i in range(101, 135)]
            pilha = np.stack([ds[i].image for i in ids])
            seg = FRUNetSegmenter(pilha.mean(), pilha.std(ddof=1))
        else:
            ids = list(ds.ids)
            seg = DeepSASegmenter()
        t0 = time.time()
        for i in ids:
            s = ds[i]
            ref = reference_landmarks(s.mask)
            prob = seg.predict(s.image) * s.fov
            base = prob > 0.5
            cam = recursive_path_refine(base, prob, CAMINHO, valid=s.fov).mask
            px = int(cam.sum())
            for m_nome, m in [("baseline", base), ("caminho", cam),
                              ("CTRL dil exata", dilatacao_exata(base, px, prob, s.fov)),
                              ("CTRL limiar", limiar_pareado(prob, px, 0.5, s.fov))]:
                todos.append(linha(s, ref, f"{modelo} {ds_nome}", m_nome, m))
        print(f"{modelo} {ds_nome}: {len(ids)} imagens ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(todos)
    out = ROOT / "results" / "revisao_externos_test.csv"
    df.to_csv(out, index=False)
    resumo(df, "caminho", ["baseline", "caminho", "CTRL dil exata", "CTRL limiar"])
    print(f"salvo: {out}")


def parte_r3c(ds_nome: str) -> None:
    from sr3c.segmenters.unet import UNetSegmenter

    ds = PairedDataset(ds_nome)
    ids = ids_teste(ds_nome, ds)
    todos = []
    for nome, ck, base_ch in [("U-Net fraca", "unet_fraca.pt", 8),
                              ("U-Net treinada", "unet_dca1.pt", 16),
                              ("U-Net forte", "unet_forte.pt", 24)]:
        seg = UNetSegmenter(ROOT / "experiments" / "checkpoints" / ck, base=base_ch)
        t0 = time.time()
        for i in ids:
            s = ds[i]
            ref = reference_landmarks(s.mask)

            def pr(im, _f=s.fov, _seg=seg):
                return _seg.predict(im) * _f

            prob = pr(s.image)
            base = prob > 0.5
            g = recursive_refine(
                s.image, pr,
                RecursionConfig(alpha=0.005, threshold=0.5, max_iters=15,
                                use_skeleton=False, polarity=-1),
                valid=s.fov,
            ).mask
            px = int(g.sum())
            for m_nome, m in [("baseline", base), ("R3C global", g),
                              ("CTRL dil exata", dilatacao_exata(base, px, prob, s.fov)),
                              ("CTRL limiar", limiar_pareado(prob, px, 0.5, s.fov))]:
                todos.append(linha(s, ref, nome, m_nome, m))
        print(f"{nome}: {len(ids)} imagens ({time.time() - t0:.0f}s)", flush=True)
    df = pd.DataFrame(todos)
    out = ROOT / "results" / f"revisao_r3c_{ds_nome}_test.csv"
    df.to_csv(out, index=False)
    resumo(df, "R3C global", ["baseline", "R3C global", "CTRL dil exata", "CTRL limiar"])
    print(f"salvo: {out}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parte", choices=["externos", "r3c"], required=True)
    ap.add_argument("--dataset", default="dca1")
    args = ap.parse_args()
    if args.parte == "externos":
        parte_externos()
    else:
        parte_r3c(args.dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
