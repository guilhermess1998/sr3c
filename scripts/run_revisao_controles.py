"""Caminho contra os controles pareados, com a dilatação de orçamento exato (ADR 0019).

    python scripts/run_revisao_controles.py --dataset dca1
    python scripts/run_revisao_controles.py --dataset xcad

E3 e E4 do ADR 0019. Para cada classificador e imagem do teste:

  baseline         máscara inicial (p > limiar)
  caminho          o método (ADR 0005), parâmetros da validação
  caminho reto     mesma aceitação, mas o trajeto é o mais curto em pixels (E4)
  CTRL dil exata   dilatação com exatamente o orçamento do caminho (E3)
  CTRL limiar      limiar pareado ao orçamento do caminho (o controle do H20)

Métricas de pixel (`evaluate`) e da tarefa de grafo (`evaluate_graph`) na mesma linha.
Substitui `paths_*_test.csv` como fonte da tab:leque e da tab:caminho-dca1 (A11).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import yaml
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.controls import dilatacao_exata, limiar_pareado  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
RETO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6, route="reta")
ORDEM = ["baseline", "caminho", "caminho reto", "CTRL dil exata", "CTRL limiar"]
MET = [("pairs_reachable", "alcance"), ("geo_rel_error_median", "err_comp"),
       ("geo_shortcut_frac", "atalhos"), ("lcc_coverage", "cobert"), ("dice", "Dice"),
       ("cldice", "clDice"), ("n_components", "comp")]


def carregar_modelos(com_frangi: bool = True):
    from sr3c.segmenters.frangi import FrangiSegmenter
    from sr3c.segmenters.unet import UNetSegmenter

    mods = [("Frangi", FrangiSegmenter(), 0.04)] if com_frangi else []
    for nome, ck, base in [("U-Net fraca", "unet_fraca.pt", 8),
                           ("U-Net treinada", "unet_dca1.pt", 16),
                           ("U-Net forte", "unet_forte.pt", 24)]:
        mods.append((nome, UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base), 0.5))
    return mods


def teste(df, a, b, col):
    x = df[df.m == a].set_index("id")[col]
    y = df[df.m == b].set_index("id")[col]
    d = (x - y).dropna()
    if d.empty or d.abs().sum() == 0:
        return f"{d.mean():+.4f}(n/d)"
    return f"{d.mean():+.4f}(p={stats.wilcoxon(d).pvalue:.2g})"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dca1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sem-frangi", action="store_true",
                    help="pula o Frangi: nele nenhum caminho pode ser aceito (custo > 0,96)")
    args = ap.parse_args()

    ds = PairedDataset(args.dataset)
    split_file = ROOT / "configs" / "datasets" / f"{args.dataset}_splits.yaml"
    if split_file.exists():
        with split_file.open(encoding="utf-8") as fh:
            ids = [str(i) for i in yaml.safe_load(fh)["test"]]
    else:
        ids = list(ds.ids)
    if args.limit:
        ids = ids[: args.limit]

    modelos = carregar_modelos(not args.sem_frangi)
    print(f"{args.dataset}/test: {len(ids)} imagens | {[m[0] for m in modelos]}", flush=True)
    todos = []
    for nome, seg, limiar in modelos:
        t0 = time.time()
        linhas = []
        for i in ids:
            s = ds[i]
            ref = reference_landmarks(s.mask)
            prob = seg.predict(s.image) * s.fov
            base = prob > limiar
            rc = recursive_path_refine(base, prob, CAMINHO, valid=s.fov)
            rr = recursive_path_refine(base, prob, RETO, valid=s.fov)
            px = int(rc.mask.sum())
            saidas = [("baseline", base, 0), ("caminho", rc.mask, rc.n_aceitos),
                      ("caminho reto", rr.mask, rr.n_aceitos),
                      ("CTRL dil exata", dilatacao_exata(base, px, prob, s.fov), 0),
                      ("CTRL limiar", limiar_pareado(prob, px, limiar, s.fov), 0)]
            for m_nome, m, ac in saidas:
                linhas.append({"id": s.id, "classificador": nome, "m": m_nome,
                               "px": int(m.sum()), "aceitos": ac,
                               **evaluate(m, s.mask), **evaluate_graph(m, ref)})
        df = pd.DataFrame(linhas)
        todos.append(df)
        print(f"=== {nome} ({time.time() - t0:.0f}s)")
        print(f"{'método':<16}{'px':>7}" + "".join(f"{r:>9}" for _, r in MET))
        for m in ORDEM:
            d = df[df.m == m]
            print(f"{m:<16}{d.px.mean():7.0f}" + "".join(
                f"{d[c].mean():9.1f}" if c == "n_components" else f"{d[c].mean():9.4f}"
                for c, _ in MET))
        for b in ("CTRL dil exata", "CTRL limiar", "caminho reto"):
            print(f"  caminho - {b}: alcance {teste(df, 'caminho', b, 'pairs_reachable')}"
                  f"  err_comp {teste(df, 'caminho', b, 'geo_rel_error_median')}"
                  f"  cobert {teste(df, 'caminho', b, 'lcc_coverage')}"
                  f"  Dice {teste(df, 'caminho', b, 'dice')}")
        print(flush=True)

    out = Path(args.out) if args.out else ROOT / "results" / f"revisao_controles_{args.dataset}_test.csv"
    pd.concat(todos).to_csv(out, index=False)
    print(f"salvo: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
