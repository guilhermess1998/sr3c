"""Teste confirmatório do ADR 0008: caminho → poda por semente, nas métricas clássicas.

    python scripts/run_classicas_test.py                   # DCA1, teste
    python scripts/run_classicas_test.py --dataset xcad    # XCAD inteiro, teste externo

Configuração congelada na validação (ADR 0008) e controles com parâmetros lidos de
`results/explora_classicas_dca1_val.csv` — nada é escolhido aqui.

  baseline            limiar 0,50
  CTRL limiar ótimo   melhor limiar único da validação, por rede
  CTRL poda tamanho   melhor poda por tamanho da validação, por rede
  caminho             ADR 0005
  semente             poda por semente 0,95 sem o caminho (ablação)
  caminho+semente     o candidato: caminho e depois poda por semente 0,95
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

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune, size_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
SEMENTE = 0.95
REDES = [("U-Net fraca", "unet_fraca.pt", 8), ("U-Net treinada", "unet_dca1.pt", 16),
         ("U-Net forte", "unet_forte.pt", 24)]
METODOS = ["baseline", "CTRL limiar otimo", "CTRL poda tamanho", "caminho", "semente",
           "caminho+semente"]
PRINCIPAIS = [("dice", "Dice"), ("cldice", "clDice"), ("precision", "prec"),
              ("recall", "revoc"), ("pairs_reachable", "alcance")]


def controles_da_validacao() -> dict[str, tuple[float, int]]:
    """Melhor limiar e melhor poda por tamanho de cada rede, como escolhidos na validação."""
    v = pd.read_csv(ROOT / "results" / "explora_classicas_dca1_val.csv")
    out = {}
    for rede, g in v.groupby("rede"):
        lim = g[g.config.str.startswith("limiar")]
        pod = g[g.config.str.startswith("poda")]
        t = float(lim.loc[lim.dice.idxmax(), "config"].split()[1])
        s = int(pod.loc[pod.dice.idxmax(), "config"].split()[1])
        out[rede] = (t, s)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dca1")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pre-poda", type=int, default=None,
                    help="acrescenta poda por tamanho antes do caminho (ADR 0008, 2ª rodada)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    metodos = METODOS + (["poda+caminho+semente"] if args.pre_poda else [])

    ds = PairedDataset(args.dataset)
    split_file = ROOT / "configs" / "datasets" / f"{args.dataset}_splits.yaml"
    if split_file.exists():
        with split_file.open(encoding="utf-8") as fh:
            ids = [str(i) for i in yaml.safe_load(fh)["test"]]
    else:
        ids = list(ds.ids)
    if args.limit:
        ids = ids[: args.limit]

    ctrl = controles_da_validacao()
    print(f"{args.dataset}/test: {len(ids)} imagens")
    for rede, (t, s) in ctrl.items():
        print(f"  {rede}: limiar ótimo {t:.2f}, poda ótima >= {s} px (da validação)")
    print(flush=True)

    todos = []
    for nome, ck, base in REDES:
        t0 = time.time()
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        t_otimo, s_otimo = ctrl[nome]
        linhas = []
        for i in ids:
            s = ds[i]
            ref = reference_landmarks(s.mask)
            prob = seg.predict(s.image) * s.fov
            b = prob > 0.5
            cam = recursive_path_refine(b, prob, CAMINHO, valid=s.fov).mask
            saidas = {
                "baseline": b,
                "CTRL limiar otimo": prob > t_otimo,
                "CTRL poda tamanho": size_prune(b, s_otimo),
                "caminho": cam,
                "semente": seed_prune(b, prob, SEMENTE),
                "caminho+semente": seed_prune(cam, prob, SEMENTE),
            }
            if args.pre_poda:
                pre = recursive_path_refine(size_prune(b, args.pre_poda), prob, CAMINHO,
                                            valid=s.fov).mask
                saidas["poda+caminho+semente"] = seed_prune(pre, prob, SEMENTE)
            for m, mask in saidas.items():
                g = evaluate_graph(mask, ref)
                linhas.append({"id": s.id, "m": m, "px": int(mask.sum()),
                               **evaluate(mask, s.mask),
                               "pairs_reachable": g["pairs_reachable"],
                               "geo_rel_error_median": g["geo_rel_error_median"],
                               "bifurcation_error": g["bifurcation_error"]})
        df = pd.DataFrame(linhas)
        df["classificador"] = nome
        todos.append(df)

        print(f"=== {nome} ===   ({time.time() - t0:.0f}s)")
        print(f"{'metodo':<20}" + "".join(f"{r:>9}" for _, r in PRINCIPAIS) + f"{'comp':>7}")
        for m in metodos:
            d = df[df.m == m]
            print(f"{m:<20}" + "".join(f"{d[c].mean():9.4f}" for c, _ in PRINCIPAIS)
                  + f"{d.n_components.mean():7.1f}")
        nome_alvo = "poda+caminho+semente" if args.pre_poda else "caminho+semente"
        alvo = df[df.m == nome_alvo].set_index("id")
        rivais = ["CTRL limiar otimo", "CTRL poda tamanho", "caminho", "baseline"]
        if args.pre_poda:
            rivais.insert(0, "caminho+semente")
        for c in rivais:
            ref_ = df[df.m == c].set_index("id")
            partes = []
            for col, rot in PRINCIPAIS:
                d = (alvo[col] - ref_[col]).dropna()
                if d.abs().sum() == 0:
                    partes.append(f"{rot} +0.0000")
                    continue
                p = stats.wilcoxon(d).pvalue
                partes.append(f"{rot} {d.mean():+.4f}(p={p:.4f}{'*' if p < 0.05 else ''})")
            print(f"  {nome_alvo} - {c}:  " + "  ".join(partes))
        print(flush=True)

    out = Path(args.out) if args.out else ROOT / "results" / f"classicas_{args.dataset}_test.csv"
    pd.concat(todos).to_csv(out, index=False)
    print(f"salvo: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
