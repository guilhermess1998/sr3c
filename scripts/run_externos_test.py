"""Teste do ADR 0016: o refinamento sobre modelos públicos de estado da arte.

    python scripts/run_externos_test.py --modelo frunet --dataset dca1   # ids 101–134
    python scripts/run_externos_test.py --modelo deepsa --dataset xcad   # 126 imagens
    python scripts/run_externos_test.py --modelo deepsa --dataset dca1   # 134, secundário

Configuração congelada no ADR 0005/0008 e controles pareados do ADR 0006 — nada é escolhido
aqui. O FR-UNet é avaliado na partição dele (treino 1–100, teste 101–134).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_graph_test import dil_match, lim_match  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import hysteresis, seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.externos import DeepSASegmenter, FRUNetSegmenter  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
SEMENTE = 0.95
METODOS = ["baseline", "DTI", "semente", "caminho", "caminho+semente",
           "CTRL limiar", "CTRL dilatacao"]
PRINCIPAIS = [("dice", "Dice"), ("cldice", "clDice"), ("precision", "prec"),
              ("recall", "revoc"), ("pairs_reachable", "alcance")]
HIPOTESES = [("H20", "caminho", "CTRL limiar", "pairs_reachable"),
             ("H20", "caminho", "CTRL dilatacao", "pairs_reachable"),
             ("H21", "caminho+semente", "baseline", "dice"),
             ("H21", "caminho+semente", "baseline", "cldice"),
             ("H22", "caminho+semente", "DTI", "pairs_reachable")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", choices=["frunet", "deepsa"], required=True)
    ap.add_argument("--dataset", choices=["dca1", "xcad"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    ds = PairedDataset(args.dataset)
    if args.modelo == "frunet":
        if args.dataset != "dca1":
            raise SystemExit("o checkpoint do FR-UNet usado aqui é o do DCA1")
        ids = [str(i) for i in range(101, 135)]
        pilha = np.stack([ds[i].image for i in ids])
        seg = FRUNetSegmenter(pilha.mean(), pilha.std(ddof=1))
    else:
        ids = list(ds.ids)
        seg = DeepSASegmenter()
    if args.limit:
        ids = ids[: args.limit]

    nome = f"{args.modelo}_{args.dataset}"
    print(f"{nome}: {len(ids)} imagens", flush=True)
    t0 = time.time()
    linhas = []
    for i in ids:
        s = ds[i]
        ref = reference_landmarks(s.mask)
        prob = seg.predict(s.image) * s.fov
        b = prob > 0.5
        cam = recursive_path_refine(b, prob, CAMINHO, valid=s.fov).mask
        alvo = int(cam.sum())
        saidas = {
            "baseline": b,
            "DTI": hysteresis(prob, 0.3, 0.5),
            "semente": seed_prune(b, prob, SEMENTE),
            "caminho": cam,
            "caminho+semente": seed_prune(cam, prob, SEMENTE),
            "CTRL limiar": lim_match(prob, alvo, 0.5, s.fov),
            "CTRL dilatacao": dil_match(b, alvo, s.fov),
        }
        for m, mask in saidas.items():
            g = evaluate_graph(mask, ref)
            linhas.append({"id": s.id, "modelo": args.modelo, "m": m, "px": int(mask.sum()),
                           **evaluate(mask, s.mask),
                           "pairs_reachable": g["pairs_reachable"],
                           "geo_rel_error_median": g["geo_rel_error_median"],
                           "bifurcation_error": g["bifurcation_error"]})
    df = pd.DataFrame(linhas)
    out = ROOT / "results" / f"externos_{nome}_test.csv"
    df.to_csv(out, index=False)

    print(f"\n=== {nome} ===   ({time.time() - t0:.0f}s)")
    print(f"{'metodo':<18}{'px':>7}" + "".join(f"{r:>9}" for _, r in PRINCIPAIS) + f"{'comp':>7}")
    for m in METODOS:
        d = df[df.m == m]
        print(f"{m:<18}{d.px.mean():7.0f}" + "".join(f"{d[c].mean():9.4f}" for c, _ in PRINCIPAIS)
              + f"{d.n_components.mean():7.1f}")
    print()
    for h, a, b, met in HIPOTESES:
        x = df[df.m == a].set_index("id")[met]
        y = df[df.m == b].set_index("id")[met]
        d = (x - y).dropna()
        p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        ok = "CONFIRMADA" if (d.mean() > 0 and p < 0.05) else "não confirmada"
        print(f"  {h}  {a} − {b} [{met}]: {d.mean():+.4f}  p={p:.1e}  → {ok}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
