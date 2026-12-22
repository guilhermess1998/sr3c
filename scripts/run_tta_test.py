"""Teste do ADR 0018: TTA de 8 vistas antes do refinamento, nos modelos do ADR 0016.

    python scripts/run_tta_test.py --modelo frunet   # DCA1, ids 101–134
    python scripts/run_tta_test.py --modelo deepsa   # XCAD, 126 imagens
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

from run_graph_test import lim_match  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.externos import DeepSASegmenter, FRUNetSegmenter  # noqa: E402
from sr3c.segmenters.tta import TTASegmenter  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
SEMENTE = 0.95
METODOS = ["baseline", "caminho+semente", "TTA baseline", "TTA caminho",
           "TTA caminho+semente", "TTA CTRL limiar"]
PRINCIPAIS = [("dice", "Dice"), ("cldice", "clDice"), ("precision", "prec"),
              ("recall", "revoc"), ("pairs_reachable", "alcance")]
HIPOTESES = [("H28", "TTA baseline", "baseline", "dice"),
             ("H29", "TTA caminho+semente", "caminho+semente", "dice"),
             ("(H20)", "TTA caminho", "TTA CTRL limiar", "pairs_reachable"),
             ("--", "TTA caminho+semente", "baseline", "dice"),
             ("--", "TTA caminho+semente", "baseline", "cldice"),
             ("--", "TTA caminho+semente", "TTA baseline", "dice")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--modelo", choices=["frunet", "deepsa"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if args.modelo == "frunet":
        ds = PairedDataset("dca1")
        ids = [str(i) for i in range(101, 135)]
        pilha = np.stack([ds[i].image for i in ids])
        seg = FRUNetSegmenter(pilha.mean(), pilha.std(ddof=1))
    else:
        ds = PairedDataset("xcad")
        ids = list(ds.ids)
        seg = DeepSASegmenter()
    tta = TTASegmenter(seg)
    if args.limit:
        ids = ids[: args.limit]

    print(f"{args.modelo}: {len(ids)} imagens", flush=True)
    t0 = time.time()
    linhas = []
    for i in ids:
        s = ds[i]
        ref = reference_landmarks(s.mask)
        saidas = {}
        for prefixo, sg in (("", seg), ("TTA ", tta)):
            prob = sg.predict(s.image) * s.fov
            b = prob > 0.5
            cam = recursive_path_refine(b, prob, CAMINHO, valid=s.fov).mask
            saidas[f"{prefixo}baseline"] = b
            saidas[f"{prefixo}caminho+semente"] = seed_prune(cam, prob, SEMENTE)
            if prefixo:
                saidas["TTA caminho"] = cam
                saidas["TTA CTRL limiar"] = lim_match(prob, int(cam.sum()), 0.5, s.fov)
        for m, mask in saidas.items():
            linhas.append({"id": s.id, "modelo": args.modelo, "m": m, "px": int(mask.sum()),
                           **evaluate(mask, s.mask),
                           "pairs_reachable": evaluate_graph(mask, ref)["pairs_reachable"]})
    df = pd.DataFrame(linhas)
    out = ROOT / "results" / f"tta_{args.modelo}_test.csv"
    df.to_csv(out, index=False)

    print(f"\n=== {args.modelo} ===   ({time.time() - t0:.0f}s)")
    print(f"{'metodo':<22}{'px':>7}" + "".join(f"{r:>9}" for _, r in PRINCIPAIS) + f"{'comp':>7}")
    for m in METODOS:
        d = df[df.m == m]
        print(f"{m:<22}{d.px.mean():7.0f}" + "".join(f"{d[c].mean():9.4f}" for c, _ in PRINCIPAIS)
              + f"{d.n_components.mean():7.1f}")
    print()
    for h, a, b, met in HIPOTESES:
        x = df[df.m == a].set_index("id")[met]
        y = df[df.m == b].set_index("id")[met]
        d = (x - y).dropna()
        p = stats.wilcoxon(d).pvalue if d.abs().sum() > 0 else 1.0
        ok = "" if h == "--" else ("  → CONFIRMADA" if (d.mean() > 0 and p < 0.05) else "  → não confirmada")
        print(f"  {h:<5} {a} − {b} [{met}]: {d.mean():+.4f}  p={p:.1e}{ok}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
