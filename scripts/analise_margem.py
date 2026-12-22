"""Onde está a margem de Dice? Decomposição dos erros por tipo, na VALIDAÇÃO.

    python scripts/analise_margem.py

Quatro rodadas de pós-processamento (ADR 0007 a 0009) renderam pouco nas métricas
clássicas além do que uma poda por tamanho já dá. Antes de propor outra abordagem, mede-se
quanto Dice cada **tipo** de erro custa — o Dice que um oráculo obteria corrigindo só
aquele tipo. É o que diz qual alavanca vale a pena.

Falsos positivos (pixels previstos fora da anotação):
  ruído isolado      em componentes que não tocam vaso
  borda              em componentes que tocam vaso, a até 2 px da anotação — espessura
  colado distante    em componentes que tocam vaso, a mais de 2 px — ramos espúrios, ruído grudado

Falsos negativos (pixels da anotação não previstos):
  borda              a até 2 px da predição — vaso previsto mais fino que o anotado
  vão                a mais de 2 px, numa região que encosta em duas ou mais componentes previstas
  ramo perdido       a mais de 2 px, numa região que encosta em no máximo uma componente

A anotação é usada só aqui, para diagnóstico. Nenhum método a consome.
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
sys.path.insert(0, str(ROOT / "scripts"))

from explora_classicas import REDES  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

_K8 = np.ones((3, 3), dtype=int)
CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
BORDA = 2
CATEGORIAS = ["FP ruído isolado", "FP borda", "FP colado distante",
              "FN borda", "FN vão", "FN ramo perdido"]


def decompor(P: np.ndarray, G: np.ndarray) -> dict[str, np.ndarray]:
    dG = ndimage.distance_transform_edt(~G)
    dP = ndimage.distance_transform_edt(~P) if P.any() else np.full(G.shape, np.inf)
    lab, _ = ndimage.label(P, structure=_K8)
    toca = np.isin(lab, np.unique(lab[P & G])) & P
    FP, FN = P & ~G, G & ~P
    fn_longe = FN & (dP > BORDA)
    lab_fn, n_fn = ndimage.label(fn_longe, structure=_K8)
    vao = np.zeros_like(G)
    for k, jan in enumerate(ndimage.find_objects(lab_fn), start=1):
        if jan is None:
            continue
        jan = tuple(slice(max(0, f.start - 3), f.stop + 3) for f in jan)
        reg = lab_fn[jan] == k
        viz = np.unique(lab[jan][ndimage.binary_dilation(reg, _K8, iterations=3)])
        if (viz > 0).sum() >= 2:
            vao[jan] |= reg
    return {
        "FP ruído isolado": FP & ~toca,
        "FP borda": FP & toca & (dG <= BORDA),
        "FP colado distante": FP & toca & (dG > BORDA),
        "FN borda": FN & (dP <= BORDA),
        "FN vão": vao,
        "FN ramo perdido": fn_longe & ~vao,
    }


def dice_de(tp: int, p: int, g: int) -> float:
    return 2 * tp / (p + g) if p + g else 1.0


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    amostras = [ds[i] for i in ids]

    linhas = []
    for nome, ck, base in REDES:
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        for s in amostras:
            p = seg.predict(s.image) * s.fov
            b = p > 0.5
            final = seed_prune(recursive_path_refine(b, p, CAMINHO, valid=s.fov).mask, p, 0.95)
            for rot, P in (("baseline", b), ("caminho -> semente", final)):
                G = s.mask
                tp, np_, ng = int((P & G).sum()), int(P.sum()), int(G.sum())
                partes = decompor(P, G)
                linha = {"rede": nome, "metodo": rot, "id": s.id, "dice": dice_de(tp, np_, ng)}
                for c, m in partes.items():
                    k = int(m.sum())
                    linha[f"px {c}"] = k
                    # Dice do oráculo que corrige só esta categoria.
                    linha[f"oraculo {c}"] = (dice_de(tp, np_ - k, ng) if c.startswith("FP")
                                             else dice_de(tp + k, np_ + k, ng))
                linhas.append(linha)
        print(f"{nome}: ok", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "analise_margem_dca1_val.csv"
    df.to_csv(out, index=False)

    for nome, _, _ in REDES:
        for rot in ("baseline", "caminho -> semente"):
            d = df[(df.rede == nome) & (df.metodo == rot)]
            erros = sum(d[f"px {c}"].mean() for c in CATEGORIAS)
            print(f"\n=== {nome} — {rot} — Dice {d.dice.mean():.4f} ===")
            print(f"{'categoria':<22}{'px/img':>8}{'% dos erros':>13}{'ganho de Dice se corrigida':>28}")
            for c in CATEGORIAS:
                px = d[f"px {c}"].mean()
                ganho = (d[f"oraculo {c}"] - d.dice).mean()
                print(f"{c:<22}{px:8.0f}{100 * px / erros:12.0f}%{ganho:+28.4f}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
