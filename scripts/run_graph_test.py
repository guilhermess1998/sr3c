"""Avalia o refinamento na tarefa subsequente: o grafo da árvore vascular.

    python scripts/run_graph_test.py --r3c                  # DCA1, teste
    python scripts/run_graph_test.py --r3c --dataset xcad   # XCAD inteiro, teste externo
    python scripts/run_graph_test.py --limit 3              # execução curta, para conferir

Responde à limitação principal do documento: o ganho aparece na cobertura pela maior
componente conexa, medida introduzida neste trabalho, enquanto Dice e clDice não se
movem. Aqui o resultado é medido por uma tarefa que consome a segmentação, e não por
uma régua escolhida pelo autor.

Três grandezas, todas definidas sobre marcos anatômicos da **anotação** (bifurcações e
pontas terminais), descritas em `src/sr3c/eval/graph.py`:

  pairs_reachable        pares de marcos mutuamente acessíveis dentro da predição
  geo_rel_error_median   erro relativo do comprimento geodésico entre marcos
  geo_shortcut_frac      pares cujo percurso encurtou — assinatura de religação errada

## Controles

Todo refinamento sai ao lado de **dois** controles casados no seu próprio orçamento de
pixels, como a Seção 3.5 do documento exige:

  dilatação   engorda a máscara do baseline até o mesmo total
  limiar      baixa o corte sobre o mesmo mapa de probabilidade até o mesmo total

O controle de limiar é o mais exigente para o caminho: baixar o limiar usa exatamente a
evidência sub-limiar que o caminho explora, só que em toda a imagem em vez de ao longo
de um trajeto. Se o limiar pareado religasse tanto quanto o caminho, a vantagem do
método seria apenas a de gastar os pixels no lugar certo — e não haveria vantagem.

Os controles do R3C são casados ao orçamento **do R3C**, que gasta mais pixels que o
caminho; comparar a recursão com os controles do caminho a favoreceria.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage, stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.recursion import RecursionConfig, recursive_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import dice, largest_component_coverage  # noqa: E402

_C8 = ndimage.generate_binary_structure(2, 2)

#: Cada método refinado e os nomes dos seus dois controles pareados.
CONTROLES = {
    "caminho": ("CTRL dilatacao", "CTRL limiar"),
    "R3C global": ("CTRL dilatacao (R3C)", "CTRL limiar (R3C)"),
}
ORDEM = ["baseline", "caminho", "CTRL dilatacao", "CTRL limiar",
         "R3C global", "CTRL dilatacao (R3C)", "CTRL limiar (R3C)"]
GRAFO = ("pairs_reachable", "geo_rel_error_median", "geo_shortcut_frac", "bifurcation_error")


def dil_match(base: np.ndarray, alvo: int, fov: np.ndarray) -> np.ndarray:
    """Dilata a máscara do baseline até aproximar `alvo` pixels. Igual ao run_paths."""
    melhor, dmin, m = base, abs(int(base.sum()) - alvo), base
    for _ in range(15):
        m = ndimage.binary_dilation(m, _C8) & fov
        d = abs(int(m.sum()) - alvo)
        if d < dmin:
            melhor, dmin = m, d
        if m.sum() > alvo * 1.6:
            break
    return melhor


def lim_match(prob: np.ndarray, alvo: int, t0: float, fov: np.ndarray) -> np.ndarray:
    """Baixa o limiar até o total de pixels mais próximo de `alvo`, por posto.

    O `controle_limiar` de run_decisive_test usa uma grade de 60 limiares, fina o
    bastante para os orçamentos grandes da recursão sobre o Frangi (+120% de pixels),
    mas grossa para os +4,6% do caminho: um passo da grade pode saltar o alvo inteiro.
    Pelo posto, o limiar escolhido é o valor exato que produz `alvo` pixels.
    """
    base = (prob > t0) & fov
    if alvo <= int(base.sum()):
        return base
    valores = np.sort(prob[fov])[::-1]
    t = valores[min(alvo, valores.size) - 1]
    return (prob >= t) & fov


def carregar_modelos(somente: str | None = None):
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
    if somente:
        mods = [m for m in mods if m[0] == somente]
    return mods


def avaliar(seg, limiar, amostras, cfg: LinkConfig, com_r3c: bool) -> pd.DataFrame:
    linhas = []
    for s in amostras:
        # A referência não depende do método: prepara-se uma vez por imagem e
        # reaproveita-se, senão as geodésicas da anotação seriam recomputadas em cada
        # linha da tabela.
        ref = reference_landmarks(s.mask)

        def pr(im, _f=s.fov):
            return seg.predict(im) * _f

        prob = pr(s.image)
        base = prob > limiar
        cam = recursive_path_refine(base, prob, cfg, valid=s.fov).mask
        px_cam = int(cam.sum())

        saidas = [
            ("baseline", base),
            ("caminho", cam),
            ("CTRL dilatacao", dil_match(base, px_cam, s.fov)),
            ("CTRL limiar", lim_match(prob, px_cam, limiar, s.fov)),
        ]
        if com_r3c:
            g = recursive_refine(
                s.image, pr,
                RecursionConfig(alpha=0.005, threshold=limiar, max_iters=15,
                                use_skeleton=False, polarity=-1),
                valid=s.fov,
            ).mask
            px_g = int(g.sum())
            saidas += [
                ("R3C global", g),
                ("CTRL dilatacao (R3C)", dil_match(base, px_g, s.fov)),
                ("CTRL limiar (R3C)", lim_match(prob, px_g, limiar, s.fov)),
            ]

        for nome, m in saidas:
            linhas.append({
                "id": s.id, "m": nome, "px": int(m.sum()),
                "dice": dice(m, s.mask),
                "lcc_coverage": largest_component_coverage(m, s.mask),
                **evaluate_graph(m, ref),
            })
    return pd.DataFrame(linhas)


def comparar(df: pd.DataFrame, metodo: str, controle: str) -> str:
    a = df[df.m == metodo].set_index("id")
    b = df[df.m == controle].set_index("id")
    partes = []
    for met in GRAFO:
        delta = (a[met] - b[met]).dropna()
        if delta.empty or delta.abs().sum() == 0:
            partes.append(f"{met.split('_')[0]} +0.000(n/d)")
            continue
        p = stats.wilcoxon(delta).pvalue
        partes.append(f"{met.split('_')[0]} {delta.mean():+.4f}(p={p:.4f}{'*' if p < 0.05 else ''})")
    return "  ".join(partes)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="dca1")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-gap", type=int, default=25)
    ap.add_argument("--max-cost", type=float, default=0.85)
    ap.add_argument("--min-dir", type=float, default=0.6)
    ap.add_argument("--min-target", type=int, default=None,
                    help="tamanho mínimo da componente de destino (ADR 0007)")
    ap.add_argument("--dedupe", action="store_true",
                    help="uma ligação por par de componentes (ADR 0007)")
    ap.add_argument("--r3c", action="store_true", help="incluir a recursão global")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="rodar só um classificador")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ds = PairedDataset(args.dataset)
    split_file = ROOT / "configs" / "datasets" / f"{args.dataset}_splits.yaml"
    if split_file.exists():
        with split_file.open(encoding="utf-8") as fh:
            ids = [str(i) for i in yaml.safe_load(fh)[args.split]]
    else:
        # XCAD: as 126 anotadas são, por protocolo, o conjunto de teste inteiro.
        ids = list(ds.ids)
    if args.limit:
        ids = ids[: args.limit]

    # Os hiperparâmetros são os escolhidos na validação do DCA1 (ADR 0005); este
    # script mede, não ajusta — inclusive no XCAD, que nunca foi usado para escolher nada.
    cfg = LinkConfig(max_gap=args.max_gap, max_mean_cost=args.max_cost,
                     min_direction=args.min_dir, min_target_size=args.min_target,
                     dedupe_pairs=args.dedupe)
    modelos = carregar_modelos(args.only)
    print(f"{args.dataset}/{args.split}: {len(ids)} imagens | "
          f"{len(modelos)} classificadores | {cfg}\n", flush=True)

    todos = []
    for nome, seg, limiar in modelos:
        t0 = time.time()
        df = avaliar(seg, limiar, (ds[i] for i in ids), cfg, args.r3c)
        df["classificador"] = nome
        todos.append(df)

        print(f"=== {nome} ===   ({time.time() - t0:.0f}s)")
        print(f"{'metodo':<22}{'px':>7}{'alcance':>9}{'err_comp':>10}{'atalhos':>9}"
              f"{'err_bif':>9}{'cobert':>8}{'Dice':>8}")
        for m in ORDEM:
            d = df[df.m == m]
            if d.empty:
                continue
            print(f"{m:<22}{d.px.mean():7.0f}{d.pairs_reachable.mean():9.4f}"
                  f"{d.geo_rel_error_median.mean():10.4f}"
                  f"{d.geo_shortcut_frac.mean():9.4f}"
                  f"{d.bifurcation_error.mean():9.1f}"
                  f"{d.lcc_coverage.mean():8.4f}{d.dice.mean():8.4f}")
        for metodo, ctrls in CONTROLES.items():
            if df[df.m == metodo].empty:
                continue
            for c in ctrls:
                print(f"  {metodo} - {c}:  {comparar(df, metodo, c)}")
        print(flush=True)

    out = Path(args.out) if args.out else ROOT / "results" / f"graph_{args.dataset}_{args.split}.csv"
    out.parent.mkdir(exist_ok=True)
    pd.concat(todos).to_csv(out, index=False)
    print(f"salvo: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
