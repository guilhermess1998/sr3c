"""Escolhe, na validação, os filtros de seleção de candidatos do método por caminho.

    python scripts/run_selecao_alvo.py

## O que motivou

Diagnóstico na validação do DCA1 com a U-Net fraca (ADR 0007): 62% das ligações
aceitas envolviam fragmentos de ruído, e os pixels acrescentados por elas estão fora do
vaso em 95% a 100% dos casos; as ligações vaso-vaso põem 91% dos pixels novos a até
1 px do vaso. Além disso, 17% das ligações eram a segunda ligação de um mesmo par de
fragmentos, formando laços. O custo geométrico medido na tarefa de grafo — bifurcações
espúrias e erro de comprimento — vinha disso, e não de traçado descentralizado.

Dois filtros, ambos sem uso de anotação:

  min_target_size   tamanho mínimo também para a componente de destino
  dedupe_pairs      uma única ligação por par de componentes a cada passada

## Regra de escolha — fixada antes de ver os resultados

Entre as configurações que preservam **pelo menos 90% do ganho de alcançabilidade** da
configuração atual (sobre o baseline, na validação), escolhe-se a de **menor erro de
bifurcações**. Empate: maior fração de pixels acrescentados a até 1 px do vaso.

A lógica é a do passo: o ganho na tarefa já está estabelecido; o que se quer é cortar o
custo sem perdê-lo. A escolha usa só a validação e a U-Net fraca, a rede em que o custo
apareceu, como na seleção dos critérios de aceitação (ADR 0005). O teste só é tocado
depois, com a configuração congelada.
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
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

_K8 = np.ones((3, 3), dtype=int)
ALVOS = (None, 10, 20, 30, 40, 60)


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    seg = UNetSegmenter(ROOT / "experiments/checkpoints/unet_fraca.pt", base=8)

    # Predição e referência uma vez por imagem; só o refinamento varia entre configurações.
    casos = []
    for i in ids:
        s = ds[i]
        prob = seg.predict(s.image) * s.fov
        casos.append((s, prob, prob > 0.5, reference_landmarks(s.mask),
                      ndimage.binary_dilation(s.mask, _K8)))

    def medir(nome: str, mascaras) -> dict:
        linhas = []
        for (s, _, base, ref, perto), m in zip(casos, mascaras):
            add = m & ~base
            linhas.append({
                **evaluate(m, s.mask), **evaluate_graph(m, ref),
                "px": int(m.sum()), "px_base": int(base.sum()),
                "add_perto_vaso": (add & perto).sum() / add.sum() if add.any() else np.nan,
            })
        d = pd.DataFrame(linhas)
        return {"config": nome, "alcance": d.pairs_reachable.mean(),
                "err_bif": d.bifurcation_error.mean(), "err_comp": d.geo_rel_error_median.mean(),
                "atalhos": d.geo_shortcut_frac.mean(), "cobertura": d.lcc_coverage.mean(),
                "dice": d.dice.mean(), "precisao": d.precision.mean(),
                "px_mais_pct": 100 * (d.px.sum() / d.px_base.sum() - 1),
                "add_perto_vaso": np.nanmean(d.add_perto_vaso)}

    res = [medir("baseline", [c[2] for c in casos])]
    for alvo in ALVOS:
        for dedupe in (False, True):
            cfg = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6,
                             min_target_size=alvo, dedupe_pairs=dedupe)
            mascaras = [recursive_path_refine(base, prob, cfg, valid=s.fov).mask
                        for s, prob, base, _, _ in casos]
            r = medir(f"alvo={alvo} dedupe={dedupe}", mascaras)
            r.update(min_target_size=alvo, dedupe_pairs=dedupe)
            res.append(r)

    df = pd.DataFrame(res)
    base_alc = df.alcance.iloc[0]
    atual = df[(df.min_target_size.isna()) & (df.dedupe_pairs == False)].iloc[0]  # noqa: E712
    ganho_atual = atual.alcance - base_alc
    df["ganho_preservado"] = (df.alcance - base_alc) / ganho_atual
    df.loc[0, "ganho_preservado"] = np.nan

    print(f"validação DCA1, U-Net fraca, {len(ids)} imagens\n")
    print(f"{'configuração':<27}{'alcance':>8}{'%ganho':>8}{'err_bif':>8}{'err_comp':>9}"
          f"{'atalhos':>8}{'cobert':>8}{'Dice':>7}{'prec':>7}{'px+':>6}{'perto':>7}")
    for _, r in df.iterrows():
        g = "" if np.isnan(r.ganho_preservado) else f"{100 * r.ganho_preservado:.0f}%"
        print(f"{r.config:<27}{r.alcance:8.4f}{g:>8}{r.err_bif:8.2f}{r.err_comp:9.4f}"
              f"{r.atalhos:8.4f}{r.cobertura:8.4f}{r.dice:7.4f}{r.precisao:7.4f}"
              f"{r.px_mais_pct:5.1f}%{100 * r.add_perto_vaso:6.0f}%")

    elegiveis = df[df.ganho_preservado >= 0.90]
    escolha = elegiveis.sort_values(["err_bif", "add_perto_vaso"], ascending=[True, False]).iloc[0]
    print(f"\nregra: ganho preservado >= 90%, menor erro de bifurcações")
    print(f"escolhida: {escolha.config}")

    out = ROOT / "results" / "selecao_alvo_dca1_val.csv"
    df.to_csv(out, index=False)
    print(f"salvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
