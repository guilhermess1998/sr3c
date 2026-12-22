"""Calcula o fator de conectividade do CAL sobre os resultados já existentes.

    python scripts/run_cal.py

Serve à Seção 4.5 da dissertação: reproduzir o ganho sobre uma métrica de conectividade
publicada, independente desta pesquisa, respondendo à objeção de que a melhora só
aparece na medida introduzida aqui.

    C = 1 - min(1, |ncomp(P) - ncomp(G)| / |G|)

Conferida na fonte primária em 2026-10-24: Eq. (1) do manuscrito dos autores
(Gegundez-Arias et al., IEEE TMI 31(2):231--239, 2012, DOI 10.1109/TMI.2011.2167982),
depositado no repositório da Universidade de Huelva (hdl.handle.net/10272/23100); cópia
em `references/gegundez_arias_2012_cal_manuscrito.pdf`, p. 5, linhas 111-121. O
denominador é o número de pixels de vaso da referência e o min(1, ·) é aplicado, como
aqui. O artigo não especifica a vizinhança usada para contar componentes; este trabalho
usa 8-vizinhança, a convenção de `metrics.topology`, e a dissertação declara isso como
escolha própria.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sr3c.data.dataset import PairedDataset  # noqa: E402

# Desde o ADR 0019, a fonte é a execução com a dilatação de orçamento exato; a versão
# anterior (paths_dca1_test.csv) usava a dilatação por iterações inteiras, que recaía
# sobre a máscara inicial, e o checkpoint antigo da U-Net forte.
ENTRADA = ROOT / "results/revisao_controles_dca1_test.csv"
SAIDA = ROOT / "results/cal_conectividade_dca1.csv"
CONTROLE = "CTRL dil exata"


def main() -> int:
    d = pd.read_csv(ENTRADA)
    ds = PairedDataset("dca1")

    # |G|: número de pixels de vaso da referência, por imagem
    gpx = {int(i): int(ds[str(i)].mask.sum()) for i in sorted(d.id.unique())}
    d["g_px"] = d.id.map(gpx)
    d["cal_c"] = 1 - ((d.n_components - d.betti0_gt).abs() / d.g_px).clip(upper=1)

    print(f"  |G| médio = {d.g_px.mean():.0f} px  "
          f"(mín {d.g_px.min()}, máx {d.g_px.max()})\n")
    print(f"  {'classificador':16s}{'método':16s}{'comp.':>8}{'CAL-C':>10}"
          f"{'cobertura':>11}")
    print("  " + "-" * 61)

    for clf in ("U-Net fraca", "U-Net treinada", "U-Net forte"):
        s = d[d.classificador == clf]
        g = s.groupby("m").agg(comp=("n_components", "mean"),
                               cal_c=("cal_c", "mean"),
                               cob=("lcc_coverage", "mean"))
        for m in (CONTROLE, "CTRL limiar", "caminho"):
            r = g.loc[m]
            print(f"  {clf:16s}{m:16s}{r.comp:8.2f}{r.cal_c:10.5f}{r.cob:11.4f}")
        base = g.loc[CONTROLE]
        dc = g.loc["caminho"].cal_c - base.cal_c
        a = s[s.m == "caminho"].set_index("id").cal_c
        b = s[s.m == CONTROLE].set_index("id").cal_c
        dif = (a - b).dropna()
        p = stats.wilcoxon(dif).pvalue if dif.abs().sum() > 0 else 1.0
        print(f"  {'':16s}{'caminho - ctrl':16s}{'':8s}{dc:+10.5f}"
              f"{g.loc['caminho'].cob - base.cob:+11.4f}   p = {p:.3g}\n")

    d.to_csv(SAIDA, index=False)
    print(f"  salvo: {SAIDA.relative_to(ROOT)}")
    print("  lembrete: conferir a fórmula do fator C na fonte primária")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
