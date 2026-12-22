"""Reanálise estatística dos resultados do Cap. 5 (ADR 0019, E7).

    python scripts/analise_revisao.py

Para cada comparação relatada no texto: diferença média por imagem, intervalo de 95 % por
bootstrap percentil (10 000 reamostragens das imagens, semente 0), fração de imagens em que
o método ficou à frente, p do Wilcoxon pareado bilateral e p corrigido por Holm dentro da
família (uma família por pergunta do Cap. 5). Também: FR-UNet sem as imagens 105 e 128 e o
custo geométrico dos modelos externos pela média.

Saída: `results/revisao_estatistica.md` e `results/revisao_estatistica.csv`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
RNG = np.random.default_rng(0)
NB = 10_000
REDES = ["U-Net fraca", "U-Net treinada", "U-Net forte"]
linhas: list[dict] = []


def comp(fam: str, rotulo: str, a: pd.Series, b: pd.Series, menor_melhor: bool = False):
    d = (a - b).dropna()
    n = len(d)
    if n == 0:
        return
    # Arredondar a 12 casas faz de um empate um zero exato. Sem isso, (a1 − b1) − (a2 − b2)
    # com ganhos iguais pode sobrar 1e-17, que o Wilcoxon conta como vitória, e o resultado
    # passa a depender da versão do pandas que leu o CSV.
    v = np.round(d.to_numpy(float), 12)
    boot = v[RNG.integers(0, n, size=(NB, n))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = stats.wilcoxon(v).pvalue if np.abs(v).sum() > 0 else 1.0
    melhor = (v < 0) if menor_melhor else (v > 0)
    linhas.append({"familia": fam, "comparacao": rotulo, "n": n, "delta": v.mean(),
                   "ic_lo": lo, "ic_hi": hi, "frac_melhor": melhor.mean(),
                   "frac_igual": (v == 0).mean(), "p": p})


def serie(df, filtro, col):
    x = df
    for k, v in filtro.items():
        x = x[x[k] == v]
    return x.set_index("id")[col]


def main() -> int:
    # --- R3C (ADR 0020: dilatação de orçamento exato) --------------------------------
    for ds in ("dca1", "xcad"):
        f = R / f"revisao_r3c_{ds}_test.csv"
        if not f.exists():
            print(f"(falta {f.name}; rode scripts/run_revisao_r3c_externos.py --parte r3c)")
            continue
        g = pd.read_csv(f)
        for rede in REDES:
            s = lambda m, col: serie(g, {"classificador": rede, "m": m}, col)  # noqa: E731
            for ctrl in ("CTRL dil exata", "CTRL limiar"):
                comp("R3C", f"{ds} {rede}: R3C − {ctrl} [alcance]",
                     s("R3C global", "pairs_reachable"), s(ctrl, "pairs_reachable"))
                # Mesma família da versão anterior (ADR 0020): as métricas de pixel entram
                # só para a rede intermediária no DCA1, como antes; 22 testes ao todo.
                if ds == "dca1" and rede == "U-Net treinada":
                    for col in ("dice", "cldice", "lcc_coverage", "n_components"):
                        comp("R3C", f"treinada DCA1: recursão − {ctrl} [{col}]",
                             s("R3C global", col), s(ctrl, col),
                             menor_melhor=col == "n_components")
        gr = {rede: serie(g, {"classificador": rede, "m": "R3C global"}, "pairs_reachable")
              - serie(g, {"classificador": rede, "m": "CTRL limiar"}, "pairs_reachable")
              for rede in ("U-Net fraca", "U-Net forte")}
        comp("R3C", f"{ds}: ganho da recursão, fraca − forte [tendência]",
             gr["U-Net fraca"], gr["U-Net forte"])

    # --- Caminho e tarefa de grafo (controles novos) ---------------------------------
    for ds in ("dca1", "xcad"):
        f = R / f"revisao_controles_{ds}_test.csv"
        if not f.exists():
            print(f"(falta {f.name}; rode scripts/run_revisao_controles.py)")
            continue
        c = pd.read_csv(f)
        ganhos = {}
        for rede in REDES:
            s = lambda m, col: serie(c, {"classificador": rede, "m": m}, col)  # noqa: E731
            # H3: cobertura contra os dois controles; H5 e H6: alcançabilidade.
            for ctrl in ("CTRL dil exata", "CTRL limiar"):
                comp("Caminho (H3, H4)", f"{ds} {rede}: caminho − {ctrl} [cobertura]",
                     s("caminho", "lcc_coverage"), s(ctrl, "lcc_coverage"))
            for ctrl in ("CTRL dil exata", "CTRL limiar", "caminho reto"):
                comp("Grafo (H5, H6)", f"{ds} {rede}: caminho − {ctrl} [alcance]",
                     s("caminho", "pairs_reachable"), s(ctrl, "pairs_reachable"))
            comp("Grafo (H5, H6)", f"{ds} {rede}: caminho − caminho reto [erro comp.]",
                 s("caminho", "geo_rel_error_median"), s("caminho reto", "geo_rel_error_median"),
                 menor_melhor=True)
            comp("Ablação (sem hipótese)", f"{ds} {rede}: caminho − caminho reto [cobertura]",
                 s("caminho", "lcc_coverage"), s("caminho reto", "lcc_coverage"))
            for col in ("dice", "cldice"):
                comp("Caminho, Dice (sem hipótese)", f"{ds} {rede}: caminho − inicial [{col}]",
                     s("caminho", col), s("baseline", col))
            ganhos[rede] = {col: s("caminho", col) - s("CTRL limiar", col)
                            for col in ("lcc_coverage", "pairs_reachable")}
        # H4: ganho por imagem na rede fraca maior que na forte, nas mesmas imagens.
        comp("Caminho (H3, H4)", f"{ds}: ganho de cobertura, fraca − forte [tendência]",
             ganhos["U-Net fraca"]["lcc_coverage"], ganhos["U-Net forte"]["lcc_coverage"])
        comp("Tendência, alcance (sem hipótese)", f"{ds}: ganho de alcance, fraca − forte",
             ganhos["U-Net fraca"]["pairs_reachable"], ganhos["U-Net forte"]["pairs_reachable"])
        comp("Tendência, alcance (sem hipótese)", f"{ds}: ganho de alcance, fraca − treinada",
             ganhos["U-Net fraca"]["pairs_reachable"], ganhos["U-Net treinada"]["pairs_reachable"])
        comp("Tendência, alcance (sem hipótese)", f"{ds}: ganho de alcance, treinada − forte",
             ganhos["U-Net treinada"]["pairs_reachable"], ganhos["U-Net forte"]["pairs_reachable"])

    # --- Caminho contra a recursão do R3C (sem hipótese) ------------------------------
    for ds in ("dca1", "xcad"):
        fc, fr3 = R / f"revisao_controles_{ds}_test.csv", R / f"revisao_r3c_{ds}_test.csv"
        if not (fc.exists() and fr3.exists()):
            continue
        c, g = pd.read_csv(fc), pd.read_csv(fr3)
        for rede in REDES:
            comp("Caminho × R3C (sem hipótese)", f"{ds} {rede}: caminho − R3C [alcance]",
                 serie(c, {"classificador": rede, "m": "caminho"}, "pairs_reachable"),
                 serie(g, {"classificador": rede, "m": "R3C global"}, "pairs_reachable"))

    # --- Métricas usuais ------------------------------------------------------------
    for ds in ("dca1", "xcad"):
        k = pd.read_csv(R / f"classicas_{ds}_test.csv")
        for rede in REDES:
            s = lambda m, col: serie(k, {"classificador": rede, "m": m}, col)  # noqa: E731
            ctrls = (["baseline", "CTRL limiar otimo", "CTRL poda tamanho", "semente"]
                     if rede == "U-Net fraca" else ["baseline"])
            for ctrl in ctrls:
                for col in ("dice", "cldice"):
                    comp("Usuais (H7, H8)", f"{ds} {rede}: caminho+semente − {ctrl} [{col}]",
                         s("caminho+semente", col), s(ctrl, col))
            if rede == "U-Net fraca":
                comp("Usuais (H7, H8)", f"{ds} {rede}: caminho+semente − caminho [alcance]",
                     s("caminho+semente", "pairs_reachable"), s("caminho", "pairs_reachable"))

    # --- Estado da arte -------------------------------------------------------------
    global REX
    REX = pd.read_csv(R / "revisao_externos_test.csv")
    ext = {"FR-UNet DCA1": pd.read_csv(R / "externos_frunet_dca1_test.csv"),
           "DeepSA XCAD": pd.read_csv(R / "externos_deepsa_xcad_test.csv")}
    fr = ext["FR-UNet DCA1"]
    ext["FR-UNet DCA1 sem 105/128"] = fr[~fr.id.astype(str).isin(["105", "128"])]
    for nome, e in ext.items():
        s = lambda m, col: serie(e, {"m": m}, col)  # noqa: E731
        # A análise sem as imagens 105 e 128 é de sensibilidade: não entra na família.
        fam = "Estado da arte (H9-H11)" if "sem" not in nome else "FR-UNet sem 105/128 (sensibilidade)"
        for col in ("dice", "cldice"):
            comp(fam, f"{nome}: caminho+semente − inicial [{col}]",
                 s("caminho+semente", col), s("baseline", col))
        # Controles pareados ao caminho: execução do ADR 0020, com a dilatação de orçamento
        # exato (a dilatação gravada em externos_*_test.csv recaía na máscara inicial).
        rx = REX[REX.classificador == ("FR-UNet dca1" if "FR-UNet" in nome else "DeepSA xcad")]
        if "sem" in nome:
            rx = rx[~rx.id.astype(str).isin(["105", "128"])]
        sx = lambda m, col: serie(rx, {"m": m}, col)  # noqa: E731
        for ctrl in ("CTRL dil exata", "CTRL limiar"):
            comp(fam, f"{nome}: caminho − {ctrl} [alcance]",
                 sx("caminho", "pairs_reachable"), sx(ctrl, "pairs_reachable"))
        comp(fam, f"{nome}: caminho+semente − DTI [alcance]",
             s("caminho+semente", "pairs_reachable"), s("DTI", "pairs_reachable"))
        comp(fam, f"{nome}: caminho+semente − DTI [dice]",
             s("caminho+semente", "dice"), s("DTI", "dice"))
    for nome, f in (("DeepSA XCAD", "tta_deepsa_test.csv"), ("FR-UNet DCA1", "tta_frunet_test.csv")):
        t = pd.read_csv(R / f)
        s = lambda m, col: serie(t, {"m": m}, col)  # noqa: E731
        comp("TTA (H12)", f"{nome}: TTA − inicial [dice]", s("TTA baseline", "dice"), s("baseline", "dice"))
        comp("TTA (H12)", f"{nome}: TTA+caminho+semente − caminho+semente [dice]",
             s("TTA caminho+semente", "dice"), s("caminho+semente", "dice"))
        comp("TTA (H12)", f"{nome}: TTA+caminho+semente − TTA [dice]",
             s("TTA caminho+semente", "dice"), s("TTA baseline", "dice"))

    df = pd.DataFrame(linhas)
    df["p_holm"] = np.nan
    for fam, idx in df.groupby("familia").groups.items():
        ps = df.loc[idx, "p"].to_numpy()
        ordem = np.argsort(ps)
        aj, mx, m = np.empty(len(ps)), 0.0, len(ps)
        for k, i in enumerate(ordem):
            mx = max(mx, min(1.0, (m - k) * ps[i]))
            aj[i] = mx
        df.loc[idx, "p_holm"] = aj
    df["muda"] = (df.p < 0.05) & (df.p_holm >= 0.05)
    df.to_csv(R / "revisao_estatistica.csv", index=False)

    with (R / "revisao_estatistica.md").open("w", encoding="utf-8") as fh:
        fh.write("# Reanálise estatística (ADR 0019, E7)\n\n")
        fh.write("Δ médio por imagem, IC 95 % bootstrap, fração de imagens à frente, "
                 "Wilcoxon bilateral e Holm por família. `!` = significativo só sem correção.\n")
        for fam, d in df.groupby("familia", sort=False):
            fh.write(f"\n## {fam} ({len(d)} testes)\n\n| comparação | n | Δ | IC 95 % | à frente | p | p Holm |\n|---|---|---|---|---|---|---|\n")
            for r in d.itertuples():
                fh.write(f"| {r.comparacao} | {r.n} | {r.delta:+.4f} | [{r.ic_lo:+.4f}; {r.ic_hi:+.4f}] "
                         f"| {r.frac_melhor:.0%} | {r.p:.2g} | {r.p_holm:.2g}{' !' if r.muda else ''} |\n")

        fh.write("\n## Custo geométrico dos modelos externos (erro relativo de comprimento)\n\n")
        for nome, e in ext.items():
            b = e[e.m == "baseline"].geo_rel_error_median
            c = e[e.m == "caminho+semente"].geo_rel_error_median
            k = e[e.m == "caminho"].geo_rel_error_median
            fh.write(f"- {nome}: média {b.mean():.4f} → caminho {k.mean():.4f} → caminho+semente "
                     f"{c.mean():.4f}; mediana {b.median():.4f} → {k.median():.4f} → {c.median():.4f}\n")
        fh.write("\n## FR-UNet sem as imagens 105 e 128\n\n")
        for nome in ("FR-UNet DCA1", "FR-UNet DCA1 sem 105/128"):
            e = ext[nome]
            fh.write(f"- {nome} ({e.id.nunique()} imagens): " + "; ".join(
                f"{m} Dice {e[e.m == m].dice.mean():.4f} clDice {e[e.m == m].cldice.mean():.4f} "
                f"alcance {e[e.m == m].pairs_reachable.mean():.3f}"
                for m in ("baseline", "caminho+semente", "DTI")) + "\n")
    print(df.to_string(max_colwidth=70))
    print(f"\nsalvo: {R / 'revisao_estatistica.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
