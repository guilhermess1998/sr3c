"""Exploração, na VALIDAÇÃO: critério de alinhamento na chegada do caminho (ADR 0009).

    python scripts/explora_chegada.py

## Motivação

Caminho → poda por semente ganha Dice sobre o baseline, mas não sobre a poda por tamanho
na rede fraca: o caminho cola manchas de ruído à árvore, e a partir daí nenhuma poda por
componente as remove (ADR 0008). O critério de direção atual verifica só a **saída** do
caminho. Uma mancha de ruído não tem direção definida na ponta; um fragmento de vaso tem.
Exigir alinhamento também na **chegada** deveria barrar as ligações com ruído sem barrar
as ligações entre pedaços de vaso.

Toda configuração é seguida da poda por semente 0,95 — a configuração final do ADR 0008.

## Regra de adoção — fixada antes de ver os resultados

Na rede fraca da validação, adota-se a configuração de maior Dice entre as que:
  (i) superam caminho → semente em pelo menos **0,003** de Dice, e
  (ii) perdem no máximo 0,01 de alcançabilidade.
O efeito mínimo existe porque, nas rodadas anteriores, diferenças de +0,0007 passaram em
regras sem limiar e não se sustentaram no teste.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from explora_classicas import REDES, medir  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import component_breakdown  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

SEMENTE = 0.95
CONFIGS = [("caminho -> semente", None, True)] + [
    (f"chegada {md:.1f}, flanco {'aceito' if fl else 'recusado'}", md, fl)
    for md in (0.0, 0.3, 0.6) for fl in (True, False)]


def main() -> int:
    ds = PairedDataset("dca1")
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    amostras = [ds[i] for i in ids]
    refs = [reference_landmarks(s.mask) for s in amostras]

    linhas = []
    for nome, ck, base in REDES:
        seg = UNetSegmenter(ROOT / "experiments/checkpoints" / ck, base=base)
        probs = [seg.predict(s.image) * s.fov for s in amostras]
        for rot, md, fl in CONFIGS:
            cfg = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6,
                             min_target_direction=md, flank_ok=fl)
            reg = []
            for p, s, r in zip(probs, amostras, refs):
                res = recursive_path_refine(p > 0.5, p, cfg, valid=s.fov)
                m = seed_prune(res.mask, p, SEMENTE)
                mt = medir(m, s.mask)
                cb = component_breakdown(m, s.mask)
                reg.append({**mt, "alcance": evaluate_graph(m, r)["pairs_reachable"],
                            "fp_colado": cb["px_touching_gt"] - mt["precisao"] * mt["px"],
                            "aceitos": res.n_aceitos})
            linhas.append({"rede": nome, "config": rot, **pd.DataFrame(reg).mean().to_dict()})
        print(f"{nome}: ok", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "explora_chegada_dca1_val.csv"
    df.to_csv(out, index=False)
    for nome, _, _ in REDES:
        print(f"\n=== {nome} (validação) ===")
        print(f"{'config':<32}{'Dice':>8}{'clDice':>8}{'prec':>7}{'revoc':>7}{'alcance':>9}"
              f"{'FP colado':>11}{'aceitos':>9}")
        for _, r in df[df.rede == nome].iterrows():
            print(f"{r.config:<32}{r.dice:8.4f}{r.cldice:8.4f}{r.precisao:7.3f}{r.revocacao:7.3f}"
                  f"{r.alcance:9.4f}{r.fp_colado:11.0f}{r.aceitos:9.1f}")

    d = df[df.rede == "U-Net fraca"].set_index("config")
    ref = d.loc["caminho -> semente"]
    ok = d[(d.dice >= ref.dice + 0.003) & (d.alcance >= ref.alcance - 0.01)]
    print(f"\nregra (rede fraca): Dice >= {ref.dice + 0.003:.4f} e alcance >= {ref.alcance - 0.01:.4f}")
    print("nenhuma configuração passa" if ok.empty else
          f"adotada: {ok.dice.idxmax()} (Dice {ok.dice.max():.4f})")
    print(f"salvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
