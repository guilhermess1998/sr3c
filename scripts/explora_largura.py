"""Exploração, na VALIDAÇÃO: largura do traçado materializado pelo caminho.

    python scripts/explora_largura.py

## Motivação (ADR 0008, segunda rodada)

No XCAD, rede fraca, o caminho eleva o falso positivo colado à árvore em ~2 000 pixels por
imagem. Cerca de metade são manchas de ruído grudadas; a outra metade são **os próprios
caminhos**: o traçado de custo mínimo é dilatado por um disco de raio 1
(`LinkConfig.path_radius = 1`), virando uma faixa de 3 px. Esse valor nunca foi escolhido
por medição — é o padrão do código desde a primeira versão.

Um traçado de 1 px (`path_radius = 0`) conecta igualmente em 8-vizinhança: a
alcançabilidade e a contagem de componentes não dependem da largura. O que muda é quantos
pixels fora do vaso o caminho acrescenta.

## Regra de adoção — fixada antes de ver os resultados

Na rede fraca da validação, `path_radius = 0` substitui `path_radius = 1` em caminho →
semente se tiver Dice maior e perder no máximo 0,01 de alcançabilidade.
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
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

SEMENTE = 0.95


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
        for raio in (1, 0):
            cfg = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6, path_radius=raio)
            for poda in (False, True):
                reg = []
                for p, s, r in zip(probs, amostras, refs):
                    m = recursive_path_refine(p > 0.5, p, cfg, valid=s.fov).mask
                    if poda:
                        m = seed_prune(m, p, SEMENTE)
                    reg.append({**medir(m, s.mask),
                                "alcance": evaluate_graph(m, r)["pairs_reachable"]})
                rot = f"caminho(raio {raio})" + (" -> semente" if poda else "")
                linhas.append({"rede": nome, "config": rot, **pd.DataFrame(reg).mean().to_dict()})
        print(f"{nome}: ok", flush=True)

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / "explora_largura_dca1_val.csv"
    df.to_csv(out, index=False)
    for nome, _, _ in REDES:
        print(f"\n=== {nome} (validação) ===")
        print(f"{'config':<28}{'Dice':>8}{'clDice':>8}{'prec':>7}{'revoc':>7}{'alcance':>9}{'cobert':>8}{'px':>7}")
        for _, r in df[df.rede == nome].iterrows():
            print(f"{r.config:<28}{r.dice:8.4f}{r.cldice:8.4f}{r.precisao:7.3f}{r.revocacao:7.3f}"
                  f"{r.alcance:9.4f}{r.cobertura:8.4f}{r.px:7.0f}")

    d = df[df.rede == "U-Net fraca"].set_index("config")
    a, b = d.loc["caminho(raio 1) -> semente"], d.loc["caminho(raio 0) -> semente"]
    adota = (b.dice > a.dice) and (a.alcance - b.alcance <= 0.01)
    print(f"\nregra (rede fraca): Dice {a.dice:.4f} -> {b.dice:.4f}, "
          f"alcance {a.alcance:.4f} -> {b.alcance:.4f}  =>  "
          f"{'ADOTA raio 0' if adota else 'mantém raio 1'}")
    print(f"salvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
