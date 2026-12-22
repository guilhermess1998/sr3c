"""Exploração, na VALIDAÇÃO: histerese e caminho combinados.

    python scripts/explora_combinacoes.py

A primeira exploração (`explora_classicas.py`) mostrou que a histerese supera o melhor
limiar único e a poda por tamanho na rede fraca (+0,018 de Dice), porque remove as
componentes que não contêm nenhum pixel de alta confiança. O caminho, por outro lado,
religa fragmentos sem mexer no Dice. A pergunta aqui é se os dois somam:

  H → caminho       histerese primeiro, depois religa o que ficou
  caminho → semente religa primeiro, depois remove as componentes sem semente forte

Na segunda ordem, o caminho decide quais fragmentos pertencem à árvore; os fragmentos
religados passam a fazer parte de uma componente que tem semente, e o que continua
isolado e sem evidência alta sai. É a combinação que mais usa conectividade.

A alcançabilidade da tarefa de grafo é medida junto: um ganho de Dice que destruísse o
ganho de conectividade não seria ganho.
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

from explora_classicas import CAMINHO, REDES, histerese, medir, poda  # noqa: E402
from sr3c.connectivity.paths import recursive_path_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

_K8 = np.ones((3, 3), dtype=int)


def poda_semente(mask: np.ndarray, prob: np.ndarray, hi: float) -> np.ndarray:
    """Mantém só as componentes de `mask` que contêm algum pixel com p > hi."""
    lab, n = ndimage.label(mask, structure=_K8)
    if n == 0:
        return mask
    ok = np.zeros(n + 1, dtype=bool)
    ok[np.unique(lab[mask & (prob > hi)])] = True
    ok[0] = False
    return ok[lab]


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

        def cam(mascaras):
            return [recursive_path_refine(m, p, CAMINHO, valid=s.fov).mask
                    for m, p, s in zip(mascaras, probs, amostras)]

        configs: dict[str, list[np.ndarray]] = {}
        configs["baseline 0.50"] = [p > 0.5 for p in probs]
        configs["caminho"] = cam(configs["baseline 0.50"])
        for lo in (0.3, 0.4, 0.5):
            for hi in (0.8, 0.9, 0.95):
                h = [histerese(p, lo, hi) for p in probs]
                configs[f"H {lo:.2f}/{hi:.2f}"] = h
                configs[f"H {lo:.2f}/{hi:.2f} -> caminho"] = cam(h)
        for hi in (0.8, 0.9, 0.95):
            configs[f"caminho -> semente {hi:.2f}"] = [
                poda_semente(m, p, hi) for m, p in zip(configs["caminho"], probs)]

        for cfg, mascaras in configs.items():
            ms = pd.DataFrame([{**medir(m, s.mask),
                                "alcance": evaluate_graph(m, r)["pairs_reachable"]}
                               for m, s, r in zip(mascaras, amostras, refs)])
            linhas.append({"rede": nome, "config": cfg, **ms.mean().to_dict()})
        print(f"{nome}: {len(configs)} configurações", flush=True)

    df = pd.DataFrame(linhas)
    anterior = pd.read_csv(ROOT / "results" / "explora_classicas_dca1_val.csv")
    out = ROOT / "results" / "explora_combinacoes_dca1_val.csv"
    df.to_csv(out, index=False)

    for nome, _, _ in REDES:
        a = anterior[anterior.rede == nome]
        lim = a[a.config.str.startswith("limiar")]
        melhor_lim = lim.loc[lim.dice.idxmax()]
        pod = a[a.config.str.startswith("poda")]
        melhor_poda = pod.loc[pod.dice.idxmax()]
        d = df[df.rede == nome].sort_values("dice", ascending=False)
        print(f"\n=== {nome} ===  melhor limiar: {melhor_lim.config} Dice {melhor_lim.dice:.4f} "
              f"clDice {melhor_lim.cldice:.4f}  |  melhor poda: {melhor_poda.config} "
              f"Dice {melhor_poda.dice:.4f}")
        print(f"{'config':<28}{'Dice':>8}{'Δ lim':>8}{'clDice':>8}{'Δ lim':>8}{'prec':>7}"
              f"{'revoc':>7}{'alcance':>9}{'cobert':>8}{'comp':>6}")
        for _, r in d.iterrows():
            print(f"{r.config:<28}{r.dice:8.4f}{r.dice - melhor_lim.dice:+8.4f}{r.cldice:8.4f}"
                  f"{r.cldice - melhor_lim.cldice:+8.4f}{r.precisao:7.3f}{r.revocacao:7.3f}"
                  f"{r.alcance:9.4f}{r.cobertura:8.4f}{r.componentes:6.1f}")
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
