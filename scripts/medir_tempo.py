"""Tempo de execução do método, por etapa, nas oito combinações de rede e conjunto.

    python scripts/medir_tempo.py                # tudo
    python scripts/medir_tempo.py --limit 3      # conferência rápida

Mede, por imagem, a inferência da rede (com pré e pós-processamento, até o mapa em numpy),
a religação (`recursive_path_refine`) e a poda por semente, com a configuração congelada
da dissertação (max_gap 25, custo médio 0,85, direção 0,6, semente 0,95). Não escolhe nada
e não calcula métricas. A primeira imagem de cada rede é processada cinco vezes antes da
medição, para que a inicialização da GPU não entre no tempo, e a rede roda numa passada
separada da religação.

Saída: results/tempo_execucao.csv (uma linha por imagem) e o resumo no terminal.
"""

from __future__ import annotations

import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402

CAMINHO = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
SEMENTE = 0.95


def ids_de_teste(dataset: str, ds: PairedDataset) -> list[str]:
    arq = ROOT / "configs" / "datasets" / f"{dataset}_splits.yaml"
    if arq.exists():
        with arq.open(encoding="utf-8") as fh:
            return [str(i) for i in yaml.safe_load(fh)["test"]]
    return list(ds.ids)


def combinacoes():
    """(rede, conjunto, fábrica do segmentador, ids) nas oito combinações do artigo."""
    from sr3c.segmenters.externos import DeepSASegmenter, FRUNetSegmenter
    from sr3c.segmenters.unet import UNetSegmenter

    ck = ROOT / "experiments" / "checkpoints"
    unets = [("weak U-Net", "unet_fraca.pt", 8), ("intermediate U-Net", "unet_dca1.pt", 16),
             ("strong U-Net", "unet_forte.pt", 24)]
    for dataset in ("dca1", "xcad"):
        ds = PairedDataset(dataset)
        ids = ids_de_teste(dataset, ds)
        for nome, arq, base in unets:
            yield nome, dataset, ds, (lambda a=arq, b=base: UNetSegmenter(ck / a, base=b)), ids

    ds = PairedDataset("dca1")
    ids = [str(i) for i in range(101, 135)]
    pilha = np.stack([ds[i].image for i in ids])
    yield ("FR-UNet", "dca1", ds,
           (lambda m=pilha.mean(), d=pilha.std(ddof=1): FRUNetSegmenter(m, d)), ids)

    ds = PairedDataset("xcad")
    yield "DeepSA", "xcad", ds, DeepSASegmenter, list(ds.ids)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    import torch

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "sem GPU"
    print(f"CPU: {platform.processor()} | GPU: {gpu} | torch {torch.__version__}", flush=True)

    linhas = []
    for rede, dataset, ds, fabrica, ids in combinacoes():
        if args.limit:
            ids = ids[: args.limit]
        seg = fabrica()
        amostras = [ds[i] for i in ids]
        for _ in range(5):  # aquecimento
            seg.predict(amostras[0].image)
        # A rede roda numa passada só, sem a religação intercalada: num notebook, a GPU
        # reduz a frequência durante as pausas em que a CPU trabalha.
        probs, t_rede = [], []
        for s in amostras:
            t0 = time.perf_counter()
            probs.append(seg.predict(s.image) * s.fov)
            t_rede.append(time.perf_counter() - t0)
        for s, prob, tr in zip(amostras, probs, t_rede):
            t1 = time.perf_counter()
            b = prob > 0.5
            res = recursive_path_refine(b, prob, CAMINHO, valid=s.fov)
            t2 = time.perf_counter()
            seed_prune(res.mask, prob, SEMENTE)
            t3 = time.perf_counter()
            linhas.append({"rede": rede, "dataset": dataset, "id": s.id,
                           "altura": s.image.shape[0], "largura": s.image.shape[1],
                           "t_rede": tr, "t_religacao": t2 - t1, "t_poda": t3 - t2,
                           "iteracoes": res.n_iters,
                           "aceitos": sum(1 for l in res.links if l.aceito)})
        d = pd.DataFrame([l for l in linhas if l["rede"] == rede and l["dataset"] == dataset])
        print(f"{rede:<20}{dataset:<6}{len(d):4d} imgs  rede {d.t_rede.mean():.3f}s  "
              f"religação {d.t_religacao.mean():.3f}±{d.t_religacao.std():.3f}s "
              f"(mediana {d.t_religacao.median():.3f})  poda {d.t_poda.mean():.4f}s", flush=True)
        del seg
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    df = pd.DataFrame(linhas)
    out = ROOT / "results" / ("tempo_execucao.csv" if not args.limit else "tempo_execucao_teste.csv")
    df.to_csv(out, index=False)
    print(f"\nsalvo: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
