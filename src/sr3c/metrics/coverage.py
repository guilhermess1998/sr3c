"""Cobertura pela maior componente conexa — a métrica-título deste trabalho.

## Por que não basta o erro de β₀

Medido no baseline Frangi sobre o DCA1: β₀ previsto ≈ 39, contra 1.05 no ground
truth. Lido de forma ingênua, isso sugere uma árvore vascular estilhaçada em
quarenta pedaços. A decomposição dessas componentes conta outra história:

| | por imagem | tamanho médio |
|---|---|---|
| componentes que tocam o vaso real | 7.9 (18%) | 113 px |
| ruído puro, sem contato com vaso | 35.7 (82%) | 41 px |

**82% do β₀ é ruído de fundo.** Um método que apenas removesse specks reduziria
drasticamente o erro de β₀ sem religar coisa alguma — exibindo o mesmo ganho que
um método que de fato propaga conectividade. Apoiar a alegação central da
dissertação nesse número isolado seria frágil.

## A métrica proposta

`largest_component_coverage` = fração do vaso **real** coberta pela maior
componente conexa da **predição**.

Mede literalmente o que a conectividade promete: religar a árvore num objeto só.
No baseline, média 0.573 — cerca de 40% da árvore está separada do tronco
principal. Não é reduzível por denoising: apagar ruído não aumenta a cobertura do
vaso pela componente principal. E é diretamente interpretável para uma banca.

Convenção de "maior": maior **em número de pixels da predição**, não a que mais
cobre o ground truth. A segunda seria oráculo — escolheria a componente olhando a
resposta. A primeira é honesta e mais exigente: o método precisa fazer do vaso o
maior objeto da imagem, não apenas conter o vaso em algum lugar.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ._common import check_pair

__all__ = ["largest_component_coverage", "component_breakdown"]

_STRUCT_8 = np.ones((3, 3), dtype=int)


def largest_component_coverage(pred: np.ndarray, gt: np.ndarray) -> float:
    """Fração do ground truth coberta pela maior componente conexa da predição.

    Retorna 0.0 se a predição for vazia, e 1.0 se ambas forem vazias.
    """
    p, g = check_pair(pred, gt)

    gt_total = np.count_nonzero(g)
    if gt_total == 0:
        return 1.0 if np.count_nonzero(p) == 0 else 0.0
    if not p.any():
        return 0.0

    lab, n = ndimage.label(p, structure=_STRUCT_8)
    if n == 0:
        return 0.0

    sizes = ndimage.sum_labels(p, lab, index=range(1, n + 1))
    maior = lab == (1 + int(np.argmax(sizes)))
    return float(np.count_nonzero(maior & g) / gt_total)


def component_breakdown(pred: np.ndarray, gt: np.ndarray) -> dict[str, float]:
    """Separa as componentes previstas em "tocam o vaso" e "ruído puro".

    Diagnóstico essencial para interpretar qualquer variação de β₀: sem ele, não
    dá para saber se uma queda no número de componentes veio de religar vaso ou
    de limpar fundo. São efeitos diferentes e a dissertação precisa distingui-los.
    """
    p, g = check_pair(pred, gt)

    lab, n = ndimage.label(p, structure=_STRUCT_8)
    if n == 0:
        return {
            "n_components": 0.0,
            "n_touching_gt": 0.0,
            "n_noise": 0.0,
            "px_touching_gt": 0.0,
            "px_noise": 0.0,
            "noise_fraction": 0.0,
        }

    # Uma componente "toca" o vaso se tem qualquer interseção com o ground truth.
    labels_com_gt = np.unique(lab[g & p])
    labels_com_gt = labels_com_gt[labels_com_gt > 0]

    toca = np.isin(lab, labels_com_gt) & p
    ruido = p & ~toca

    n_toca = int(labels_com_gt.size)
    return {
        "n_components": float(n),
        "n_touching_gt": float(n_toca),
        "n_noise": float(n - n_toca),
        "px_touching_gt": float(np.count_nonzero(toca)),
        "px_noise": float(np.count_nonzero(ruido)),
        "noise_fraction": float((n - n_toca) / n),
    }
