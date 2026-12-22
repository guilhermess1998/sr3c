"""Métricas de avaliação: sobreposição, continuidade e topologia.

As três se complementam e nenhuma sozinha sustenta a tese:

| métrica | mede | cega a |
|---|---|---|
| Dice | sobreposição de volume | estrutura — não distingue borda desbastada de vaso partido |
| clDice | continuidade da linha de centro | rompimentos curtos |
| Betti | topologia (fragmentos, laços) | quão errada é a forma, desde que a topologia bata |

Uso típico:

    from sr3c.metrics import evaluate
    linha = evaluate(pred_mask, gt_mask)     # dict pronto para virar linha de DataFrame
"""

from __future__ import annotations

import numpy as np

from ._common import as_mask, check_pair, safe_ratio
from .cldice import cl_dice, cl_precision_sensitivity
from .coverage import component_breakdown, largest_component_coverage
from .overlap import dice, iou, precision_recall
from .topology import betti_error, betti_numbers, n_components

__all__ = [
    "as_mask",
    "check_pair",
    "safe_ratio",
    "dice",
    "iou",
    "precision_recall",
    "cl_dice",
    "cl_precision_sensitivity",
    "betti_numbers",
    "betti_error",
    "n_components",
    "largest_component_coverage",
    "component_breakdown",
    "evaluate",
]


def evaluate(
    pred: np.ndarray, gt: np.ndarray, *, normalize_betti: bool = True
) -> dict[str, float]:
    """Calcula todas as métricas de uma vez e devolve um dicionário plano.

    Formato pensado para virar linha de `pandas.DataFrame` direto, de modo que
    toda tabela da dissertação saia da mesma função e não haja risco de uma
    tabela usar uma definição de Dice e outra tabela usar outra.
    """
    p, g = check_pair(pred, gt)

    prec, rec = precision_recall(p, g)
    tprec, tsens = cl_precision_sensitivity(p, g)

    out: dict[str, float] = {
        "dice": dice(p, g),
        "iou": iou(p, g),
        "precision": prec,
        "recall": rec,
        "cldice": cl_dice(p, g),
        "cl_precision": tprec,
        "cl_sensitivity": tsens,
        # Métrica-título: ver docstring de coverage.py para por que ela, e não o
        # erro de beta0 sozinho, sustenta a alegação central do trabalho.
        "lcc_coverage": largest_component_coverage(p, g),
    }
    out.update(betti_error(p, g, normalize=normalize_betti))
    out.update(component_breakdown(p, g))
    return out
