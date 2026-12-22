"""Métricas de sobreposição — Dice.

Dice é a métrica de referência da área, mas é *volumétrica*: ela conta pixels e é
cega à estrutura. Duas predições que erram o mesmo número de pixels têm o mesmo
Dice, mesmo que uma parta um vaso ao meio e a outra apenas desbaste a borda.

Essa cegueira é justamente o motivo de este trabalho existir, e é por isso que
Dice aparece aqui sempre acompanhada de clDice e do erro de Betti. Ver
tests/test_metrics.py::test_dice_e_cego_a_desconexao.
"""

from __future__ import annotations

import numpy as np

from ._common import check_pair, safe_ratio

__all__ = ["dice", "iou", "precision_recall"]


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Coeficiente de Dice: 2|P ∩ G| / (|P| + |G|).

    Retorna 1.0 quando ambas as máscaras são vazias.
    """
    p, g = check_pair(pred, gt)
    inter = np.count_nonzero(p & g)
    return safe_ratio(2 * inter, np.count_nonzero(p) + np.count_nonzero(g))


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """Intersection over Union (Jaccard)."""
    p, g = check_pair(pred, gt)
    inter = np.count_nonzero(p & g)
    return safe_ratio(inter, np.count_nonzero(p | g))


def precision_recall(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Precisão e recall em nível de pixel.

    Úteis para diagnosticar a recursão: o modo de falha do R3C global é
    **recall sobe, precisão desaba** — ele conecta o que faltava e, junto,
    inventa estrutura. Reportar os dois separadamente torna esse efeito visível,
    coisa que o Dice sozinho esconde ao fundir ambos num número só.
    """
    p, g = check_pair(pred, gt)
    tp = np.count_nonzero(p & g)
    return (
        safe_ratio(tp, np.count_nonzero(p)),
        safe_ratio(tp, np.count_nonzero(g)),
    )
