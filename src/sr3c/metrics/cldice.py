"""clDice — Dice centerline-aware (Shit et al., CVPR 2021).

Mede sobreposição entre esqueletos e volumes cruzados, em vez de volume contra
volume:

    Tprec(P, G) = |esqueleto(P) ∩ G| / |esqueleto(P)|   quanto do que previ está no vaso
    Tsens(P, G) = |esqueleto(G) ∩ P| / |esqueleto(G)|   quanto do vaso real eu cobri
    clDice      = 2 · Tprec · Tsens / (Tprec + Tsens)

Como o esqueleto é um conjunto muito menor que o volume, perder pixels que
pertencem à linha de centro custa proporcionalmente muito mais do que perder
pixels de borda. É essa assimetria que torna a métrica sensível a continuidade.

Limite honesto: clDice é *mais* sensível a rompimentos que o Dice, mas não é uma
métrica topológica. Um vaso partido ao meio ainda pode ter clDice alto se o
esqueleto perdido for curto. Quem detecta rompimento de forma categórica é o
número de Betti. As duas são complementares, não redundantes — é por isso que a
dissertação reporta ambas.
"""

from __future__ import annotations

import numpy as np
from skimage.morphology import skeletonize

from ._common import check_pair, safe_ratio

__all__ = ["cl_dice", "cl_precision_sensitivity"]


def cl_precision_sensitivity(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    """Retorna (Tprec, Tsens) separadamente.

    Vale reportar os dois na análise da recursão: Tsens subindo com Tprec caindo
    é a assinatura de "conectou, mas alucinando".
    """
    p, g = check_pair(pred, gt)

    skel_p = skeletonize(p)
    skel_g = skeletonize(g)

    tprec = safe_ratio(np.count_nonzero(skel_p & g), np.count_nonzero(skel_p))
    tsens = safe_ratio(np.count_nonzero(skel_g & p), np.count_nonzero(skel_g))
    return tprec, tsens


def cl_dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """clDice — média harmônica de Tprec e Tsens."""
    tprec, tsens = cl_precision_sensitivity(pred, gt)
    if tprec + tsens == 0:
        # Ambos zero: nada previsto que caia no vaso e nada do vaso coberto.
        # Concordância só existe se as duas máscaras forem vazias, e nesse caso
        # safe_ratio já teria devolvido 1.0 para ambos.
        return 0.0
    return float(2 * tprec * tsens / (tprec + tsens))
