"""Controles pareados em pixels para o refinamento (ADR 0019).

O controle de dilatação original (`dil_match` em `scripts/run_graph_test.py`) só dilata
por iterações inteiras e fica com a iteração cujo total chega mais perto do alvo. Como o
caminho acrescenta 1 % a 5 % de pixels e uma única iteração 3×3 acrescenta muito mais, o
mais perto era sempre **zero** iterações: o controle repetia a máscara inicial.

`dilatacao_exata` gasta exatamente o mesmo orçamento: dilata enquanto cabe e, no anel em
que o orçamento se esgota, fica com os pixels de maior probabilidade. Escolher pelo `p`
torna o controle mais forte, não mais fraco: ele usa a mesma evidência que o caminho usa,
só que sem trajeto.

`limiar_pareado` é o controle de limiar de `run_graph_test.py`, trazido para cá sem
mudança, para que os dois controles fiquem no mesmo lugar.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["dilatacao_exata", "limiar_pareado"]

_C8 = ndimage.generate_binary_structure(2, 2)


def dilatacao_exata(base: np.ndarray, alvo: int, prob: np.ndarray,
                    fov: np.ndarray | None = None) -> np.ndarray:
    """Dilata `base` até ter exatamente `alvo` pixels (ou o máximo possível no FOV)."""
    m = np.asarray(base, dtype=bool).copy()
    valido = np.ones_like(m) if fov is None else np.asarray(fov, dtype=bool)
    m &= valido
    while int(m.sum()) < alvo:
        d = ndimage.binary_dilation(m, _C8) & valido
        anel = d & ~m
        falta = alvo - int(m.sum())
        if not anel.any():
            break
        if int(anel.sum()) <= falta:
            m = d
            continue
        ys, xs = np.nonzero(anel)
        # Maior p primeiro; empate resolvido pela ordem de varredura, que é determinística.
        ordem = np.argsort(-prob[ys, xs], kind="stable")[:falta]
        m[ys[ordem], xs[ordem]] = True
        break
    return m


def limiar_pareado(prob: np.ndarray, alvo: int, t0: float,
                   fov: np.ndarray | None = None) -> np.ndarray:
    """Baixa o limiar até o total de pixels mais próximo de `alvo`, por posto."""
    valido = np.ones(prob.shape, bool) if fov is None else np.asarray(fov, dtype=bool)
    base = (prob > t0) & valido
    if alvo <= int(base.sum()):
        return base
    valores = np.sort(prob[valido])[::-1]
    t = valores[min(alvo, valores.size) - 1]
    return (prob >= t) & valido
