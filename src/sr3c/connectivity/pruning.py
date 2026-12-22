"""Poda de componentes: por tamanho, por semente de evidência e por histerese.

## Por que poda entra num trabalho sobre conectividade

O método por caminho só **acrescenta** pixels, e poucos (4,6% na rede fraca). Por isso
melhora a conectividade sem mover o Dice: o que limita o Dice na rede fraca é o ruído
que permanece na máscara, e o caminho não remove nada.

A poda completa o método pelo lado oposto. Depois que o caminho religou os fragmentos que
têm evidência para isso, o que continua isolado é, em sua maioria, ruído — e a decisão de
o que remover passa a usar a própria conectividade: uma componente fica se estiver ligada
a evidência forte.

## As três variantes

| função | fica na máscara |
|---|---|
| `size_prune(mask, s)` | componentes com pelo menos `s` pixels — o pós-processamento clássico |
| `seed_prune(mask, prob, hi)` | componentes que contêm algum pixel com `p > hi` |
| `hysteresis(prob, lo, hi)` | componentes de `p > lo` que contêm algum pixel com `p > hi` |

`seed_prune` sobre a máscara de limiar é exatamente a histerese com `lo` igual ao limiar.
A diferença que importa é a **ordem** em relação ao caminho:

- `hysteresis` e depois caminho: apaga fragmentos de vaso de baixa confiança antes que o
  caminho tenha a chance de religá-los;
- caminho e depois `seed_prune`: um fragmento religado passa a pertencer a uma componente
  que tem semente, e sobrevive. Só sai o que continuou isolado **e** sem evidência alta.

Medido na validação do DCA1 com a U-Net fraca (ADR 0008): a segunda ordem preserva
integralmente o ganho de alcançabilidade do caminho; a primeira perde parte dele.

## Por que semente, e não tamanho

As manchas de ruído têm probabilidade máxima menor que os fragmentos de vaso (mediana
0,75 contra 0,94 na rede fraca). Tamanho também separa, mas apaga os fragmentos distais
pequenos, que são justamente os ramos finos. Na validação, a poda por semente supera a
melhor poda por tamanho em Dice.

Todas usam 8-vizinhança, coerente com o resto do projeto. `skimage.filters.
apply_hysteresis_threshold` não serve aqui: rotula em 4-vizinhança, e um vaso diagonal
de 1 px viraria pixels soltos, cada um precisando da própria semente.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["size_prune", "seed_prune", "hysteresis"]

_K8 = np.ones((3, 3), dtype=int)


def _manter(lab: np.ndarray, n: int, rotulos: np.ndarray) -> np.ndarray:
    ok = np.zeros(n + 1, dtype=bool)
    ok[rotulos] = True
    ok[0] = False
    return ok[lab]


def size_prune(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove componentes com menos de `min_size` pixels."""
    m = np.asarray(mask, dtype=bool)
    lab, n = ndimage.label(m, structure=_K8)
    if n == 0:
        return m.copy()
    tam = np.bincount(lab.ravel())
    return _manter(lab, n, np.nonzero(tam >= min_size)[0])


def seed_prune(mask: np.ndarray, prob: np.ndarray, hi: float) -> np.ndarray:
    """Mantém só as componentes de `mask` que contêm algum pixel com `prob > hi`.

    Os pixels acrescentados por um caminho têm probabilidade baixa, mas pertencem à
    componente do fragmento religado — e, portanto, sobrevivem se ela tiver semente.
    """
    m = np.asarray(mask, dtype=bool)
    p = np.asarray(prob)
    if m.shape != p.shape:
        raise ValueError(f"formas incompatíveis: mask {m.shape} vs prob {p.shape}")
    lab, n = ndimage.label(m, structure=_K8)
    if n == 0:
        return m.copy()
    return _manter(lab, n, np.unique(lab[m & (p > hi)]))


def hysteresis(prob: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Componentes de `prob > lo` que contêm algum pixel com `prob > hi`."""
    if lo > hi:
        raise ValueError(f"lo ({lo}) não pode exceder hi ({hi})")
    p = np.asarray(prob)
    return seed_prune(p > lo, p, hi)
