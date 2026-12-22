"""Números de Betti e erro topológico.

Em 2D, para uma máscara binária:

    β₀ = número de componentes conexas
    β₁ = número de buracos (laços)

Calculados via característica de Euler, χ = β₀ − β₁, o que dá β₁ = β₀ − χ. Contar
buracos diretamente por rotulação do fundo exigiria tratar separadamente o fundo
que toca a borda da imagem; a rota por Euler evita esse caso especial.

## Convenção de conectividade — não é detalhe

Foreground usa **8-conectividade**. Isso não é preferência, é requisito para vaso
fino: uma linha diagonal de 1 pixel de largura, sob 4-conectividade, é contada
como N componentes isoladas em vez de uma. Verificado empiricamente — uma
diagonal de 8 pixels dá χ=1 (β₀=1) com 8-conectividade e χ=8 (β₀=8) com
4-conectividade.

Como angiografia coronária é composta justamente de estruturas finas e oblíquas,
4-conectividade produziria β₀ inflado e um erro de Betti dominado por artefato de
amostragem, não por fragmentação real.

Por dualidade de Jordan, o fundo fica implicitamente em 4-conectividade — que é o
par consistente, e é o que `euler_number(connectivity=2)` implementa.

## Interpretação no contexto deste trabalho

- **β₀ acima do ground truth** → segmentação fragmentada. É o que a conectividade
  recursiva deve reduzir; é a métrica-alvo da dissertação.
- **β₁ acima do ground truth** → laços espúrios. É o modo de falha da recursão
  global: ao engrossar e conectar indiscriminadamente, ela fecha alças que não
  existem. Se a recursão seletiva funcionar, deve melhorar β₀ sem piorar β₁ tanto
  quanto a global.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.measure import euler_number

from ._common import as_mask, check_pair

__all__ = ["betti_numbers", "betti_error", "n_components"]

#: 8-conectividade para o foreground. Ver discussão no docstring do módulo.
_STRUCT_8 = np.ones((3, 3), dtype=int)


def n_components(mask: np.ndarray) -> int:
    """β₀ — componentes conexas com 8-conectividade."""
    m = as_mask(mask)
    _, count = ndimage.label(m, structure=_STRUCT_8)
    return int(count)


def betti_numbers(mask: np.ndarray) -> tuple[int, int]:
    """Retorna (β₀, β₁) de uma máscara binária 2D."""
    m = as_mask(mask)
    if m.ndim != 2:
        raise ValueError(f"esperava imagem 2D, recebi ndim={m.ndim}")

    b0 = n_components(m)
    chi = int(euler_number(m, connectivity=2))
    b1 = b0 - chi
    return b0, b1


def betti_error(
    pred: np.ndarray, gt: np.ndarray, *, normalize: bool = False
) -> dict[str, float]:
    """Erro absoluto de número de Betti entre predição e ground truth.

    Retorna um dicionário com os erros separados e o total, porque agregar β₀ e β₁
    num número só apaga a distinção que mais interessa aqui: reconectar
    fragmentos (β₀) e inventar alças (β₁) são efeitos opostos, e a recursão global
    tende a fazer os dois ao mesmo tempo.

    `normalize=True` divide pelo valor do ground truth, útil para comparar imagens
    com árvores vasculares de complexidade muito diferente — uma imagem com 40
    ramos e outra com 5 não deveriam contribuir igualmente para uma média de erro
    absoluto.
    """
    p, g = check_pair(pred, gt)

    b0_p, b1_p = betti_numbers(p)
    b0_g, b1_g = betti_numbers(g)

    e0 = abs(b0_p - b0_g)
    e1 = abs(b1_p - b1_g)

    out: dict[str, float] = {
        "betti0_pred": float(b0_p),
        "betti1_pred": float(b1_p),
        "betti0_gt": float(b0_g),
        "betti1_gt": float(b1_g),
        "betti0_error": float(e0),
        "betti1_error": float(e1),
        "betti_error": float(e0 + e1),
    }

    if normalize:
        out["betti0_error_norm"] = e0 / b0_g if b0_g else float(e0)
        out["betti1_error_norm"] = e1 / b1_g if b1_g else float(e1)

    return out
