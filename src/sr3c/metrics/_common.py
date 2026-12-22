"""Validação e conversão compartilhadas pelas métricas.

Toda métrica deste pacote recebe máscaras booleanas de mesma forma. A binarização
acontece *antes*, e uma única vez, para que o limiar seja um parâmetro controlado do
experimento em vez de ficar escondido dentro de cada métrica.
"""

from __future__ import annotations

import numpy as np

__all__ = ["as_mask", "check_pair", "safe_ratio"]


def as_mask(x: np.ndarray) -> np.ndarray:
    """Converte para máscara booleana, rejeitando entradas ambíguas.

    Aceita array já booleano, ou inteiro/float contendo apenas dois valores
    distintos (tipicamente {0, 1} ou {0, 255}). Recusa qualquer coisa com mais de
    dois níveis: um mapa de probabilidade chegando aqui por engano seria
    silenciosamente convertido por `> 0`, o que inflaria toda métrica de
    sobreposição sem gerar erro. Esse é exatamente o tipo de bug que só aparece
    na defesa.
    """
    arr = np.asarray(x)

    if arr.dtype == bool:
        return arr

    uniq = np.unique(arr)
    if uniq.size > 2:
        raise ValueError(
            f"esperava máscara binária, recebi {uniq.size} valores distintos "
            f"(min={uniq.min()}, max={uniq.max()}). Binarize antes de chamar a métrica — "
            "ver gt_threshold em configs/datasets/*.yaml."
        )
    if uniq.size <= 1:
        # Máscara constante: tudo fundo ou tudo objeto. Válido, só precisa de
        # interpretação explícita.
        return arr.astype(bool)

    return arr > uniq.min()


def check_pair(pred: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Valida e converte um par (predição, ground truth)."""
    p, g = as_mask(pred), as_mask(gt)
    if p.shape != g.shape:
        raise ValueError(f"formas incompatíveis: pred {p.shape} vs gt {g.shape}")
    if p.ndim != 2:
        raise ValueError(f"esperava imagem 2D, recebi ndim={p.ndim}")
    return p, g


def safe_ratio(num: float, den: float) -> float:
    """num/den, com 0/0 = 1.0.

    Convenção: quando não há nada a acertar e nada foi previsto, a concordância é
    perfeita. Isso mantém Dice(vazio, vazio) = 1 em vez de NaN, que contaminaria
    qualquer média sobre o dataset.
    """
    if den == 0:
        return 1.0 if num == 0 else 0.0
    return float(num / den)
