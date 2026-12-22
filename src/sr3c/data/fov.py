"""Máscara de campo de visão (FOV) do angiograma.

Angiografia por raios-X é adquirida através de um intensificador de imagem
circular. Fora dele a imagem é escura, e a **fronteira** desse círculo é uma
borda alongada e de alto contraste — ou seja, exatamente o que um filtro de
vesselness foi construído para realçar.

Medido no DCA1: **24,2% de todos os falsos positivos** do baseline Frangi ficam
fora do campo de visão. Não são erro de segmentação de vaso, são o filtro
detectando a moldura do equipamento.

## Quanto erodir

Erodir mais remove mais artefato de borda, mas começa a apagar vaso real:

| erosão | % do GT descartado (média) | pior imagem | imgs com > 1% perdido |
|---|---|---|---|
| 0 px | 0.000 | 0.00 | 0/45 |
| **2 px** | **0.233** | **0.97** | **0/45** |
| 4 px | 0.614 | 2.13 | 10/45 |
| 6 px | 1.090 | 3.88 | 22/45 |
| 10 px | 2.384 | 7.96 | 30/45 |

O Dice continua subindo até erosões grandes (0.637 com 2 px, 0.649 com 10 px),
mas a partir de 4 px o ganho vem de **apagar anotação real** em vez de remover
artefato. Isso melhoraria a métrica sem melhorar a segmentação — maquiagem, não
resultado.

Padrão adotado: **2 px**, o maior valor em que nenhuma imagem perde mais de 1% do
ground truth.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

__all__ = ["field_of_view"]


def field_of_view(
    image: np.ndarray, *, threshold: float = 0.06, erode: int = 2
) -> np.ndarray:
    """Máscara booleana da região válida da imagem.

    `image` deve estar em [0, 1]. Regiões abaixo de `threshold` são consideradas
    fora do intensificador; buracos internos são preenchidos para que estruturas
    escuras *dentro* do campo (o próprio vaso, que é escuro) não sejam recortadas.

    Se a detecção falhar e produzir máscara vazia — imagem sem FOV circular
    visível, por exemplo — devolve tudo `True`, para nunca zerar uma imagem
    inteira por engano.
    """
    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"esperava imagem 2D, recebi ndim={img.ndim}")

    mask = ndimage.binary_fill_holes(img > threshold)
    if mask is None or not mask.any():
        return np.ones(img.shape, dtype=bool)

    if erode > 0:
        mask = ndimage.binary_erosion(mask, np.ones((3, 3), bool), iterations=erode)

    if not mask.any():  # erosão agressiva demais para esta imagem
        return np.ones(img.shape, dtype=bool)

    return mask.astype(bool)
