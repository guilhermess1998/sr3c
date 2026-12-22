"""Média das predições sobre as 8 transformações diedrais da imagem (ADR 0018).

Envolve qualquer `Segmenter`: rotações de 0°, 90°, 180° e 270°, com e sem espelhamento
horizontal. Cada mapa volta à orientação original antes da média, de modo que a saída
obedece ao mesmo contrato do segmentador envolvido.
"""

from __future__ import annotations

import numpy as np

from .base import Segmenter


class TTASegmenter(Segmenter):
    def __init__(self, base: Segmenter):
        self.base = base
        self.name = f"{base.name}+tta"
        self.tier = base.tier

    def predict(self, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=np.float32)
        soma = np.zeros(img.shape, dtype=np.float64)
        for espelho in (False, True):
            x = img[:, ::-1] if espelho else img
            for k in range(4):
                p = self.base.predict(np.ascontiguousarray(np.rot90(x, k)))
                p = np.rot90(p, -k)
                soma += p[:, ::-1] if espelho else p
        return (soma / 8).astype(np.float32)
