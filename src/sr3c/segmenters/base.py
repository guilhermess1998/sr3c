"""A interface que todo o resto do projeto depende.

Esta é a peça arquitetural central. A recursão — global ou seletiva — precisa
poder **re-executar** o classificador sobre uma imagem modificada `A = M + α·C`.
Isso significa que não basta ter as máscaras publicadas de um método: é preciso
ter inferência executável.

    "não precisa retreinar"  ≠  "não precisa re-executar"

Consequência prática para o leque de redes: todo método que entrar na comparação
tem de implementar `Segmenter.predict`. Um Dice publicado num paper, sem código ou
pesos rodáveis, não serve como base para o refinamento — serve no máximo como
número de referência na revisão de literatura.

Contrato:
  - entrada: imagem em tons de cinza, float32, já normalizada em [0, 1], shape (H, W)
  - saída:   mapa de probabilidade float32 em [0, 1], shape (H, W), mesma resolução

A binarização é responsabilidade de quem chama, não do segmentador, para que o
limiar seja um parâmetro controlado do experimento e não fique escondido dentro
de cada método.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class Segmenter(ABC):
    """Um classificador binário de pixels re-executável — o `f()` do R3C."""

    #: Nome curto usado em configs, nomes de arquivo e tabelas de resultado.
    name: str = "unnamed"

    #: Posição esperada no leque fraco→forte. Só documental; não afeta execução.
    tier: str = "unknown"  # "classical" | "weak" | "medium" | "strong"

    @abstractmethod
    def predict(self, image: np.ndarray) -> np.ndarray:
        """Segmenta uma imagem. Ver contrato no docstring do módulo."""

    def predict_batch(self, images: list[np.ndarray]) -> list[np.ndarray]:
        """Sobrescrever quando houver ganho real de batching na GPU.

        A recursão faz no mínimo 3 chamadas por imagem (R3C, Sec. III-A), então
        o custo de inferência multiplica. Em GPU pequena isso é o gargalo.
        """
        return [self.predict(im) for im in images]

    def __repr__(self) -> str:
        return f"{type(self).__name__}(name={self.name!r}, tier={self.tier!r})"
