"""Frangi + limiar — o extremo fraco do leque, sem treino nenhum.

Escolhido como primeiro `Segmenter` por três razões:

1. **Não treina.** Destrava as Fases 3 a 5 sem depender da decisão sobre GPU
   (ADR 0001, D2) nem sobre protocolo de split (ADR 0002).
2. **Tem linhagem.** O ELEMENT usa exatamente a resposta do Frangi para selecionar
   seeds — "a maior componente conexa da resposta do Frangi". Então este
   segmentador não é peso morto: reaparece na Fase 4.
3. **É genuinamente fraco.** Produz segmentação fragmentada em vaso fino e de
   baixo contraste, que é precisamente o regime onde a hipótese deste trabalho
   prevê maior ganho da recursão.

## Polaridade

Em angiografia coronária por raios-X o contraste absorve radiação, então o vaso
aparece **mais escuro** que o fundo. Verificado no DCA1: intensidade média de 109
no vaso contra 131 no fundo, com o vaso mais escuro em 123 das 134 imagens. Daí
`black_ridges=True` como padrão.

As 11 imagens em que a média se inverte são de contraste muito fraco; não
justificam mudar o padrão, mas explicam parte da cauda ruim de desempenho.

## Escolha das escalas — e o que ela revela

Medido no ground truth do DCA1 pela transformada de distância: raio mediano do
vaso 1.8 px (largura ~3.6 px), raio no p99 de 6.0 px. A teoria sugeriria σ ≈ 2.

Empiricamente, porém (14 imagens, melhor limiar global por configuração):

| sigmas | Dice |
|---|---|
| 1–4 | 0.327 |
| 2–4 | 0.536 |
| **3–5** | **0.569** |
| 4–6 | 0.557 |

**Incluir σ = 1 derruba o Dice de 0.53 para 0.33.** Em imagens de contraste tão
baixo, a escala fina responde majoritariamente a ruído; como a resposta é
normalizada pelo máximo global, um único pico de ruído comprime toda a escala
útil e inutiliza qualquer limiar.

O σ ótimo ficar acima do previsto pela largura do vaso tem consequência direta
para esta dissertação: o baseline clássico compra robustez a ruído **abrindo mão
justamente dos vasos mais finos**. Ou seja, sua falha característica é perder
ramos delgados e fragmentar a árvore — que é exatamente o defeito que a
conectividade recursiva se propõe a corrigir. O extremo fraco do leque falha do
jeito certo para este trabalho.

**Ressalva metodológica**: estes parâmetros foram escolhidos observando imagens do
próprio conjunto avaliado. Enquanto o ADR 0002 não definir os splits, tratar
0.57 como *teto* do Frangi, não como resultado de teste.
"""

from __future__ import annotations

import numpy as np
from skimage.filters import frangi

from .base import Segmenter

__all__ = ["FrangiSegmenter"]


class FrangiSegmenter(Segmenter):
    """Filtro de vesselness de Frangi, normalizado para [0, 1].

    Devolve mapa de probabilidade, não máscara — a binarização é do chamador,
    conforme o contrato em `base.py`. Isso importa aqui mais que em outros
    segmentadores: a resposta do Frangi não tem escala absoluta, e o limiar é
    justamente o parâmetro que define se este baseline é fraco ou muito fraco.
    """

    tier = "classical"

    def __init__(
        self,
        *,
        sigmas: tuple[float, ...] = (3.0, 4.0, 5.0),
        black_ridges: bool = True,
        alpha: float = 0.5,
        beta: float = 0.5,
        gamma: float | None = None,
        name: str = "frangi",
    ):
        self.sigmas = tuple(sigmas)
        self.black_ridges = black_ridges
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.name = name

    def predict(self, image: np.ndarray) -> np.ndarray:
        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 2:
            raise ValueError(f"esperava imagem 2D, recebi ndim={img.ndim}")

        kwargs: dict = {
            "sigmas": self.sigmas,
            "black_ridges": self.black_ridges,
            "alpha": self.alpha,
            "beta": self.beta,
        }
        if self.gamma is not None:
            kwargs["gamma"] = self.gamma

        resp = frangi(img, **kwargs).astype(np.float32)

        # A resposta do Frangi não tem escala absoluta e varia ordens de grandeza
        # entre imagens. Normalizar por imagem é o que torna um limiar único
        # aplicável ao dataset inteiro.
        #
        # Custo dessa escolha, relevante para a Fase 3: a saída passa a ter máximo
        # exatamente 1.0 em *toda* imagem, inclusive numa que não contenha vaso
        # algum. O mapa não é uma probabilidade calibrada, e o valor 1.0 não
        # significa confiança. Ao recombinar A = M + alfa*C, portanto, alfa modula
        # uma resposta relativa, não uma certeza — o que é mais um motivo para
        # ajustar alfa por dataset, como o R3C também concluiu.
        peak = float(resp.max())
        if peak <= 0:
            return np.zeros_like(resp)
        return resp / peak

    def __repr__(self) -> str:
        return (
            f"FrangiSegmenter(sigmas={self.sigmas}, black_ridges={self.black_ridges}, "
            f"alpha={self.alpha}, beta={self.beta})"
        )
