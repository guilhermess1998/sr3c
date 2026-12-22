"""Recursão de conectividade — R3C global e SR3C seletivo, na mesma implementação.

Reprodução de Dall Agnol et al. (2025), *IEEE Access*, Seção III, adaptada para
angiografia coronária.

## O laço

    C₀ = f(M)
    A₀ = M ⊕ α·s(C₀)
    repetir:
        Cᵢ = f(Aᵢ₋₁)
        se d(Cᵢ, Cᵢ₋₁) ≤ ε  (por `consecutive` iterações seguidas):  devolver Cᵢ
        Aᵢ = Aᵢ₋₁ ⊕ α·s(Cᵢ)

com `d(Cᵢ, Cᵢ₋₁) = (|Cᵢ| − |Cᵢ₋₁|) / |Cᵢ|` e `s(·)` a esqueletização.

Dois pontos do algoritmo original que são fáceis de errar e foram seguidos à risca:

1. **A acumula, não é recomputado a partir de M.** O Algoritmo 2 do paper faz
   `A_novo ← A + α × Cᵢ`, e não `M + α × Cᵢ`. A imagem de trabalho vai somando
   realimentações a cada passo. É isso que faz a recursão saturar — e também o que
   permite que ela exploda, se α for alto.
2. **A parada exige `consecutive` iterações abaixo de ε** (o paper usa 2). Uma
   única iteração estável não basta.

## Adaptação de domínio: o sinal da recombinação

Esta é a mudança não-óbvia em relação ao R3C original. Em impressão digital, o
paper precisou **inverter as classes** para que a estrutura de interesse ficasse
escura antes de somar (Seção III-B, Figura 3).

Em angiografia coronária o contraste absorve raios-X e o vaso é **escuro** sobre
fundo claro — verificado no DCA1: 109 contra 131 de intensidade média. Somar
`+α·C` clarearia justamente os pixels que o classificador acredita serem vaso,
**enfraquecendo** a evidência a cada iteração e fazendo a recursão trabalhar
contra si mesma.

Por isso `polarity = -1` é o padrão aqui: `A = M − α·s(C)`, escurecendo o que foi
previsto como vaso e reforçando a evidência. Para domínios de estrutura clara,
usar `polarity = +1`.

## Escala da realimentação: esqueleto vs. máscara cheia

O R3C regulariza a recombinação com o **esqueleto** de C (Zhang-Suen, Seção
III-B), para impedir que a recursão engrosse as estruturas. Isso foi calibrado
para impressão digital, onde as cristas são finas e o classificador (Gabor na
frequência da crista) opera na mesma escala do esqueleto.

Em angiografia com Frangi em sigma = 3..5 há descasamento de escala: um esqueleto
de 1 px é fino demais para o classificador responder. Medido no DCA1 (30 imagens,
alfa = 0.25), em relação ao baseline sem recursão:

| realimentação | Dice | clDice | cobertura LCC | precisão | converge? |
|---|---|---|---|---|---|
| esqueleto | −0.045 | +0.016 | **+0.032** | −0.099 | sim, ~6 iterações |
| máscara cheia | −0.149 | −0.056 | **+0.108** | −0.238 | **não**, estoura max_iters |

O esqueleto contém o crescimento — tanto que quase anula o efeito. A máscara cheia
religa três vezes mais, mas **não converge**: em nenhuma imagem `d ≤ ε` se
estabiliza em 15 iterações; a segmentação simplesmente cresce sem parar. A
regularização por esqueleto é o que faz o R3C terminar.

Esse é exatamente o dilema — crescer e religar, ou não crescer e não religar — que
a recursão seletiva se propõe a resolver: aplicar o crescimento da máscara cheia,
mas só onde ele é necessário.

## Seletividade

`region` é a máscara R que decide **onde** a realimentação é injetada:

    A = M ⊕ α·(s(C) ⊙ R)

`region=None` equivale a R = 1 e reproduz o R3C global. A versão seletiva passa a
máscara construída a partir dos endpoints do esqueleto (Fase 4). Uma única
implementação serve aos dois experimentos, o que garante que a comparação
"global vs. seletivo" difira em exatamente uma variável — ver ADR 0001, D4.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from skimage.morphology import skeletonize

__all__ = ["RecursionConfig", "RecursionResult", "recursive_refine"]


@dataclass(frozen=True)
class RecursionConfig:
    """Parâmetros do laço recursivo."""

    #: Peso da realimentação. O R3C varre {5, 25, 50, 75, 100}%.
    alpha: float = 0.5
    #: Limiar de parada sobre a taxa de variação da segmentação (1% no paper).
    epsilon: float = 0.01
    #: Iterações consecutivas abaixo de epsilon exigidas para parar (2 no paper).
    consecutive: int = 2
    #: Limiar de binarização aplicado à saída do segmentador a cada iteração.
    threshold: float = 0.04
    #: Trava de segurança; o paper não define máximo.
    max_iters: int = 20
    #: -1 para estruturas escuras (angiografia), +1 para claras. Ver docstring.
    polarity: int = -1
    #: Regularização por esqueleto (Zhang-Suen). Sem ela a recursão engrossa os vasos.
    use_skeleton: bool = True


@dataclass
class RecursionResult:
    """Saída da recursão, com histórico suficiente para diagnóstico."""

    mask: np.ndarray
    n_iters: int
    stopped_by: str  # "convergiu" | "max_iters"
    deltas: list[float] = field(default_factory=list)
    sizes: list[int] = field(default_factory=list)
    masks: list[np.ndarray] = field(default_factory=list)

    @property
    def initial_mask(self) -> np.ndarray:
        """A segmentação de partida, C₀ — o baseline sem recursão."""
        return self.masks[0]


def _difference_rate(curr: np.ndarray, prev: np.ndarray) -> float:
    """d(Cᵢ, Cᵢ₋₁) = (|Cᵢ| − |Cᵢ₋₁|) / |Cᵢ|, Eq. 4 do R3C.

    Note que é **assinado**, como no paper: mede o percentual de segmentação
    *acrescentado*. Se a segmentação encolher, d fica negativo e a condição de
    parada dispara — comportamento herdado do original, e desejável, já que
    encolher também é sinal de que a recursão parou de agregar.
    """
    n_curr = int(np.count_nonzero(curr))
    if n_curr == 0:
        return 0.0
    return (n_curr - int(np.count_nonzero(prev))) / n_curr


def recursive_refine(
    image: np.ndarray,
    predict: Callable[[np.ndarray], np.ndarray],
    config: RecursionConfig | None = None,
    *,
    region: np.ndarray | None = None,
    valid: np.ndarray | None = None,
    keep_history: bool = False,
) -> RecursionResult:
    """Refina recursivamente a segmentação de `image`.

    Parameters
    ----------
    image
        Imagem em [0, 1], float, 2D.
    predict
        Função `f`: imagem -> mapa em [0, 1]. Tipicamente `Segmenter.predict`,
        opcionalmente já composta com a máscara de campo de visão.
    region
        Máscara R das regiões onde injetar a realimentação. `None` = global (R3C).
    valid
        Máscara de campo de visão; se dada, zera a predição fora dela em toda
        iteração, impedindo que a recursão se alimente da moldura do equipamento.
    keep_history
        Guardar todas as máscaras intermediárias. Útil para figuras e diagnóstico,
        custa memória.
    """
    cfg = config or RecursionConfig()

    img = np.asarray(image, dtype=np.float32)
    if img.ndim != 2:
        raise ValueError(f"esperava imagem 2D, recebi ndim={img.ndim}")
    if cfg.polarity not in (-1, 1):
        raise ValueError(f"polarity deve ser -1 ou +1, recebi {cfg.polarity}")

    def _binarize(prob: np.ndarray) -> np.ndarray:
        m = np.asarray(prob) > cfg.threshold
        return m & valid if valid is not None else m

    def _feedback(mask: np.ndarray) -> np.ndarray:
        """α · (s(C) ⊙ R), o termo somado à imagem de trabalho.

        `region` pode ser booleana ou **contínua em [0, 1]**. A variante contínua
        importa: uma máscara binária cria um degrau de intensidade ao longo do
        vaso na fronteira de R, e o Frangi lê esse degrau como blob (|λ₁| grande)
        e **suprime** a resposta ali. Medido no DCA1, a cobertura pela maior
        componente foi 0.081 com R binário, 0.199 com R suavizado em sigma = 3 e
        0.311 em sigma = 6 — o efeito é monotônico na suavidade da borda.

        Uma R suavizada por gaussiana faz a realimentação decair gradualmente e
        não introduz estrutura espúria.
        """
        contrib = (skeletonize(mask) if cfg.use_skeleton else mask).astype(np.float32)
        if region is not None:
            contrib = contrib * np.asarray(region, dtype=np.float32)
        return cfg.alpha * contrib

    # --- i = 0: predição inicial, sem critério de parada (R3C, Seção III-A) ---
    curr = _binarize(predict(img))
    work = np.clip(img + cfg.polarity * _feedback(curr), 0.0, 1.0)

    result = RecursionResult(
        mask=curr,
        n_iters=0,
        stopped_by="max_iters",
        deltas=[],
        sizes=[int(np.count_nonzero(curr))],
        masks=[curr.copy()] if keep_history else [curr.copy()],
    )

    estaveis = 0
    for it in range(1, cfg.max_iters + 1):
        prev = curr
        curr = _binarize(predict(work))

        d = _difference_rate(curr, prev)
        result.deltas.append(d)
        result.sizes.append(int(np.count_nonzero(curr)))
        if keep_history:
            result.masks.append(curr.copy())

        result.mask = curr
        result.n_iters = it

        if d <= cfg.epsilon:
            estaveis += 1
            if estaveis >= cfg.consecutive:
                result.stopped_by = "convergiu"
                break
        else:
            estaveis = 0

        work = np.clip(work + cfg.polarity * _feedback(curr), 0.0, 1.0)

    if not keep_history:
        result.masks = result.masks[:1]  # preserva só C₀, para comparação
    return result
