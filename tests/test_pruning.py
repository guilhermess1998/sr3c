"""Testes da poda de componentes.

O teste central é `test_fragmento_religado_sobrevive_a_poda_por_semente`: ele trava a
propriedade que justifica a ordem caminho → poda. Um fragmento de baixa confiança, sem
semente própria, precisa sobreviver se o caminho o ligou a uma componente que tem
semente — senão a poda desfaria exatamente o que o caminho acabou de religar.
"""

from __future__ import annotations

import numpy as np
import pytest

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine
from sr3c.connectivity.pruning import hysteresis, seed_prune, size_prune
from sr3c.metrics import n_components


def cena() -> np.ndarray:
    """Um vaso confiante, um fragmento fraco no seu prolongamento e uma mancha de ruído.

    - vaso:      p = 0.97, colunas 10 a 50
    - vão:       p = 0.45, colunas 50 a 60 (evidência sub-limiar)
    - fragmento: p = 0.70, colunas 60 a 100 — acima do limiar, mas sem semente forte
    - mancha:    p = 0.65, isolada, longe de tudo
    """
    p = np.zeros((80, 120), dtype=np.float32)
    p[28:33, 10:50] = 0.97
    p[28:33, 50:60] = 0.45
    p[28:33, 60:100] = 0.70
    p[60:64, 90:96] = 0.65
    return p


def test_poda_por_tamanho_remove_so_as_pequenas():
    m = cena() > 0.5
    podada = size_prune(m, 50)
    assert n_components(m) == 3
    assert n_components(podada) == 2  # a mancha de 24 px sai
    assert not podada[60:64, 90:96].any()


def test_poda_por_semente_remove_o_que_nao_tem_evidencia_forte():
    p = cena()
    podada = seed_prune(p > 0.5, p, 0.9)
    # Só o vaso tem pixel acima de 0.9: fragmento e mancha saem.
    assert n_components(podada) == 1
    assert podada[30, 20] and not podada[30, 80] and not podada[62, 92]


def test_fragmento_religado_sobrevive_a_poda_por_semente():
    p = cena()
    base = p > 0.5
    religada = recursive_path_refine(base, p, LinkConfig(max_mean_cost=0.75)).mask
    assert religada[30, 55], "o caminho deve atravessar o vão de evidência sub-limiar"

    podada = seed_prune(religada, p, 0.9)
    # O fragmento fraco ficou ligado ao vaso confiante e sobrevive; a mancha, não.
    assert podada[30, 80]
    assert not podada[62, 92]
    assert n_components(podada) == 1


def test_histerese_e_poda_por_semente_sobre_o_limiar_baixo():
    p = cena()
    assert np.array_equal(hysteresis(p, 0.5, 0.9), seed_prune(p > 0.5, p, 0.9))


def test_histerese_cresce_pelo_que_esta_conectado():
    p = cena()
    h = hysteresis(p, 0.4, 0.9)
    # Com lo abaixo da evidência do vão, a histerese atravessa o vão e alcança o fragmento.
    assert h[30, 55] and h[30, 80]
    assert not h[62, 92]


def test_histerese_usa_8_vizinhanca():
    p = np.zeros((20, 20), dtype=np.float32)
    for i in range(3, 15):
        p[i, i] = 0.6  # diagonal fina, sem semente
    p[2, 2] = 0.95     # semente na ponta
    h = hysteresis(p, 0.5, 0.9)
    assert h[14, 14], "em 4-vizinhança a diagonal seria partida e perderia a semente"


def test_parametros_invalidos():
    p = cena()
    with pytest.raises(ValueError):
        hysteresis(p, 0.9, 0.5)
    with pytest.raises(ValueError):
        seed_prune(p > 0.5, p[:10], 0.9)
