"""Testes da avaliação por grafo da árvore vascular.

O teste que sustenta a tarefa subsequente é
`test_atalho_por_dilatacao_aparece_no_comprimento`: ele exige que a medida distinga
religar pela anatomia de religar por espessamento. Enquanto ele passar, o comprimento
geodésico entre marcos é capaz de flagrar a religação errada — que é exatamente o que a
alcançabilidade sozinha não vê.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from sr3c.eval.graph import (
    evaluate_graph,
    geodesic_from,
    reference_landmarks,
    skeleton_graph,
)


def arvore_t() -> np.ndarray:
    """Árvore em T: um tronco vertical e dois ramos horizontais.

    Três pontas — (10,50), (40,20), (40,80) — e uma bifurcação em (40,50).
    """
    m = np.zeros((100, 100), dtype=bool)
    m[10:41, 50] = True
    m[40, 20:81] = True
    return m


def test_grafo_da_arvore_em_t_tem_uma_bifurcacao_e_tres_pontas():
    g = skeleton_graph(arvore_t())
    assert g.n_bifurcations == 1
    assert g.n_tips == 3
    assert len(g.edges) == 3


def test_geodesica_respeita_a_estrutura_e_nao_a_linha_reta():
    m = arvore_t()
    d = geodesic_from(m, (10, 50))
    # Da ponta superior até a ponta esquerda: 30 px descendo + 30 px para a esquerda.
    assert d[40, 20] == pytest.approx(60, abs=1.5)
    # Em linha reta seriam ~42 px; a geodésica é obrigada a percorrer o vaso.
    assert np.hypot(40 - 10, 20 - 50) < 45
    # Fora da estrutura não há caminho.
    assert not np.isfinite(d[5, 5])


def test_predicao_perfeita_alcanca_todos_os_pares():
    gt = arvore_t()
    r = evaluate_graph(gt, gt)
    assert r["pairs_total"] == 6  # 4 marcos, C(4,2)
    assert r["lm_detected_frac"] == 1.0
    assert r["pairs_reachable"] == 1.0
    assert r["geo_rel_error_median"] == pytest.approx(0.0, abs=1e-9)
    assert r["geo_shortcut_frac"] == 0.0
    assert r["bifurcation_error"] == 0.0


def test_ruptura_derruba_a_alcancabilidade_sem_mexer_no_dice():
    gt = arvore_t()
    partida = gt.copy()
    partida[40, 30:36] = False  # rompe o ramo esquerdo

    r = evaluate_graph(partida, gt)
    # A ponta esquerda continua detectada (o fragmento existe), mas fica inacessível:
    # dos 6 pares, os 3 que a envolvem se perdem.
    assert r["lm_detected_frac"] == 1.0
    assert r["pairs_reachable"] == pytest.approx(0.5)


def test_religar_o_vao_restaura_a_alcancabilidade():
    gt = arvore_t()
    partida = gt.copy()
    partida[40, 30:36] = False
    religada = partida.copy()
    religada[40, 30:36] = True

    antes = evaluate_graph(partida, gt)
    depois = evaluate_graph(religada, gt)
    assert antes["pairs_reachable"] < depois["pairs_reachable"] == 1.0
    # Religando pela anatomia, o comprimento medido continua correto.
    assert depois["geo_rel_error_median"] == pytest.approx(0.0, abs=1e-9)
    assert depois["geo_shortcut_frac"] == 0.0


def escada() -> np.ndarray:
    """Dois ramos paralelos e próximos, unidos embaixo — um U estreito.

    Percorrer de uma ponta à outra exige descer, atravessar e subir. É a configuração
    em que a dilatação cria atalho: engrossando, os dois ramos se tocam no alto.
    """
    m = np.zeros((100, 100), dtype=bool)
    m[10:61, 50] = True
    m[10:61, 56] = True
    m[60, 50:57] = True
    return m


def test_atalho_por_dilatacao_aparece_no_comprimento():
    gt = escada()
    ref = reference_landmarks(gt)
    # As duas pontas de cima estão a 6 px uma da outra, mas a ~106 px pelo vaso.
    assert len(ref.landmarks) == 2
    (a, b) = ref.pairs[0]
    assert ref.gt_length[a, b] == pytest.approx(106, abs=3)

    dilatada = ndimage.binary_dilation(gt, np.ones((3, 3), bool), iterations=3)

    perfeita = evaluate_graph(gt, ref)
    atalhada = evaluate_graph(dilatada, ref)

    # As duas alcançam o par: a alcançabilidade sozinha não distingue as duas situações.
    assert perfeita["pairs_reachable"] == atalhada["pairs_reachable"] == 1.0

    # O comprimento distingue: a dilatação fundiu os ramos e encurtou o percurso.
    assert perfeita["geo_shortcut_frac"] == 0.0
    assert atalhada["geo_shortcut_frac"] == 1.0
    assert atalhada["geo_rel_error_median"] > 0.5


def test_marco_fora_da_tolerancia_conta_como_nao_detectado():
    gt = arvore_t()
    deslocada = np.zeros_like(gt)
    deslocada[10:41, 60] = True  # o mesmo tronco, 10 px ao lado
    deslocada[40, 30:91] = True

    r = evaluate_graph(deslocada, gt, tol=3)
    assert r["lm_detected_frac"] < 1.0
    # Entre os marcos que a predição de fato representa, ainda há caminho.
    assert r["pairs_reachable_detected"] == 1.0


def test_predicao_vazia_nao_quebra():
    gt = arvore_t()
    r = evaluate_graph(np.zeros_like(gt), gt)
    assert r["lm_detected_frac"] == 0.0
    assert r["pairs_reachable"] == 0.0
    assert np.isnan(r["geo_rel_error_median"])
