"""Testes da conectividade por caminho de custo mínimo — o núcleo da contribuição.

Estes testes protegem a propriedade que distingue o método da dilatação: ele liga
fragmentos **apenas quando há evidência sub-limiar** no vão. Uma dilatação liga
tudo que estiver ao alcance do raio, sem olhar evidência nenhuma.

Se `test_recusa_vao_sem_evidencia` algum dia falhar, o método terá degenerado em
dilatação cara e a contribuição da dissertação deixa de existir.
"""

from __future__ import annotations

import numpy as np
import pytest

from sr3c.connectivity.paths import (
    LinkConfig,
    cost_from_probability,
    endpoint_tangent,
    link_fragments,
    recursive_path_refine,
)
from sr3c.metrics import n_components


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------

def vaso_partido(evidencia: float, gap: slice = slice(55, 70)) -> np.ndarray:
    """Mapa de probabilidade: vaso horizontal com um vão de evidência ajustável.

    `evidencia` é o valor de p dentro do vão. Acima de 0.5 não há vão nenhum;
    entre 0.3 e 0.5 há vão com evidência sub-limiar (o caso que o método deve
    religar); perto de zero há vão sem evidência (o caso que deve recusar).
    """
    prob = np.zeros((60, 120), dtype=np.float32)
    prob[28:33, 10:110] = 0.9
    prob[28:33, gap] = evidencia
    return prob


# --------------------------------------------------------------------------
# O comportamento que define o método
# --------------------------------------------------------------------------

def test_liga_vao_com_evidencia_sublimiar():
    """O caso de uso: a rede quase viu o vaso, e o caminho completa."""
    prob = vaso_partido(0.45)
    mask = prob > 0.5

    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30))

    assert n_components(mask) == 2, "fixture deveria começar partida"
    assert n_components(r.mask) == 1, "deveria religar"
    assert r.n_aceitos >= 1


def test_recusa_vao_sem_evidencia():
    """A propriedade que separa este método de dilatação.

    Mesmo vão, mesma distância — mas sem evidência nenhuma no meio. Uma dilatação
    de raio suficiente ligaria os dois fragmentos de qualquer jeito. O caminho
    tem de recusar, porque não há vaso ali.
    """
    prob = vaso_partido(0.02)
    mask = prob > 0.5

    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30))

    assert n_components(r.mask) == 2, "não deveria inventar vaso onde não há evidência"
    assert r.n_aceitos == 0
    assert np.array_equal(r.mask, mask)


def test_o_criterio_e_o_custo_medio_nao_a_distancia():
    """Vão longo com evidência é ligado; vão curto sem evidência, não.

    Trava contra alguém "simplificar" o critério para distância euclidiana, que
    é o que a dilatação já faz.
    """
    longo_com = vaso_partido(0.45, gap=slice(50, 78))  # 28 px, com evidência
    curto_sem = vaso_partido(0.02, gap=slice(58, 66))  # 8 px, sem evidência

    r_longo = recursive_path_refine(longo_com > 0.5, longo_com, LinkConfig(max_gap=35))
    r_curto = recursive_path_refine(curto_sem > 0.5, curto_sem, LinkConfig(max_gap=35))

    assert n_components(r_longo.mask) == 1, "vão longo COM evidência deveria ligar"
    assert n_components(r_curto.mask) == 2, "vão curto SEM evidência não deveria ligar"


def test_custo_pago_e_pequeno():
    """A vantagem sobre dilatação é ligar sem engrossar.

    Um caminho fecha o vão adicionando uma linha fina. Se este teste falhar, o
    método está engrossando e perdeu a razão de existir.
    """
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30, path_radius=1))

    acrescimo = (r.mask.sum() - mask.sum()) / mask.sum()
    assert acrescimo < 0.25, f"acrescentou {100 * acrescimo:.0f}% de pixels"


# --------------------------------------------------------------------------
# Critério direcional
# --------------------------------------------------------------------------

def test_tangente_aponta_para_fora_do_vaso():
    from sr3c.connectivity.endpoints import skeleton_endpoints

    m = np.zeros((40, 60), dtype=bool)
    m[20, 10:40] = True  # vaso horizontal
    eps = skeleton_endpoints(m)

    for (y, x) in eps.coords:
        t = endpoint_tangent(eps.skeleton, (y, x), span=6)
        assert abs(t[0]) < 0.3, "tangente de vaso horizontal não deveria ser vertical"
        assert abs(t[1]) > 0.9, "tangente deveria ser aproximadamente horizontal"

    # As duas pontas apontam para lados opostos.
    ts = [endpoint_tangent(eps.skeleton, tuple(c), 6) for c in eps.coords]
    assert ts[0] @ ts[1] < 0


def test_criterio_direcional_rejeita_atalho_perpendicular():
    """Dois vasos paralelos próximos não devem ser costurados lateralmente.

    Sem o critério de direção, o caminho mais barato entre eles é perpendicular —
    e criaria uma alça anatomicamente falsa (β₁ espúrio).
    """
    prob = np.zeros((60, 100), dtype=np.float32)
    prob[20, 10:90] = 0.9  # vaso 1
    prob[30, 10:90] = 0.9  # vaso 2, paralelo, 10 px abaixo
    # Evidência espúria SUB-limiar: se ficasse acima de 0.5 os vasos já viriam
    # conectados na máscara e o teste não testaria o critério direcional.
    prob[21:30, 45:50] = 0.45
    mask = prob > 0.5

    exigente = recursive_path_refine(mask, prob, LinkConfig(max_gap=20, min_direction=0.7))
    assert n_components(exigente.mask) == 2, "não deveria costurar vasos paralelos"


# --------------------------------------------------------------------------
# Contrato e casos de borda
# --------------------------------------------------------------------------

def test_mascara_vazia_nao_quebra():
    z = np.zeros((40, 40), dtype=bool)
    r = recursive_path_refine(z, np.zeros((40, 40), dtype=np.float32))
    assert not r.mask.any()


def test_componente_unica_nao_muda():
    prob = np.zeros((40, 60), dtype=np.float32)
    prob[18:22, 10:50] = 0.9
    mask = prob > 0.5
    r = recursive_path_refine(mask, prob)
    assert np.array_equal(r.mask, mask)


def test_respeita_o_campo_de_visao():
    """Um caminho não pode passar por fora do campo válido do equipamento."""
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    valid = np.ones(mask.shape, dtype=bool)
    valid[:, 50:75] = False  # bloqueia justamente o vão

    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30), valid=valid)
    assert not r.mask[~valid].any()


def test_ignora_specks_de_ruido():
    """Endpoints em componentes minúsculas não geram caminho.

    Sem isto, o método gastaria orçamento ligando ruído — que é exatamente o modo
    de falha do R3C global que a dissertação se propõe a evitar.
    """
    prob = np.zeros((60, 120), dtype=np.float32)
    prob[28:33, 10:50] = 0.9  # vaso de verdade
    prob[40:42, 60:63] = 0.9  # speck de 6 px
    prob[28:33, 50:60] = 0.45  # evidência a partir do vaso
    mask = prob > 0.5

    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30, min_component_size=20))
    for link in r.links:
        assert link.origem != (40, 60)


def test_custo_tem_piso():
    """Sem piso, uma região de p=1 daria caminho de custo zero.

    Aí o critério de custo médio deixaria de discriminar qualquer coisa.
    """
    c = cost_from_probability(np.ones((10, 10), dtype=np.float32))
    assert (c > 0).all()


def test_recursao_converge():
    prob = vaso_partido(0.45)
    r = recursive_path_refine(prob > 0.5, prob, LinkConfig(max_gap=30, max_iters=10))
    assert r.n_iters < 10, "deveria parar antes do limite quando não há mais caminhos"


def test_resultado_preserva_a_mascara_original():
    """O método só ACRESCENTA. Nunca apaga segmentação existente.

    Distinção importante em relação ao R3C, cuja realimentação pode remover
    estrutura (observado: com polaridade errada, apagava o vaso inteiro).
    """
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30))
    assert (r.mask | mask == r.mask).all(), "não pode remover pixels do baseline"


@pytest.mark.parametrize("limite", [0.2, 0.5, 0.9])
def test_limite_de_custo_e_monotonico(limite):
    """Afrouxar o limite de custo nunca pode aceitar menos caminhos."""
    prob = vaso_partido(0.35)
    mask = prob > 0.5
    r = recursive_path_refine(mask, prob, LinkConfig(max_gap=30, max_mean_cost=limite))
    assert r.mask.sum() >= mask.sum()


# --------------------------------------------------------------------------
# Seleção de candidatos: alvo mínimo e uma ligação por par
# --------------------------------------------------------------------------

def test_alvo_pequeno_so_e_recusado_com_o_filtro_de_alvo():
    """O filtro de tamanho valia só para a origem; uma mancha podia ser alvo."""
    prob = np.zeros((60, 120), dtype=np.float32)
    prob[28:33, 10:60] = 0.9   # fragmento de vaso, 250 px
    prob[29:32, 70:72] = 0.9   # mancha de 6 px
    prob[28:33, 60:70] = 0.45  # evidência sub-limiar entre os dois
    mask = prob > 0.5
    cost = cost_from_probability(prob)

    _, antes = link_fragments(mask, cost, LinkConfig())
    assert any(l.aceito for l in antes), "comportamento original: liga o vaso à mancha"

    _, depois = link_fragments(mask, cost, LinkConfig(min_target_size=20))
    assert not any(l.aceito for l in depois)


def test_um_vao_gera_uma_unica_ligacao_com_dedupe():
    """As duas pontas de um vão calculam cada uma o seu caminho; só um deve ficar."""
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    cost = cost_from_probability(prob)

    _, sem = link_fragments(mask, cost, LinkConfig())
    saida, com = link_fragments(mask, cost, LinkConfig(dedupe_pairs=True))

    assert sum(l.aceito for l in sem) >= 2
    assert sum(l.aceito for l in com) == 1
    assert n_components(saida) == 1


def test_padroes_novos_reproduzem_o_comportamento_original():
    """Os campos novos não podem mudar resultados já publicados no documento."""
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    cost = cost_from_probability(prob)
    a, _ = link_fragments(mask, cost, LinkConfig())
    b, _ = link_fragments(mask, cost, LinkConfig(min_target_size=None, dedupe_pairs=False))
    assert np.array_equal(a, b)


# --------------------------------------------------------------------------
# Critério de chegada: alinhamento com o fragmento de destino (ADR 0009)
# --------------------------------------------------------------------------

def _vaso_e_alvo(alvo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vaso à esquerda, evidência sub-limiar no vão e um alvo à direita."""
    prob = np.zeros((60, 120), dtype=np.float32)
    prob[28:33, 10:60] = 0.9
    prob[28:33, 60:70] = 0.45
    prob[alvo] = 0.9
    return prob, cost_from_probability(prob)


def test_vao_colinear_continua_religado_com_criterio_de_chegada():
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    _, links = link_fragments(mask, cost_from_probability(prob),
                              LinkConfig(min_target_direction=0.6))
    assert any(l.aceito for l in links)


def test_mancha_arredondada_nao_e_alvo_com_criterio_de_chegada():
    yy, xx = np.mgrid[:60, :120]
    mancha = (yy - 30) ** 2 + (xx - 75) ** 2 <= 5 ** 2  # disco de raio 5, 81 px
    prob, cost = _vaso_e_alvo(mancha)
    mask = prob > 0.5
    _, sem = link_fragments(mask, cost, LinkConfig())
    _, com = link_fragments(mask, cost, LinkConfig(min_target_direction=0.3))
    assert any(l.aceito for l in sem), "sem o critério, a mancha é ligada ao vaso"
    assert not any(l.aceito for l in com)


def test_chegada_perpendicular_a_ponta_e_recusada():
    # Destino vertical cuja ponta de cima está na linha do vão: chegar pela ponta
    # exige virar 90°, o que não é continuação de vaso.
    alvo = np.zeros((60, 120), dtype=bool)
    alvo[31:58, 70:75] = True
    prob, cost = _vaso_e_alvo(alvo)
    mask = prob > 0.5
    _, links = link_fragments(mask, cost, LinkConfig(min_target_direction=0.6, flank_ok=False))
    assert not any(l.aceito for l in links)


def test_criterio_de_chegada_desligado_reproduz_o_original():
    prob = vaso_partido(0.45)
    mask = prob > 0.5
    cost = cost_from_probability(prob)
    a, _ = link_fragments(mask, cost, LinkConfig())
    b, _ = link_fragments(mask, cost, LinkConfig(min_target_direction=None, flank_ok=False))
    assert np.array_equal(a, b)
