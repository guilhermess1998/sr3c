"""Testes das métricas.

O teste que dá sentido a todos os outros é `test_dice_e_cego_a_desconexao`: ele
constrói duas predições com **exatamente o mesmo Dice** e mostra que só clDice e
Betti distinguem a que rompeu o vaso da que apenas desbastou a borda.

Se esse teste algum dia falhar, a premissa metodológica da dissertação — que
métricas topológicas capturam algo que o Dice não captura — deixa de estar
verificada no código.
"""

from __future__ import annotations

import numpy as np
import pytest

from sr3c.metrics import (
    as_mask,
    betti_numbers,
    betti_error,
    cl_dice,
    dice,
    evaluate,
    iou,
    n_components,
    precision_recall,
)


# --------------------------------------------------------------------------
# Fixtures sintéticas
# --------------------------------------------------------------------------

def barra(h: int = 7, w: int = 100, pad: int = 10) -> np.ndarray:
    """Vaso reto e espesso: h px de largura, w px de comprimento."""
    img = np.zeros((h + 2 * pad, w + 2 * pad), dtype=bool)
    img[pad : pad + h, pad : pad + w] = True
    return img


# --------------------------------------------------------------------------
# Casos triviais
# --------------------------------------------------------------------------

def test_identidade():
    g = barra()
    m = evaluate(g, g)
    assert m["dice"] == pytest.approx(1.0)
    assert m["iou"] == pytest.approx(1.0)
    assert m["cldice"] == pytest.approx(1.0)
    assert m["betti_error"] == 0.0


def test_vazio_com_vazio_e_perfeito():
    z = np.zeros((20, 20), dtype=bool)
    assert dice(z, z) == pytest.approx(1.0)
    assert iou(z, z) == pytest.approx(1.0)


def test_predicao_vazia_contra_gt_nao_vazio():
    g = barra()
    z = np.zeros_like(g)
    assert dice(z, g) == pytest.approx(0.0)
    assert cl_dice(z, g) == pytest.approx(0.0)


def test_disjuntos():
    a = np.zeros((20, 40), dtype=bool)
    b = np.zeros((20, 40), dtype=bool)
    a[5:15, 2:10] = True
    b[5:15, 25:35] = True
    assert dice(a, b) == pytest.approx(0.0)


def test_dice_valor_conhecido():
    # 100 px previstos, 100 no gt, 50 de interseção -> 2*50/200 = 0.5
    g = np.zeros((30, 30), dtype=bool)
    p = np.zeros((30, 30), dtype=bool)
    g[0, :] = True
    g[1, :] = True          # 60 px
    p[1, :] = True
    p[2, :] = True          # 60 px, interseccao 30
    assert dice(p, g) == pytest.approx(2 * 30 / 120)


# --------------------------------------------------------------------------
# Convenções topológicas
# --------------------------------------------------------------------------

def test_betti_quadrado_cheio():
    img = np.zeros((20, 20), dtype=bool)
    img[5:15, 5:15] = True
    assert betti_numbers(img) == (1, 0)


def test_betti_anel():
    img = np.zeros((20, 20), dtype=bool)
    img[5:15, 5:15] = True
    img[8:12, 8:12] = False
    assert betti_numbers(img) == (1, 1)


def test_betti_dois_blobs():
    img = np.zeros((20, 30), dtype=bool)
    img[5:15, 2:10] = True
    img[5:15, 18:26] = True
    assert betti_numbers(img) == (2, 0)


def test_diagonal_fina_exige_8_conectividade():
    """Uma diagonal de 1 px é UM vaso, não N pixels soltos.

    Este é o motivo de o módulo fixar 8-conectividade no foreground: sob
    4-conectividade esta mesma imagem daria β₀ = 8, e o erro de Betti em
    angiografia — cheia de estruturas finas e oblíquas — passaria a ser dominado
    por artefato de amostragem em vez de fragmentação real.
    """
    img = np.zeros((12, 12), dtype=bool)
    for i in range(8):
        img[i + 1, i + 1] = True
    assert n_components(img) == 1
    assert betti_numbers(img) == (1, 0)


# --------------------------------------------------------------------------
# O teste central
# --------------------------------------------------------------------------

def test_dice_e_cego_a_desconexao():
    """Mesmo Dice, topologias opostas.

    Duas predições removem **exatamente 35 pixels** do mesmo vaso:
      - `cortada`: uma seção transversal no meio  -> parte o vaso em dois
      - `raspada`: uma tira ao longo da borda     -> vaso segue inteiro

    Dice não consegue separar as duas. clDice e Betti conseguem. É esta
    diferença que a dissertação se propõe a explorar.
    """
    gt = barra(h=7, w=100, pad=10)

    cortada = gt.copy()
    cortada[10:17, 60:65] = False          # 7 x 5 = 35 px, secção transversal

    raspada = gt.copy()
    raspada[10, 20:55] = False             # 1 x 35 = 35 px, borda superior

    assert np.count_nonzero(cortada) == np.count_nonzero(raspada)

    d_cort = dice(cortada, gt)
    d_rasp = dice(raspada, gt)
    cl_cort = cl_dice(cortada, gt)
    cl_rasp = cl_dice(raspada, gt)
    b_cort = betti_error(cortada, gt)
    b_rasp = betti_error(raspada, gt)

    # 1. Dice é literalmente idêntico — não há informação nele para distinguir.
    assert d_cort == pytest.approx(d_rasp)
    # ... e permanece alto nos dois casos, apesar de um deles ter rompido o vaso.
    assert d_cort > 0.94

    # 2. clDice separa: romper a linha de centro custa mais que desbastar borda.
    assert cl_cort < cl_rasp

    # 3. Betti é categórico: o vaso cortado virou duas componentes.
    assert b_cort["betti0_pred"] == 2
    assert b_rasp["betti0_pred"] == 1
    assert b_cort["betti0_error"] == 1
    assert b_rasp["betti0_error"] == 0


def test_recursao_que_inventa_alca_e_penalizada_em_betti1():
    """Modo de falha da recursão global: fechar um laço que não existe.

    Dice sobe (mais pixels corretos na maior parte), mas β₁ passa de 0 para 1.
    Sem a métrica topológica, esse efeito passaria despercebido.
    """
    gt = np.zeros((40, 40), dtype=bool)
    gt[10:14, 5:35] = True                 # vaso horizontal
    gt[10:30, 5:9] = True                  # ramo vertical descendo à esquerda

    # Predição que, além do vaso, conecta as duas pontas criando uma alça.
    alucinada = gt.copy()
    alucinada[26:30, 5:35] = True          # ramo inferior espúrio
    alucinada[10:30, 31:35] = True         # fecha o retângulo

    assert betti_numbers(gt)[1] == 0
    assert betti_numbers(alucinada)[1] == 1
    assert betti_error(alucinada, gt)["betti1_error"] == 1


def test_precision_recall_expoe_conectar_alucinando():
    """A assinatura de "conectou, mas inventou": recall sobe, precisão cai."""
    gt = barra()
    conservadora = gt.copy()
    conservadora[10:17, 60:65] = False           # perde pedaço do vaso

    agressiva = gt.copy()
    agressiva[17:24, 10:110] = True              # cobre o gt inteiro e extrapola

    p_cons, r_cons = precision_recall(conservadora, gt)
    p_agr, r_agr = precision_recall(agressiva, gt)

    assert r_agr > r_cons        # recall subiu
    assert p_agr < p_cons        # precisão caiu


# --------------------------------------------------------------------------
# Robustez da entrada
# --------------------------------------------------------------------------

def test_mascara_0_255_e_aceita():
    g = (barra() * 255).astype(np.uint8)
    p = (barra() * 255).astype(np.uint8)
    assert dice(p, g) == pytest.approx(1.0)


def test_mapa_de_probabilidade_e_rejeitado():
    """Um float em [0,1] chegando aqui é bug, não entrada válida.

    Sem esta guarda, `> 0` converteria silenciosamente e inflaria toda métrica de
    sobreposição — erro que não gera exceção e sobrevive até a defesa.
    """
    rng = np.random.default_rng(0)
    prob = rng.random((20, 20))
    with pytest.raises(ValueError, match="binária"):
        as_mask(prob)


def test_formas_incompativeis():
    with pytest.raises(ValueError, match="formas incompatíveis"):
        dice(np.zeros((10, 10), bool), np.zeros((10, 11), bool))


def test_evaluate_devolve_dict_plano():
    gt = barra()
    m = evaluate(gt, gt)
    assert all(isinstance(v, float) for v in m.values())
    for chave in ("dice", "cldice", "betti_error", "precision", "recall"):
        assert chave in m
