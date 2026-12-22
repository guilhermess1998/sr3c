"""Testes da recursão de conectividade.

Usam um segmentador sintético e determinístico em vez do Frangi, para que o
comportamento do **laço** seja testado isoladamente do comportamento do filtro.
"""

from __future__ import annotations

import numpy as np
import pytest

from sr3c.connectivity.recursion import (
    RecursionConfig,
    recursive_refine,
)


class LimiarSimples:
    """f() de brinquedo **com contexto espacial**: suaviza antes de limiarizar.

    A suavização não é detalhe de conveniência — é requisito. Um classificador
    puramente pontual (`img < corte`) não pode propagar conectividade de jeito
    nenhum: escurecer um pixel vizinho não muda a decisão sobre o pixel do vão,
    porque a decisão não olha para o vizinho. A recursão do R3C só funciona com
    classificadores sensíveis a contexto.

    Verificado: com `f = (img < 0.5)` a recursão nunca atravessa um vão, para
    qualquer alfa. Com `f = (gaussian(img, 1.0) < 0.5)`, atravessa.
    """

    def __init__(self, corte: float = 0.5, sigma: float = 1.0):
        self.corte = corte
        self.sigma = sigma
        self.chamadas = 0

    def __call__(self, img: np.ndarray) -> np.ndarray:
        from scipy import ndimage

        self.chamadas += 1
        return (ndimage.gaussian_filter(img, self.sigma) < self.corte).astype(np.float32)


def _imagem_com_vao() -> np.ndarray:
    """Vaso escuro horizontal com um vão claro no meio."""
    img = np.full((40, 60), 0.9, dtype=np.float32)
    img[18:22, 5:55] = 0.2  # vaso
    img[18:22, 28:32] = 0.55  # vão: claro demais para o corte de 0.5
    return img


# --------------------------------------------------------------------------
# Contrato do laço
# --------------------------------------------------------------------------


def test_regiao_vazia_equivale_a_nao_recursar():
    """Com R = 0 não há realimentação: o resultado tem de ser exatamente C₀.

    É a trava que garante que a seletividade é de fato o *único* fator variando
    entre R3C global e SR3C — se este teste falhar, alguma coisa fora do termo de
    realimentação está mexendo no resultado.
    """
    img = _imagem_com_vao()
    seg = LimiarSimples()
    cfg = RecursionConfig(alpha=1.0, threshold=0.5, max_iters=10)

    r = recursive_refine(img, seg, cfg, region=np.zeros(img.shape, dtype=bool))

    assert np.array_equal(r.mask, r.initial_mask)
    assert r.stopped_by == "convergiu"


def test_alpha_zero_equivale_a_nao_recursar():
    img = _imagem_com_vao()
    cfg = RecursionConfig(alpha=0.0, threshold=0.5, max_iters=10)
    r = recursive_refine(img, LimiarSimples(), cfg)
    assert np.array_equal(r.mask, r.initial_mask)


def test_recursao_global_preenche_o_vao():
    """O caso que dá sentido ao método: religar um vaso interrompido.

    Note `use_skeleton=False` — ver `test_esqueleto_nao_religa` logo abaixo.
    """
    img = _imagem_com_vao()
    cfg = RecursionConfig(alpha=1.0, threshold=0.5, max_iters=10, use_skeleton=False)

    r = recursive_refine(img, LimiarSimples(), cfg)

    from sr3c.metrics import n_components

    assert n_components(r.initial_mask) == 2  # partido antes
    assert n_components(r.mask) == 1  # religado depois
    assert r.mask.sum() > r.initial_mask.sum()


def test_esqueleto_nao_religa():
    """Descoberta central da Fase 3, travada como regressão.

    A regularização por esqueleto do R3C (Seção III-B) foi projetada para
    impressão digital, onde as cristas são finas e o classificador (Gabor na
    frequência da crista) opera na mesma escala. Em angiografia com Frangi em
    sigma = 3..5, um esqueleto de 1 px é fino **demais** para o classificador
    responder: a realimentação injeta estrutura numa escala que f() não enxerga.

    Neste cenário sintético de vão único, com esqueleto a recursão converge em 2
    iterações sem religar nada — reproduzido tanto com este classificador de
    brinquedo quanto com o Frangi real, para vãos de 4, 8 e 14 px.

    RESSALVA IMPORTANTE: em imagem real o efeito é atenuado, não absoluto. No
    DCA1, a realimentação por esqueleto **melhora** a cobertura pela maior
    componente em +0.032, contra +0.108 da máscara cheia. Árvores vasculares reais
    têm ramificações, então seu esqueleto é bem mais rico que a linha única deste
    teste. A direção do efeito se confirma; a magnitude, não. Não citar este teste
    como evidência de que o esqueleto "não funciona" — ele funciona menos.

    Consequência para a dissertação: a escolha esqueleto-versus-máscara-cheia é um
    ponto de adaptação de domínio, não um detalhe de implementação, e precisa
    aparecer como tal no texto.
    """
    img = _imagem_com_vao()
    base = dict(alpha=1.0, threshold=0.5, max_iters=12)

    from sr3c.metrics import n_components

    com_skel = recursive_refine(img, LimiarSimples(), RecursionConfig(**base, use_skeleton=True))
    sem_skel = recursive_refine(img, LimiarSimples(), RecursionConfig(**base, use_skeleton=False))

    assert n_components(com_skel.mask) == 2, "esqueleto não deveria religar"
    assert n_components(sem_skel.mask) == 1, "máscara cheia deveria religar"


def test_polaridade_errada_nao_conecta():
    """Com polarity=+1 num vaso escuro, a recursão trabalha contra si mesma.

    Documenta a adaptação de domínio: o R3C original soma porque a estrutura de
    interesse foi invertida para ficar escura. Em angiografia o vaso já é escuro,
    então somar clarearia justamente a evidência que se quer reforçar.
    """
    img = _imagem_com_vao()
    base = dict(alpha=1.0, threshold=0.5, max_iters=10, use_skeleton=False)
    certa = RecursionConfig(**base, polarity=-1)
    errada = RecursionConfig(**base, polarity=+1)

    from sr3c.metrics import n_components

    r_certa = recursive_refine(img, LimiarSimples(), certa)
    r_errada = recursive_refine(img, LimiarSimples(), errada)

    # Polaridade correta: escurece o vaso previsto e religa a árvore.
    assert n_components(r_certa.mask) == 1
    assert r_certa.mask.sum() > r_certa.initial_mask.sum()

    # Polaridade invertida: clareia justamente a evidência de vaso, que some.
    # O efeito é mais destrutivo do que apenas "não religar" — a segmentação
    # colapsa, o que torna o erro fácil de detectar caso alguém mude o padrão.
    assert n_components(r_errada.mask) != 1
    assert r_errada.mask.sum() < r_errada.initial_mask.sum()


def test_polaridade_invalida_e_rejeitada():
    with pytest.raises(ValueError, match="polarity"):
        recursive_refine(
            _imagem_com_vao(), LimiarSimples(), RecursionConfig(polarity=0)
        )


# --------------------------------------------------------------------------
# Critério de parada
# --------------------------------------------------------------------------


def test_exige_duas_iteracoes_estaveis():
    """O R3C só encerra após `consecutive` iterações abaixo de epsilon."""
    img = _imagem_com_vao()
    seg = LimiarSimples()
    cfg = RecursionConfig(alpha=1.0, threshold=0.5, consecutive=2, max_iters=20)

    r = recursive_refine(img, seg, cfg)

    assert r.stopped_by == "convergiu"
    # As duas últimas variações têm de estar ambas abaixo de epsilon.
    assert len(r.deltas) >= 2
    assert all(d <= cfg.epsilon for d in r.deltas[-2:])


def test_minimo_de_tres_chamadas_ao_classificador():
    """R3C, Seção III-A: no melhor caso são 3 chamadas de f() por imagem.

    Custo relevante para o cronograma — a recursão multiplica o tempo de
    inferência, e é por isso que a GTX 1050 é um risco de projeto.
    """
    seg = LimiarSimples()
    recursive_refine(
        _imagem_com_vao(), seg, RecursionConfig(alpha=1.0, threshold=0.5, max_iters=20)
    )
    assert seg.chamadas >= 3


def test_respeita_max_iters():
    """Trava de segurança: um caso que oscila não pode rodar para sempre."""

    class Oscilante:
        def __init__(self):
            self.n = 0

        def __call__(self, img):
            self.n += 1
            out = np.zeros(img.shape, dtype=np.float32)
            # Alterna entre duas segmentações de tamanhos bem diferentes.
            if self.n % 2:
                out[10:30, 10:50] = 1.0
            else:
                out[10:15, 10:20] = 1.0
            return out

    r = recursive_refine(
        np.full((40, 60), 0.9, dtype=np.float32),
        Oscilante(),
        RecursionConfig(alpha=1.0, threshold=0.5, max_iters=5),
    )
    assert r.n_iters == 5
    assert r.stopped_by == "max_iters"


def test_fov_impede_realimentacao_fora_do_campo():
    """A recursão não pode se alimentar da moldura do equipamento."""
    img = _imagem_com_vao()
    valid = np.zeros(img.shape, dtype=bool)
    valid[10:30, 10:50] = True

    r = recursive_refine(
        img, LimiarSimples(), RecursionConfig(alpha=1.0, threshold=0.5), valid=valid
    )
    assert not r.mask[~valid].any()


# --------------------------------------------------------------------------
# Histórico
# --------------------------------------------------------------------------


def test_historico_e_coerente():
    img = _imagem_com_vao()
    cfg = RecursionConfig(alpha=1.0, threshold=0.5, max_iters=10)
    r = recursive_refine(img, LimiarSimples(), cfg, keep_history=True)

    assert len(r.masks) == r.n_iters + 1  # C0 mais uma por iteração
    assert len(r.sizes) == r.n_iters + 1
    assert len(r.deltas) == r.n_iters
    assert np.array_equal(r.masks[-1], r.mask)


def test_esqueleto_evita_engrossar():
    """Sem regularização por esqueleto a recursão alarga as estruturas (R3C III-B).

    O outro lado de `test_esqueleto_nao_religa`: o esqueleto de fato contém o
    crescimento, exatamente como o R3C descreve. O problema é que, neste domínio,
    ele contém *tanto* que não sobra efeito nenhum. É esse dilema — crescer e
    religar, ou não crescer e não religar — que a recursão seletiva se propõe a
    resolver, aplicando o crescimento só onde ele é necessário.
    """
    img = _imagem_com_vao()
    base = dict(alpha=1.0, threshold=0.5, max_iters=8)

    com = recursive_refine(img, LimiarSimples(), RecursionConfig(**base, use_skeleton=True))
    sem = recursive_refine(img, LimiarSimples(), RecursionConfig(**base, use_skeleton=False))

    assert com.mask.sum() <= sem.mask.sum()
