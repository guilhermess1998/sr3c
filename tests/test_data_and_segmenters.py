"""Testes do loader de dados e do segmentador clássico.

Os testes que tocam disco são pulados quando o dataset não está baixado, para que
a suíte continue rodando em máquina limpa. Os testes de polaridade e de contrato
do segmentador são sintéticos e sempre rodam — são eles que protegem contra o
erro mais caro possível aqui: inverter a polaridade e passar o projeto inteiro
segmentando fundo em vez de vaso.
"""

from __future__ import annotations

import numpy as np
import pytest

from sr3c.segmenters.frangi import FrangiSegmenter

# --------------------------------------------------------------------------
# Segmentador — sintético, sem depender de dados
# --------------------------------------------------------------------------


def _vaso_escuro(n: int = 81, sigma: float = 3.0) -> np.ndarray:
    """Vaso escuro sobre fundo claro — a polaridade da angiografia.

    ATENÇÃO ao "simplificar" esta fixture. O vaso precisa ter **comprimento
    finito e um pouco de ruído**; uma barra uniforme atravessando a imagem
    inteira é degenerada.

    Motivo: numa estrutura perfeitamente invariante ao longo do seu eixo, a
    segunda derivada nessa direção é exatamente zero, então λ₁ = 0. O termo de
    blobness do Frangi é r_b = |λ₁| / λ₂, que vira 0 independentemente do **sinal**
    de λ₂ — e o teste de polaridade é justamente o sinal de λ₂. Resultado: com
    barra uniforme, `black_ridges=True` e `False` devolvem resposta idêntica e o
    teste de polaridade não testa nada.

    Verificado: com barra uniforme as quatro combinações davam 8.6466e-01; com
    esta fixture, a discriminação é total (0.998 contra 0.000).
    """
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:n, 0:n]
    perfil = np.exp(-((y - n // 2) ** 2) / (2 * sigma**2))
    perfil = perfil * (x > n // 8) * (x < n - n // 8)  # comprimento finito
    ruido = rng.normal(0.0, 0.005, (n, n))
    return (0.8 - 0.5 * perfil + ruido).astype(np.float32)


def test_frangi_respeita_o_contrato_da_interface():
    seg = FrangiSegmenter()
    img = _vaso_escuro()
    out = seg.predict(img)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_frangi_detecta_vaso_escuro_e_nao_o_fundo():
    """Polaridade: em angiografia o contraste absorve raios-X, vaso fica escuro.

    Se este teste falhar, `black_ridges` está invertido e todo resultado do
    projeto estaria medindo fundo. É barato e protege contra um erro silencioso
    e devastador.
    """
    img = _vaso_escuro()
    resp = FrangiSegmenter().predict(img)

    meio = img.shape[0] // 2
    no_vaso = resp[meio, 20:60].mean()
    no_fundo = resp[5, 20:60].mean()

    assert no_vaso > no_fundo
    assert no_vaso > 0.5


def test_frangi_ignora_estrutura_de_polaridade_oposta():
    """Vaso CLARO sobre fundo escuro não deve responder com black_ridges=True.

    Garante que o filtro está de fato selecionando polaridade, e não apenas
    detectando "qualquer estrutura alongada". Em angiografia há estruturas claras
    (bordas de tecido, artefatos) que não são vaso.
    """
    escuro = _vaso_escuro()
    claro = (1.0 - escuro).astype(np.float32)  # inverte: vaso vira claro

    meio = claro.shape[0] // 2
    resp = FrangiSegmenter(black_ridges=True).predict(claro)
    assert resp[meio, 20:60].mean() < 0.1

    # ... e com o flag invertido, volta a responder.
    resp_inv = FrangiSegmenter(black_ridges=False).predict(claro)
    assert resp_inv[meio, 20:60].mean() > 0.5


def test_frangi_imagem_constante_devolve_zeros():
    """Resposta degenerada não pode virar NaN ao normalizar pelo máximo."""
    resp = FrangiSegmenter().predict(np.full((40, 40), 0.5, dtype=np.float32))
    assert np.all(resp == 0.0)
    assert not np.isnan(resp).any()


def test_frangi_rejeita_entrada_3d():
    with pytest.raises(ValueError, match="2D"):
        FrangiSegmenter().predict(np.zeros((10, 10, 3), dtype=np.float32))


# --------------------------------------------------------------------------
# Loader — pulado se o dataset não estiver em disco
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def dca1():
    from sr3c.data.dataset import PairedDataset

    try:
        return PairedDataset("dca1")
    except FileNotFoundError as exc:
        pytest.skip(f"DCA1 não baixado: {exc}")


def test_dca1_tem_134_pares(dca1):
    assert len(dca1) == 134


def test_dca1_amostra_respeita_contrato(dca1):
    s = dca1[0]
    assert s.image.dtype == np.float32
    assert 0.0 <= s.image.min() and s.image.max() <= 1.0
    assert s.mask.dtype == bool
    assert s.image.shape == s.mask.shape == (300, 300)


def test_dca1_normaliza_pelo_range_do_tipo_nao_da_imagem(dca1):
    """A normalização precisa ser por dtype, não por min/max da imagem.

    Normalizar por min/max mudaria o contraste de forma diferente em cada
    amostra, contaminando comparações entre imagens e interagindo de modo
    imprevisível com a recombinação A = M + alfa*C do R3C.
    """
    s = dca1[0]
    # A imagem 1 do DCA1 tem range [4, 201] em uint8; se estivesse normalizada
    # pelo range da própria imagem, o mínimo seria exatamente 0.0.
    assert s.image.min() > 0.0
    assert s.image.max() < 1.0


def test_dca1_ids_pareiam(dca1):
    for sid in ("1", "67", "134"):
        img_p, msk_p = dca1.paths(sid)
        assert img_p.exists() and msk_p.exists()


def test_fov_cobre_o_ground_truth(dca1):
    """A máscara de FOV não pode descartar vaso anotado.

    O padrão erode=2 foi escolhido como o maior valor em que nenhuma imagem
    perde mais de 1% do ground truth. Este teste é a trava: se alguém aumentar a
    erosão para melhorar o Dice, ele falha — porque aí o ganho viria de apagar
    anotação, não de remover artefato.
    """
    for i in range(0, 134, 7):
        s = dca1[i]
        perdido = (s.mask & ~s.fov).sum() / max(s.mask.sum(), 1)
        assert perdido <= 0.01, f"imagem {s.id}: FOV descarta {100 * perdido:.2f}% do GT"


def test_fov_e_menor_que_a_imagem_mas_nao_vazio(dca1):
    s = dca1[0]
    frac = s.fov.mean()
    assert 0.3 < frac < 1.0


def test_fov_degenerado_devolve_tudo_valido():
    """Imagem sem FOV circular não pode ser zerada por engano."""
    from sr3c.data.fov import field_of_view

    assert field_of_view(np.zeros((50, 50), dtype=np.float32)).all()
    assert field_of_view(np.full((50, 50), 0.5, dtype=np.float32)).any()


def test_dca1_gt_e_binario_apos_limiar(dca1):
    for i in (43, 65, 69):  # três dos cinco arquivos com valores intermediários
        s = dca1[i]
        assert s.mask.dtype == bool
        assert set(np.unique(s.mask).tolist()) <= {False, True}
