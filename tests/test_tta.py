import numpy as np

from sr3c.segmenters.base import Segmenter
from sr3c.segmenters.tta import TTASegmenter


class _Identidade(Segmenter):
    name = "id"

    def predict(self, image):
        return np.asarray(image, dtype=np.float32)


class _LinhaZero(Segmenter):
    """Responde 1 só na primeira linha: não é invariante a nenhuma transformação."""

    name = "linha"

    def predict(self, image):
        p = np.zeros_like(image, dtype=np.float32)
        p[0] = 1
        return p


def test_segmentador_equivariante_nao_muda():
    img = np.random.default_rng(0).random((12, 12)).astype(np.float32)
    np.testing.assert_allclose(TTASegmenter(_Identidade()).predict(img), img, atol=1e-6)


def test_media_volta_a_orientacao_original():
    p = TTASegmenter(_LinhaZero()).predict(np.zeros((6, 6), np.float32))
    # cada lado da imagem recebe a linha em 2 das 8 vistas
    np.testing.assert_allclose(p[0, 1:-1], 0.25)
    np.testing.assert_allclose(p[2:4, 2:4], 0.0)
    assert p.shape == (6, 6)
