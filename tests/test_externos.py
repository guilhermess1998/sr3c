"""A checagem que antecede o carregamento de checkpoints de terceiros."""

import collections

import pytest

torch = pytest.importorskip("torch")

from sr3c.segmenters.externos import _carregar, _globais_do_pickle  # noqa: E402


class _Estranha:
    pass


def test_checkpoint_so_com_tensores_carrega(tmp_path):
    f = tmp_path / "ok.pt"
    torch.save({"netE": collections.OrderedDict(w=torch.ones(2))}, f)
    assert "torch._utils _rebuild_tensor_v2" in _globais_do_pickle(f)
    assert torch.equal(_carregar(f)["netE"]["w"], torch.ones(2))


def test_classe_inesperada_e_recusada(tmp_path):
    f = tmp_path / "ruim.pt"
    torch.save({"x": _Estranha()}, f)
    with pytest.raises(RuntimeError, match="inesperadas"):
        _carregar(f)
