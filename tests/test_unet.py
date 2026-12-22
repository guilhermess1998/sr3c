"""Testes da U-Net e do split.

Os testes que exigem torch são pulados automaticamente quando ele não está
instalado — as Fases 1 a 4 não dependem de torch, e a suíte precisa continuar
verde numa máquina limpa.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

torch = pytest.importorskip("torch", reason="torch não instalado — ver docs/notes/environment.md")


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------


def test_split_e_particao_valida():
    """O split precisa cobrir 1..134 sem sobreposição e sem faltas.

    Vazamento entre treino e teste é o erro mais caro possível numa dissertação:
    infla todo resultado e só costuma ser descoberto na defesa.
    """
    with (ROOT / "configs" / "datasets" / "dca1_splits.yaml").open(encoding="utf-8") as fh:
        sp = yaml.safe_load(fh)

    tr, va, te = set(sp["train"]), set(sp["val"]), set(sp["test"])

    assert not (tr & va), "vazamento treino/val"
    assert not (tr & te), "vazamento treino/teste"
    assert not (va & te), "vazamento val/teste"
    assert tr | va | te == set(range(1, 135)), "split não cobre todas as 134 imagens"
    assert len(tr) == sp["n_train"] and len(va) == sp["n_val"] and len(te) == sp["n_test"]


# --------------------------------------------------------------------------
# Arquitetura
# --------------------------------------------------------------------------


def test_unet_preserva_resolucao():
    from sr3c.segmenters.unet import build_unet

    m = build_unet(base=8, depth=3)
    x = torch.randn(2, 1, 64, 64)
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 1, 64, 64)


def test_unet_cabe_no_orcamento_de_memoria():
    """A GTX 1050 tem 4 GB. Uma rede grande demais não é opção neste projeto."""
    from sr3c.segmenters.unet import build_unet

    n = sum(p.numel() for p in build_unet(base=16, depth=4).parameters())
    assert n < 2_000_000, f"{n} parâmetros é grande demais para 4 GB com folga"


def test_segmenter_respeita_contrato_da_interface():
    """Mesmo contrato do FrangiSegmenter: 2D float32 em [0,1] -> [0,1]."""
    from sr3c.segmenters.unet import UNetSegmenter

    seg = UNetSegmenter(device="cpu", base=8, depth=3)
    img = np.random.default_rng(0).random((300, 300)).astype(np.float32)
    out = seg.predict(img)

    assert out.shape == img.shape
    assert out.dtype == np.float32
    assert out.min() >= 0.0 and out.max() <= 1.0


def test_segmenter_aceita_resolucao_nao_multipla_de_16():
    """300x300 não é múltiplo de 16; o padding interno tem de resolver isso.

    Sem ele, o skip connection e o upsample divergem e o forward quebra — e 300
    é exatamente a resolução do DCA1.
    """
    from sr3c.segmenters.unet import UNetSegmenter

    seg = UNetSegmenter(device="cpu", base=8, depth=3)
    for shape in [(300, 300), (301, 297), (127, 65)]:
        out = seg.predict(np.zeros(shape, dtype=np.float32))
        assert out.shape == shape


def test_segmenter_rejeita_entrada_3d():
    from sr3c.segmenters.unet import UNetSegmenter

    seg = UNetSegmenter(device="cpu", base=8, depth=3)
    with pytest.raises(ValueError, match="2D"):
        seg.predict(np.zeros((32, 32, 3), dtype=np.float32))


def test_saida_e_sigmoide_calibrada_nao_normalizada_por_max():
    """Diferença crucial em relação ao FrangiSegmenter.

    O Frangi normaliza pelo máximo, então toda imagem sai com máximo exatamente
    1.0, mesmo sem vaso algum — o limiar não tem significado absoluto. A U-Net
    devolve sigmoide, então numa entrada sem estrutura a saída **não** precisa
    atingir 1.0. Isso torna o limiar estável entre imagens, condição bem mais
    saudável para a recombinação A = M - alfa*C.
    """
    from sr3c.segmenters.unet import UNetSegmenter

    seg = UNetSegmenter(device="cpu", base=8, depth=3)
    out = seg.predict(np.full((64, 64), 0.5, dtype=np.float32))
    assert out.max() < 1.0
