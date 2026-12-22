"""U-Net compacta — a rede treinável mínima para o teste decisivo do ADR 0003.

Objetivo desta rede: **não** ser boa. É o veículo para responder à pergunta que o
ADR 0003 levantou —

> a recursão de conectividade supera o controle de dilatação casada em pixels
> quando o classificador é uma rede treinada, em vez de um filtro fixo?

O Frangi falhou nesse teste, e a hipótese é que um filtro fixo não tem como
propagar conectividade: ele não sabe o que é um vaso, só responde à geometria
local. Uma rede treinada, ao receber uma imagem em que o vaso foi reforçado, pode
completar a estrutura porque aprendeu como vasos se parecem.

## Restrições de projeto

A GPU disponível é uma GTX 1050 de 4 GB, sem tensor cores (Pascal, sm_61). A
arquitetura foi dimensionada para caber nela com folga:

- 4 níveis de profundidade, `base_channels = 16` (contra 64 da U-Net original)
- ~0.5 M parâmetros
- treino em 256×256 ou em patches, `batch_size` pequeno

Isso é intencional e conveniente: uma rede pequena e sub-treinada é justamente o
extremo **fraco** do leque, onde a hipótese do trabalho prevê maior ganho da
recursão. Se a recursão não ajudar aqui, é improvável que ajude numa rede forte.

## Contrato

`UNetSegmenter.predict` obedece à mesma interface de `FrangiSegmenter`: recebe
float32 em [0, 1] e devolve mapa em [0, 1] na mesma resolução. Diferença
importante em relação ao Frangi: a saída é uma **sigmoide calibrada**, não uma
resposta normalizada pelo máximo. Isso remove a ressalva registrada em
`frangi.py` — aqui o valor 0.5 significa de fato "meio a meio", e o limiar tem
significado absoluto e estável entre imagens, o que é uma condição bem mais
saudável para a recombinação `A = M − α·C`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Segmenter

__all__ = ["UNet", "UNetSegmenter"]


def _torch():
    """Importa torch sob demanda, com mensagem útil se faltar.

    Mantém o pacote importável (e a suíte de testes rodando) numa máquina sem
    torch instalado — as Fases 1 a 4 não dependem dele.
    """
    try:
        import torch

        return torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise ModuleNotFoundError(
            "torch não instalado. Ver docs/notes/environment.md — a GTX 1050 é "
            "Pascal (sm_61) e exige uma build de CUDA que ainda a suporte:\n"
            "  pip install torch --index-url https://download.pytorch.org/whl/cu126"
        ) from exc


def build_unet(in_ch: int = 1, base: int = 16, depth: int = 4):
    """Constrói a U-Net. Separado da classe para permitir import tardio de torch."""
    torch = _torch()
    nn = torch.nn

    def bloco(ci: int, co: int) -> "nn.Module":
        # BatchNorm com batch pequeno é instável; GroupNorm não depende do batch,
        # o que importa aqui porque 4 GB obrigam batch_size baixo.
        return nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.ReLU(inplace=True),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.ReLU(inplace=True),
        )

    class _UNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            chs = [base * 2**i for i in range(depth)]
            self.downs = nn.ModuleList()
            ci = in_ch
            for c in chs:
                self.downs.append(bloco(ci, c))
                ci = c
            self.pool = nn.MaxPool2d(2)
            self.bottleneck = bloco(chs[-1], chs[-1] * 2)
            self.ups = nn.ModuleList()
            self.upconvs = nn.ModuleList()
            ci = chs[-1] * 2
            for c in reversed(chs):
                self.upconvs.append(nn.ConvTranspose2d(ci, c, 2, stride=2))
                self.ups.append(bloco(c * 2, c))
                ci = c
            self.head = nn.Conv2d(chs[0], 1, 1)

        def forward(self, x):
            skips = []
            for d in self.downs:
                x = d(x)
                skips.append(x)
                x = self.pool(x)
            x = self.bottleneck(x)
            for up, conv, skip in zip(self.upconvs, self.ups, reversed(skips)):
                x = up(x)
                # Recorte defensivo: dimensões ímpares fazem o upsample
                # divergir do skip por 1 px.
                if x.shape[-2:] != skip.shape[-2:]:
                    x = x[..., : skip.shape[-2], : skip.shape[-1]]
                x = conv(torch.cat([skip, x], dim=1))
            return self.head(x)  # logits

    return _UNet()


class UNet:
    """Alias de conveniência para `build_unet`."""

    def __new__(cls, **kw):  # noqa: D102
        return build_unet(**kw)


class UNetSegmenter(Segmenter):
    """Envelopa uma U-Net treinada na interface `Segmenter`."""

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        *,
        base: int = 16,
        depth: int = 4,
        device: str | None = None,
        name: str = "unet",
        tier: str = "weak",
        pad_to: int = 16,
    ):
        torch = _torch()
        self.name = name
        self.tier = tier
        #: A resolução precisa ser múltiplo de 2**depth para o skip fechar.
        self.pad_to = max(pad_to, 2**depth)

        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.model = build_unet(base=base, depth=depth).to(self.device)

        if checkpoint is not None:
            state = torch.load(Path(checkpoint), map_location=self.device)
            self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.eval()

    def predict(self, image: np.ndarray) -> np.ndarray:
        torch = _torch()

        img = np.asarray(image, dtype=np.float32)
        if img.ndim != 2:
            raise ValueError(f"esperava imagem 2D, recebi ndim={img.ndim}")

        H, W = img.shape
        ph = (-H) % self.pad_to
        pw = (-W) % self.pad_to
        if ph or pw:
            img = np.pad(img, ((0, ph), (0, pw)), mode="reflect")

        with torch.no_grad():
            x = torch.from_numpy(img)[None, None].to(self.device)
            prob = torch.sigmoid(self.model(x))[0, 0].cpu().numpy()

        return prob[:H, :W].astype(np.float32)

    def __repr__(self) -> str:
        n = sum(p.numel() for p in self.model.parameters())
        return f"UNetSegmenter(name={self.name!r}, params={n / 1e3:.0f}k, device={self.device})"
