"""Modelos públicos de terceiros envelopados na interface `Segmenter` (ADR 0016).

O código e os pesos ficam em `experiments/externos/<repo>` (fora do versionamento), clonados
dos repositórios oficiais:

- FR-UNet — github.com/lseventeen/FR-UNet (MIT), checkpoint do DCA1 treinado nas ids 1–100;
- DeepSA — github.com/newfyu/DeepSA, FS-Model (`ckpt/fscad_36249.ckpt`).

Antes de carregar, `_globais_do_pickle` lista as classes que o checkpoint referencia, e o
carregamento só segue se todas estiverem na lista esperada — um checkpoint é um pickle, e
carregá-lo às cegas executaria código arbitrário.

Os dois respeitam o contrato de `base.py`: imagem float32 em [0, 1], probabilidade
float32 em [0, 1] na mesma resolução.
"""

from __future__ import annotations

import importlib.util
import pickletools
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .base import Segmenter

EXTERNOS = Path(__file__).resolve().parents[3] / "experiments" / "externos"

_SEGUROS = {"collections OrderedDict", "torch._utils _rebuild_tensor_v2",
            "torch FloatStorage", "torch LongStorage"}


def _torch():
    import torch

    return torch


def _globais_do_pickle(caminho: Path) -> set[str]:
    with zipfile.ZipFile(caminho) as z:
        dados = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    globais, textos = set(), []
    for op, arg, _ in pickletools.genops(dados):
        if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE"):
            textos.append(arg)
        elif op.name == "GLOBAL":
            globais.add(arg)
        elif op.name == "STACK_GLOBAL":
            globais.add(f"{textos[-2]} {textos[-1]}")
    return globais


def _carregar(caminho: Path, extras: frozenset[str] = frozenset()) -> dict:
    torch = _torch()
    estranhos = _globais_do_pickle(caminho) - _SEGUROS - extras
    if estranhos:
        raise RuntimeError(f"{caminho.name} referencia classes inesperadas: {sorted(estranhos)}")
    if not extras:
        return torch.load(caminho, map_location="cpu", weights_only=True)
    # O FR-UNet guarda a configuração num `bunch.Bunch`, que o modo weights_only recusa.
    # Um dicionário inerte com o mesmo nome toma o lugar dele.
    if "bunch" not in sys.modules:
        mod = types.ModuleType("bunch")
        mod.Bunch = type("Bunch", (dict,), {"__module__": "bunch"})
        sys.modules["bunch"] = mod
    return torch.load(caminho, map_location="cpu", weights_only=False)


def _importar_de(repo: Path, modulo: str, apelido: str):
    """Importa `modulo` do repositório externo sob um nome próprio.

    Os dois repositórios chamam o seu módulo de `models`; importá-los pelo nome comum faria
    o segundo receber o primeiro, já em cache. Carregar pelo caminho, com um apelido
    distinto, também evita pôr o repositório no `sys.path`, à frente do nosso código.
    """
    if apelido in sys.modules:
        return sys.modules[apelido]
    caminho = repo / modulo
    if caminho.is_dir():
        spec = importlib.util.spec_from_file_location(
            apelido, caminho / "__init__.py", submodule_search_locations=[str(caminho)])
    else:
        spec = importlib.util.spec_from_file_location(apelido, repo / f"{modulo}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[apelido] = mod
    spec.loader.exec_module(mod)
    return mod


class FRUNetSegmenter(Segmenter):
    """FR-UNet (Liu et al., JBHI 2022) com o pré-processamento do repositório oficial.

    O repositório normaliza pela média e pelo desvio **do conjunto avaliado** e depois
    aplica min-max por imagem; `media` e `desvio` reproduzem esse passo e devem ser
    calculados por quem chama, sobre as imagens avaliadas, em [0, 1].
    """

    name = "frunet"
    tier = "strong"

    def __init__(self, media: float, desvio: float, *, dataset: str = "DCA1",
                 device: str | None = None):
        torch = _torch()
        repo = EXTERNOS / "FR-UNet"
        # timm só serve à inicialização dos pesos, que vêm do checkpoint.
        if "timm.models.layers" not in sys.modules:
            camadas = types.ModuleType("timm.models.layers")
            camadas.trunc_normal_ = torch.nn.init.trunc_normal_
            sys.modules.update({"timm": types.ModuleType("timm"),
                                "timm.models": types.ModuleType("timm.models"),
                                "timm.models.layers": camadas})
        rede = _importar_de(repo, "models", "frunet_models").FR_UNet()
        ck = _carregar(repo / "pretrained_weights" / dataset / "checkpoint-epoch40.pth",
                       frozenset({"bunch Bunch"}))
        rede.load_state_dict({k.replace("module.", ""): v for k, v in ck["state_dict"].items()})
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = rede.to(self.device).eval()
        self.media, self.desvio = float(media), float(desvio)

    def predict(self, image: np.ndarray) -> np.ndarray:
        torch = _torch()
        n = (np.asarray(image, np.float32) - self.media) / self.desvio
        n = (n - n.min()) / (n.max() - n.min())
        H, W = n.shape
        x = np.zeros((H + (-H) % 16, W + (-W) % 16), np.float32)  # zeros, como no repositório
        x[:H, :W] = n
        with torch.no_grad():
            p = torch.sigmoid(self.model(torch.from_numpy(x)[None, None].to(self.device)))
        return p[0, 0, :H, :W].cpu().numpy().astype(np.float32)


def construir_deepsa(checkpoint: str | Path = "fscad_36249.ckpt"):
    """U-Net do DeepSA com pesos de um checkpoint do repositório (nome de arquivo em
    `ckpt/`) ou de um aluno salvo por `train_autotreino.py` (caminho, chave `model`)."""
    repo = EXTERNOS / "DeepSA"
    rede = _importar_de(repo, "models", "deepsa_models").UNet(1, 1, 32, bilinear=True, res=False)
    caminho = Path(checkpoint)
    if caminho.exists():
        estado = _carregar(caminho)["model"]
    else:
        estado = _carregar(repo / "ckpt" / checkpoint)["netE"]
    rede.load_state_dict({k.replace("module.", ""): v for k, v in estado.items()})
    return rede


def normalizar_deepsa(x):
    """[0, 1] → [−1, 1], a normalização de entrada do DeepSA."""
    return (x - 0.5) / 0.5


class DeepSASegmenter(Segmenter):
    """DeepSA FS-Model (Zeng et al., Sci Rep 2024): saída ajustada com BCE + Dice.

    Como no código oficial, a imagem é redimensionada a 512 px (bilinear), levada a
    [−1, 1], e a rede roda sem a conexão residual de entrada (`res=False`, como em
    `finetune.py`). A probabilidade volta à resolução original.
    """

    name = "deepsa_fs"
    tier = "strong"

    def __init__(self, checkpoint: str | Path = "fscad_36249.ckpt", *, lado: int = 512,
                 device: str | None = None):
        torch = _torch()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = construir_deepsa(checkpoint).to(self.device).eval()
        self.lado = lado

    def predict(self, image: np.ndarray) -> np.ndarray:
        torch = _torch()
        img = np.asarray(image, np.float32)
        H, W = img.shape
        u8 = Image.fromarray((img * 255).round().astype(np.uint8))
        if (H, W) != (self.lado, self.lado):
            u8 = u8.resize((self.lado, self.lado), Image.BILINEAR)
        x = normalizar_deepsa(np.asarray(u8, np.float32) / 255)
        with torch.no_grad():
            p = torch.sigmoid(self.model(torch.from_numpy(x)[None, None].to(self.device)))
        p = p[0, 0].cpu().numpy().astype(np.float32)
        if p.shape != (H, W):
            p = np.asarray(Image.fromarray(p).resize((W, H), Image.BILINEAR), np.float32)
        return np.clip(p, 0.0, 1.0)
