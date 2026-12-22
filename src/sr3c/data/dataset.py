"""Carregamento de datasets pareados (imagem + ground truth), guiado por YAML.

Nenhum caminho, limiar ou convenção de nome fica no código: tudo vem de
`configs/datasets/*.yaml`. Trocar de dataset é trocar de arquivo de configuração,
o que mantém a promessa de que o pipeline é agnóstico ao protocolo enquanto o
ADR 0002 não estiver decidido.

O ground truth é binarizado **uma única vez, aqui**, com o `gt_threshold` do
config. Nenhum outro ponto do código deve binarizar máscara.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml
from PIL import Image

from .fov import field_of_view

ROOT = Path(__file__).resolve().parents[3]

__all__ = ["Sample", "PairedDataset", "load_config"]


@dataclass(frozen=True)
class Sample:
    """Um par imagem/anotação já normalizado, com a máscara de campo de visão."""

    id: str
    image: np.ndarray  # float32 em [0, 1], shape (H, W)
    mask: np.ndarray  # bool, shape (H, W)
    fov: np.ndarray  # bool, shape (H, W) — região válida do intensificador

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape  # type: ignore[return-value]


def load_config(name_or_path: str) -> dict:
    """Carrega um YAML de dataset por nome curto ('dca1') ou caminho."""
    p = Path(name_or_path)
    if not p.suffix:
        p = ROOT / "configs" / "datasets" / f"{name_or_path}.yaml"
    elif not p.is_absolute():
        p = ROOT / p
    with p.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _to_float01(arr: np.ndarray) -> np.ndarray:
    """Converte para float32 em [0, 1] usando o range do tipo, não da imagem.

    Normalizar pelo min/max *da imagem* mudaria o contraste de forma diferente em
    cada amostra, o que contaminaria qualquer comparação entre imagens e, pior,
    interagiria de forma imprevisível com a recombinação `A = M + α·C` do R3C.
    """
    a = np.asarray(arr)
    if a.dtype == np.uint8:
        return (a.astype(np.float32)) / 255.0
    if a.dtype == np.uint16:
        return (a.astype(np.float32)) / 65535.0
    a = a.astype(np.float32)
    return np.clip(a, 0.0, 1.0)


class PairedDataset:
    """Dataset de pares (imagem, ground truth) descrito por um YAML."""

    def __init__(self, config: str | dict):
        self.cfg = load_config(config) if isinstance(config, str) else config
        self.name: str = self.cfg["name"]
        self.root: Path = ROOT / self.cfg["root"]
        self.gt_threshold: int = int(self.cfg.get("gt_threshold", 128))

        fov_cfg = self.cfg.get("fov", {}) or {}
        self.fov_threshold: float = float(fov_cfg.get("threshold", 0.06))
        self.fov_erode: int = int(fov_cfg.get("erode", 2))

        if not self.root.exists():
            raise FileNotFoundError(
                f"{self.root} não existe. Rode scripts/fetch_data.py --dataset {self.name}"
            )

        # Dois layouts de dataset são suportados, porque os dois existem em disco:
        #
        # (a) padrão + faixa de ids, como o DCA1: "{id}.pgm" e "{id}_gt.pgm" na
        #     mesma pasta, ids contíguos de 1 a 134.
        # (b) diretórios paralelos, como o XCAD: images/ e masks/ com nomes
        #     idênticos e arbitrários ("00018_33.png"), sem id numérico.
        #
        # Os ids do layout (b) são **descobertos e ordenados**, nunca gerados, para
        # que a ordem seja determinística e reproduzível entre máquinas.
        if "image_dir" in self.cfg:
            img_dir = self.root / self.cfg["image_dir"]
            msk_dir = self.root / self.cfg["mask_dir"]
            if not img_dir.exists():
                raise FileNotFoundError(f"{img_dir} não existe")
            self._img_dir, self._msk_dir = img_dir, msk_dir
            self._img_pat = self._msk_pat = None
            nomes = sorted(p.name for p in img_dir.iterdir() if p.is_file())
            faltando = [n for n in nomes if not (msk_dir / n).exists()]
            if faltando:
                raise FileNotFoundError(
                    f"[{self.name}] {len(faltando)} imagens sem máscara "
                    f"correspondente, e.g. {faltando[:3]}"
                )
            self.ids = nomes
        else:
            lo, hi = self.cfg["ids"]
            self.ids = [str(i) for i in range(int(lo), int(hi) + 1)]
            self._img_dir = self._msk_dir = None
            self._img_pat = self.cfg["image_pattern"]
            self._msk_pat = self.cfg["mask_pattern"]

    def __len__(self) -> int:
        return len(self.ids)

    def paths(self, sample_id: str) -> tuple[Path, Path]:
        if self._img_dir is not None:
            return self._img_dir / sample_id, self._msk_dir / sample_id
        return (
            self.root / self._img_pat.format(id=sample_id),
            self.root / self._msk_pat.format(id=sample_id),
        )

    def __getitem__(self, index: int | str) -> Sample:
        sid = index if isinstance(index, str) else self.ids[index]
        img_path, msk_path = self.paths(sid)

        with Image.open(img_path) as im:
            image = _to_float01(np.asarray(im))
        with Image.open(msk_path) as im:
            raw = np.asarray(im)

        if raw.ndim == 3:  # GT salvo em RGB com canais idênticos
            raw = raw[..., 0]
        mask = raw >= self.gt_threshold

        if image.shape != mask.shape:
            raise ValueError(
                f"[{self.name}:{sid}] imagem {image.shape} != máscara {mask.shape}"
            )

        image = image.astype(np.float32)
        fov = field_of_view(image, threshold=self.fov_threshold, erode=self.fov_erode)
        return Sample(id=sid, image=image, mask=mask, fov=fov)

    def __iter__(self) -> Iterator[Sample]:
        for i in range(len(self)):
            yield self[i]

    def __repr__(self) -> str:
        return f"PairedDataset({self.name!r}, n={len(self)}, root={self.root})"
