"""Detecção de endpoints do esqueleto e classificação de rupturas.

Este módulo responde à pergunta central da contribuição: **onde a segmentação
está fragmentada?** A resposta vira a máscara `R` consumida por
`recursive_refine(..., region=R)`.

## O problema

Terminações do esqueleto (pixels com exatamente um vizinho) são candidatas
óbvias, mas nem toda terminação indica vaso interrompido. Medido no DCA1:

| | endpoints por imagem |
|---|---|
| ground truth | 7.2 (mín 3, máx 11) |
| predição do baseline Frangi | 93.1 (mín 20, máx 218) |

A árvore vascular real tem ~7 terminações **legítimas** — as pontas distais dos
ramos. As ~86 excedentes vêm de vasos partidos e de specks de ruído (cada speck
contribui com dois endpoints).

Três situações são localmente parecidas e exigem tratamento oposto:

| tipo | ação correta | custo do erro |
|---|---|---|
| ponta distal legítima | não refinar | vaso cresce além da verdade |
| vaso genuinamente interrompido | **refinar** | é o ganho pretendido |
| ponta de speck de ruído | não refinar | amplifica ruído (−0.238 de precisão na Fase 3) |

Refinar todos equivale à recursão global; refinar nenhum é o baseline. O valor do
método está no critério que os separa.

## Avaliação do detector, isolada do resto

`label_endpoints` usa o ground truth para rotular cada endpoint em uma das três
classes acima. Isso transforma a detecção num problema **medível por si só**:
precisão e recall do detector podem ser avaliados antes de rodar qualquer
recursão. É mais forte, na dissertação, do que "escolhemos regiões e o resultado
melhorou" — mostra-se primeiro que o detector acerta, depois que o acerto se
converte em ganho.

Os rótulos usam ground truth e, portanto, **nunca** podem alimentar o detector em
tempo de execução: servem só para avaliá-lo.

## Por que "R grande" não é problema

A recursão realimenta `máscara ∩ R`, não `R`. Portanto o que importa não é a área
de `R` e sim quanto da segmentação ele deixa passar. Medido no DCA1, como
percentual da realimentação global:

| R | área realimentada | retém rupturas |
|---|---|---|
| global (R = 1) | 100.0% | 100% |
| todos os endpoints, dilatação 10 px | **33.1%** | 100% |
| `component_size >= 40` | 27.6% | 61% |
| `component_size >= 100` | 20.7% | 42% |
| só rupturas verdadeiras (oráculo) | 15.3% | 100% |

Duas leituras importantes:

1. **Só restringir a vizinhanças de endpoints já corta a realimentação a um
   terço**, sem filtro algum e sem perder ruptura nenhuma. O grosso do efeito
   vem da localização, não da sofisticação do critério.
2. O teto do método é o oráculo: 15.3%. Filtros baseados em `component_size`
   ficam entre os dois, trocando área por recall.

## Limitação medida do detector

Os descritores disponíveis separam mal as três classes. Sobre 1256 endpoints de
17 imagens, com 27.8% de rupturas verdadeiras:

| critério | precisão | recall | F1 |
|---|---|---|---|
| todos (sem filtro) | 0.278 | 1.000 | 0.435 |
| `component_size >= 40` | 0.363 | 0.613 | **0.456** |
| `size>=50` e conectividade radial > 0.002 | 0.404 | 0.473 | 0.436 |

O melhor filtro mal supera "selecionar tudo". Isso está registrado como
resultado, não escondido: a contribuição deste trabalho depende sobretudo da
**localização** da recursão, e o refinamento do critério de seleção é uma via de
melhoria em aberto.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

__all__ = [
    "EndpointSet",
    "skeleton_endpoints",
    "label_endpoints",
    "endpoint_features",
    "build_region",
    "disk",
]

_K8 = np.ones((3, 3), dtype=int)


def disk(radius: int) -> np.ndarray:
    """Elemento estruturante circular de raio `radius`."""
    r = int(radius)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    return (yy**2 + xx**2) <= r**2


@dataclass
class EndpointSet:
    """Endpoints de uma máscara, com o esqueleto que os originou."""

    coords: np.ndarray  # (N, 2) em (linha, coluna)
    skeleton: np.ndarray  # bool
    mask: np.ndarray  # bool, a segmentação de origem

    def __len__(self) -> int:
        return int(self.coords.shape[0])

    def as_mask(self) -> np.ndarray:
        out = np.zeros(self.skeleton.shape, dtype=bool)
        if len(self):
            out[self.coords[:, 0], self.coords[:, 1]] = True
        return out


def skeleton_endpoints(mask: np.ndarray) -> EndpointSet:
    """Esqueletiza e localiza os pixels com exatamente um vizinho.

    Usa 8-vizinhança, coerente com a convenção adotada em `metrics.topology`: sob
    4-conectividade um vaso diagonal de 1 px seria lido como pixels soltos, e
    quase todo pixel viraria "endpoint".
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"esperava máscara 2D, recebi ndim={m.ndim}")

    skel = skeletonize(m)
    n_viz = ndimage.convolve(skel.astype(int), _K8, mode="constant") - skel.astype(int)
    ep = skel & (n_viz == 1)

    ys, xs = np.nonzero(ep)
    return EndpointSet(coords=np.stack([ys, xs], axis=1), skeleton=skel, mask=m)


def endpoint_features(
    eps: EndpointSet, *, radius: int = 12, min_component_size: int = 30
) -> dict[str, np.ndarray]:
    """Descritores de cada endpoint, todos calculáveis **sem** ground truth.

    São estes que um detector real pode usar. Estão separados de `label_endpoints`
    justamente para deixar explícito o que é entrada legítima do método e o que é
    gabarito de avaliação.

    - `component_size`: nº de pixels da componente conexa a que o endpoint pertence.
      Specks de ruído são pequenos; o filtro mais barato que existe.
    - `n_other_endpoints`: endpoints de **outras** componentes dentro de `radius`.
      Assinatura de ruptura: vaso partido gera dois endpoints frente a frente, de
      componentes diferentes. Ponta distal legítima e speck isolado não têm par.
    - `dist_other_component`: distância até a componente conexa mais próxima.
    - `radial_connectivity`: fração de pixels de vaso dentro de `radius`,
      excluindo a própria componente. É a **conectividade radial do ELEMENT**
      (Rodrigues et al., 2020), cujo propósito declarado é exatamente "account for
      regions of disconnected vessel pixels".
    """
    n = len(eps)
    out = {
        "component_size": np.zeros(n, dtype=float),
        "n_other_endpoints": np.zeros(n, dtype=float),
        "dist_other_component": np.full(n, np.inf, dtype=float),
        "radial_connectivity": np.zeros(n, dtype=float),
    }
    if n == 0:
        return out

    lab, n_comp = ndimage.label(eps.mask, structure=_K8)
    sizes = np.bincount(lab.ravel())
    ep_labels = lab[eps.coords[:, 0], eps.coords[:, 1]]
    out["component_size"] = sizes[ep_labels].astype(float)

    # Disco de raio `radius` usado nas medidas de vizinhança.
    r = int(radius)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disco = (yy**2 + xx**2) <= r**2
    area = float(disco.sum())

    H, W = eps.mask.shape
    for i, (y, x) in enumerate(eps.coords):
        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        sub_d = disco[y0 - (y - r) : y1 - (y - r), x0 - (x - r) : x1 - (x - r)]

        viz_lab = lab[y0:y1, x0:x1]
        viz_mask = eps.mask[y0:y1, x0:x1] & sub_d
        meu = ep_labels[i]

        # Pixels de vaso na vizinhança que pertencem a OUTRA componente.
        outros = viz_mask & (viz_lab != meu) & (viz_lab > 0)
        out["radial_connectivity"][i] = outros.sum() / area
        if outros.any():
            oy, ox = np.nonzero(outros)
            d = np.hypot(oy - (y - y0), ox - (x - x0))
            out["dist_other_component"][i] = float(d.min())

        # Endpoints de outras componentes dentro do raio.
        d_all = np.hypot(eps.coords[:, 0] - y, eps.coords[:, 1] - x)
        perto = (d_all <= r) & (ep_labels != meu)
        out["n_other_endpoints"][i] = float(perto.sum())

    return out


def label_endpoints(
    eps: EndpointSet,
    gt: np.ndarray,
    *,
    on_vessel_dist: int = 4,
    miss_radius: int = 12,
    min_missed_px: int = 10,
) -> dict[str, np.ndarray]:
    """Rotula cada endpoint usando o ground truth. **Só para avaliação.**

    Três classes mutuamente exclusivas:

    - `noise`: o endpoint não está sobre vaso real (mais que `on_vessel_dist` px
      de distância do ground truth). Refinar aqui só amplifica ruído.
    - `true_break`: está sobre vaso real **e** há pelo menos `min_missed_px`
      pixels de vaso real não segmentados dentro de `miss_radius`. Ou seja: o
      vaso continua ali e a predição perdeu. É o alvo do método.
    - `legit_tip`: está sobre vaso real, mas não há vaso perdido por perto —
      é uma ponta distal verdadeira, que **não** deve ser estendida.
    """
    g = np.asarray(gt, dtype=bool)
    n = len(eps)
    vazio = np.zeros(n, dtype=bool)
    if n == 0:
        return {"noise": vazio, "true_break": vazio, "legit_tip": vazio}

    dist_gt = ndimage.distance_transform_edt(~g)
    perdido = g & ~eps.mask  # vaso real que a predição não capturou

    r = int(miss_radius)
    yy, xx = np.mgrid[-r : r + 1, -r : r + 1]
    disco = (yy**2 + xx**2) <= r**2

    H, W = g.shape
    sobre_vaso = np.zeros(n, dtype=bool)
    tem_perdido = np.zeros(n, dtype=bool)

    for i, (y, x) in enumerate(eps.coords):
        sobre_vaso[i] = dist_gt[y, x] <= on_vessel_dist

        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        sub_d = disco[y0 - (y - r) : y1 - (y - r), x0 - (x - r) : x1 - (x - r)]
        tem_perdido[i] = int((perdido[y0:y1, x0:x1] & sub_d).sum()) >= min_missed_px

    noise = ~sobre_vaso
    true_break = sobre_vaso & tem_perdido
    legit_tip = sobre_vaso & ~tem_perdido
    return {"noise": noise, "true_break": true_break, "legit_tip": legit_tip}


def build_region(
    eps: EndpointSet,
    *,
    select: np.ndarray | None = None,
    radius: int = 10,
    valid: np.ndarray | None = None,
) -> np.ndarray:
    """Constrói a máscara `R` consumida por `recursive_refine(..., region=R)`.

    Dilata os endpoints selecionados por um disco de raio `radius`. O raio precisa
    ser grande o bastante para cobrir o **vão**, não apenas o entorno imediato de
    cada terminação: a realimentação só religa se alcançar o outro lado da ruptura.

    `select` é um vetor booleano sobre os endpoints; `None` seleciona todos, que é
    a variante sem filtro — e que, conforme medido, já reduz a realimentação a um
    terço da global.

    Devolve máscara vazia se nada for selecionado, o que faz `recursive_refine`
    degenerar exatamente no baseline sem recursão.
    """
    R = np.zeros(eps.skeleton.shape, dtype=bool)
    if len(eps) == 0:
        return R

    sel = np.ones(len(eps), dtype=bool) if select is None else np.asarray(select, dtype=bool)
    if sel.shape != (len(eps),):
        raise ValueError(f"select deve ter forma ({len(eps)},), recebi {sel.shape}")
    if not sel.any():
        return R

    R[eps.coords[sel, 0], eps.coords[sel, 1]] = True
    R = ndimage.binary_dilation(R, disk(radius))
    return R & valid if valid is not None else R
