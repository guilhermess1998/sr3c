"""Grafo da árvore vascular — avaliação em tarefa subsequente.

## Por que este módulo existe

A limitação principal registrada na Seção de limitações do documento é que o ganho do
refinamento aparece na **cobertura pela maior componente conexa**, medida introduzida
neste trabalho, enquanto Dice e clDice permanecem estatisticamente inalterados. Isso
expõe o resultado à objeção de que a melhora só existe na régua escolhida pelo autor.

O encaminhamento adotado é o mesmo do R3C, que não reportou métricas de segmentação e
sim desempenho de casamento biométrico: mostrar que a alteração na segmentação importa
para uma **tarefa subsequente**. Aqui a tarefa é a construção do grafo da árvore
vascular, etapa obrigatória para extração de linha de centro, medição de comprimento de
segmento entre bifurcações e qualquer modelo de fluxo.

## O que se mede

Os marcos vêm sempre da **anotação de referência** — bifurcações e pontas terminais do
esqueleto do ground truth. São pontos anatômicos, definidos sem olhar a predição.

1. **Alcançabilidade** — dado um par de marcos, existe caminho entre eles *dentro da
   predição*? É a pergunta que a etapa seguinte faz: não adianta o vaso estar presente
   se o traçado não puder percorrê-lo de um ponto ao outro.

2. **Comprimento geodésico** — para os pares alcançáveis, o comprimento do caminho na
   predição contra o comprimento na referência. É a grandeza da quantificação de lesão
   ("comprimento de segmento entre bifurcações"), e tem significado clínico próprio.

3. **Contagens do grafo** — nós, bifurcações e arestas, contra os da referência.

## Por que isto não é a cobertura com outro nome

A cobertura pela maior componente conta **pixels do ground truth** cobertos por um único
objeto. A alcançabilidade conta **pares de pontos anatômicos** mutuamente acessíveis, e
o comprimento geodésico não conta pixels de forma alguma — mede distância ao longo da
estrutura. Uma predição pode cobrir muito e ainda assim não permitir o percurso, ou
permitir o percurso por uma rota errada.

## O atalho: por que o comprimento importa

Uma dilatação religa engrossando, e ao engrossar cola ramos que apenas passam perto um
do outro. Quando isso acontece, o par de marcos passa a ser alcançável — mas por uma
rota que **corta caminho** por onde não existe vaso, e o comprimento medido colapsa.

Por isso `geo_shortcut_frac` é reportado ao lado da alcançabilidade: ele é a assinatura
da religação errada. Um método que reconecta pela anatomia aumenta a alcançabilidade sem
encurtar as distâncias; um método que reconecta por espessamento faz as duas coisas.
Coberto por `tests/test_graph.py::test_atalho_por_dilatacao_aparece_no_comprimento`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric
from skimage.morphology import skeletonize

__all__ = [
    "VesselGraph",
    "Reference",
    "skeleton_graph",
    "reference_landmarks",
    "geodesic_from",
    "evaluate_graph",
]

_K8 = np.ones((3, 3), dtype=int)

#: Caminho mais curto que este fator do comprimento de referência é atalho, não rota.
#: 0.9 dá folga de 10% para a discretização do esqueleto e para o traçado do caminho
#: materializado, que não segue exatamente a linha de centro anotada.
_ATALHO = 0.9


def _janela(fatia: tuple[slice, slice]) -> tuple[slice, slice]:
    """Amplia em 1 px a caixa de um objeto, para caber a dilatação 3x3."""
    return tuple(slice(max(0, f.start - 1), f.stop + 1) for f in fatia)  # type: ignore[return-value]


@dataclass(frozen=True)
class VesselGraph:
    """Grafo extraído do esqueleto de uma máscara.

    `nodes` são os pontos de junção e as pontas terminais, em (linha, coluna).
    `kinds` marca cada nó como `"tip"` (um vizinho) ou `"bifurcation"` (três ou mais).
    `edges` lista pares de índices de nós ligados por um segmento do esqueleto, com o
    comprimento em pixels do segmento.
    """

    nodes: np.ndarray  # (N, 2)
    kinds: np.ndarray  # (N,) de str
    edges: list[tuple[int, int, float]] = field(default_factory=list)
    skeleton: np.ndarray | None = None

    @property
    def n_tips(self) -> int:
        return int(np.count_nonzero(self.kinds == "tip"))

    @property
    def n_bifurcations(self) -> int:
        return int(np.count_nonzero(self.kinds == "bifurcation"))

    def __len__(self) -> int:
        return int(self.nodes.shape[0])


def skeleton_graph(mask: np.ndarray) -> VesselGraph:
    """Extrai nós e arestas do esqueleto de `mask`.

    Pixels do esqueleto com exatamente um vizinho são pontas; com três ou mais, junções.
    Junções vizinhas entre si são **fundidas em um único nó**: uma bifurcação real
    costuma aparecer como dois ou três pixels adjacentes de grau alto, e contá-los
    separadamente inflaria a contagem de bifurcações sem que exista ramificação nova.

    Usa 8-conectividade, coerente com `metrics.topology`.
    """
    m = np.asarray(mask, dtype=bool)
    if m.ndim != 2:
        raise ValueError(f"esperava máscara 2D, recebi ndim={m.ndim}")

    skel = skeletonize(m)
    if not skel.any():
        return VesselGraph(np.zeros((0, 2), dtype=int), np.array([], dtype=object),
                           [], skel)

    grau = ndimage.convolve(skel.astype(int), _K8, mode="constant") - skel.astype(int)
    pontas = skel & (grau == 1)
    juncoes = skel & (grau >= 3)

    # Junções adjacentes viram um nó só; pontas são isoladas por construção.
    lab_no, n_no = ndimage.label(pontas | juncoes, structure=_K8)
    if n_no == 0:
        return VesselGraph(np.zeros((0, 2), dtype=int), np.array([], dtype=object),
                           [], skel)

    centros = ndimage.center_of_mass(np.ones_like(lab_no), lab_no, range(1, n_no + 1))
    nodes = np.array([[int(round(y)), int(round(x))] for y, x in centros], dtype=int)
    kinds = np.array(
        ["bifurcation" if (juncoes & (lab_no == i)).any() else "tip"
         for i in range(1, n_no + 1)],
        dtype=object,
    )

    # Arestas: o que sobra do esqueleto ao remover os nós são os segmentos. Cada
    # segmento é vizinho de exatamente dois nós quando o grafo é bem formado.
    segmentos = skel & (lab_no == 0)
    lab_seg, _ = ndimage.label(segmentos, structure=_K8)
    edges: list[tuple[int, int, float]] = []
    # Cada vizinhança é examinada numa janela em torno do objeto, e não na imagem
    # inteira: numa predição fragmentada há centenas de nós e segmentos, e dilatar a
    # imagem toda para cada um tornava o XCAD (512x512) proibitivo.
    for s, jan in enumerate(ndimage.find_objects(lab_seg), start=1):
        if jan is None:
            continue
        jan = _janela(jan)
        seg = lab_seg[jan] == s
        vizinhos = np.unique(lab_no[jan][ndimage.binary_dilation(seg, _K8)])
        vizinhos = vizinhos[vizinhos > 0]
        if vizinhos.size == 2:
            comprimento = float(np.count_nonzero(seg)) + 1.0
            edges.append((int(vizinhos[0]) - 1, int(vizinhos[1]) - 1, comprimento))

    # Nós colados um no outro, sem segmento entre eles, também formam aresta.
    for i, jan in enumerate(ndimage.find_objects(lab_no)):
        if jan is None:
            continue
        jan = _janela(jan)
        viz = np.unique(lab_no[jan][ndimage.binary_dilation(lab_no[jan] == i + 1, _K8)])
        for j in viz[viz > 0] - 1:
            if int(j) > i:
                edges.append((i, int(j), 1.0))

    return VesselGraph(nodes, kinds, edges, skel)


@dataclass(frozen=True)
class Reference:
    """Marcos anatômicos da anotação, com as distâncias geodésicas entre eles.

    Calculada uma vez por imagem e reutilizada por todos os métodos comparados: a
    referência não muda, e recomputá-la por método custaria caro sem alterar nada.
    """

    landmarks: np.ndarray  # (N, 2)
    kinds: np.ndarray
    pairs: list[tuple[int, int]]  # pares conectados na referência
    gt_length: np.ndarray  # (N, N) comprimento geodésico na anotação
    graph: VesselGraph


def geodesic_from(mask: np.ndarray, origem: tuple[int, int]) -> np.ndarray:
    """Comprimento do caminho mais curto de `origem` até cada pixel, dentro de `mask`.

    Fora da máscara o custo é infinito, de modo que o caminho é obrigado a percorrer a
    estrutura segmentada. Passos diagonais custam √2, via `MCP_Geometric` — contar
    pixels trataria uma diagonal como um passo de comprimento 1 e subestimaria todo
    trecho oblíquo, que em angiografia é a maioria.
    """
    m = np.asarray(mask, dtype=bool)
    custo = np.where(m, 1.0, np.inf)
    if not m[origem[0], origem[1]]:
        return np.full(m.shape, np.inf)
    mcp = MCP_Geometric(custo)
    dist, _ = mcp.find_costs([tuple(int(v) for v in origem)])
    return np.asarray(dist)


def reference_landmarks(gt: np.ndarray, *, min_spur: float = 5.0) -> Reference:
    """Marcos anatômicos da anotação: bifurcações e pontas terminais.

    `min_spur` descarta pontas presas por um segmento curto demais. A esqueletização
    produz farpas de poucos pixels em bordas irregulares da anotação; tratá-las como
    pontas anatômicas encheria a lista de marcos que não correspondem a ramo algum.
    """
    g = np.asarray(gt, dtype=bool)
    grafo = skeleton_graph(g)
    if len(grafo) == 0:
        return Reference(np.zeros((0, 2), dtype=int), np.array([], dtype=object),
                         [], np.zeros((0, 0)), grafo)

    comprimento_incidente = np.full(len(grafo), np.inf)
    for i, j, c in grafo.edges:
        comprimento_incidente[i] = min(comprimento_incidente[i], c)
        comprimento_incidente[j] = min(comprimento_incidente[j], c)

    manter = ~((grafo.kinds == "tip") & (comprimento_incidente < min_spur))
    idx = np.nonzero(manter)[0]
    marcos = grafo.nodes[idx]
    kinds = grafo.kinds[idx]

    n = len(marcos)
    comprimentos = np.full((n, n), np.inf)
    for a in range(n):
        d = geodesic_from(g, tuple(marcos[a]))
        for b in range(n):
            comprimentos[a, b] = d[marcos[b][0], marcos[b][1]]

    pares = [(a, b) for a in range(n) for b in range(a + 1, n)
             if np.isfinite(comprimentos[a, b])]
    return Reference(marcos, kinds, pares, comprimentos, grafo)


def evaluate_graph(
    pred: np.ndarray,
    reference: Reference | np.ndarray,
    *,
    tol: int = 3,
) -> dict[str, float]:
    """Mede a predição na tarefa de grafo. Devolve dicionário plano, como `evaluate`.

    `reference` pode ser a anotação crua ou um `Reference` já preparado — preparar uma
    vez por imagem e reaproveitar entre os métodos comparados evita recomputar as
    geodésicas da anotação a cada linha da tabela.

    `tol` é a distância máxima, em pixels, entre um marco da anotação e o pixel de
    predição que o representa. Sem tolerância, um vaso segmentado com um pixel de
    deslocamento contaria como marco ausente, e a medida viraria um teste de
    alinhamento em vez de um teste de conectividade.
    """
    ref = reference if isinstance(reference, Reference) else reference_landmarks(reference)
    p = np.asarray(pred, dtype=bool)
    grafo_p = skeleton_graph(p)

    out: dict[str, float] = {
        "lm_total": float(len(ref.landmarks)),
        "pairs_total": float(len(ref.pairs)),
        "graph_nodes": float(len(grafo_p)),
        "graph_bifurcations": float(grafo_p.n_bifurcations),
        "graph_edges": float(len(grafo_p.edges)),
        "graph_nodes_gt": float(len(ref.graph)),
        "graph_bifurcations_gt": float(ref.graph.n_bifurcations),
        "graph_edges_gt": float(len(ref.graph.edges)),
        "bifurcation_error": float(abs(grafo_p.n_bifurcations - ref.graph.n_bifurcations)),
    }

    if len(ref.landmarks) == 0 or not ref.pairs:
        out.update({"lm_detected_frac": float("nan"), "pairs_reachable": float("nan"),
                    "pairs_reachable_detected": float("nan"),
                    "geo_rel_error_median": float("nan"),
                    "geo_shortcut_frac": float("nan"), "geo_pairs_measured": 0.0})
        return out

    # Âncora de cada marco: o pixel de predição mais próximo, dentro de `tol`.
    rotulos, _ = ndimage.label(p, structure=_K8)
    ancora: list[tuple[int, int] | None] = []
    if p.any():
        dist, idx = ndimage.distance_transform_edt(~p, return_indices=True)
        for y, x in ref.landmarks:
            if dist[y, x] <= tol:
                ancora.append((int(idx[0][y, x]), int(idx[1][y, x])))
            else:
                ancora.append(None)
    else:
        ancora = [None] * len(ref.landmarks)

    detectado = np.array([a is not None for a in ancora])
    out["lm_detected_frac"] = float(detectado.mean())

    comp = np.array([rotulos[a] if a is not None else 0 for a in ancora])
    alcancavel = [(a, b) for a, b in ref.pairs
                  if detectado[a] and detectado[b] and comp[a] == comp[b]]
    ambos_detectados = [(a, b) for a, b in ref.pairs if detectado[a] and detectado[b]]

    out["pairs_reachable"] = len(alcancavel) / len(ref.pairs)
    out["pairs_reachable_detected"] = (
        len(alcancavel) / len(ambos_detectados) if ambos_detectados else float("nan")
    )

    # Comprimento geodésico só faz sentido onde há caminho. Uma geodésica por marco
    # que participe de algum par alcançável, reaproveitada para todos os seus pares.
    origens = sorted({a for a, _ in alcancavel})
    distancias: dict[int, np.ndarray] = {}
    for a in origens:
        distancias[a] = geodesic_from(p, ancora[a])  # type: ignore[arg-type]

    erros: list[float] = []
    atalhos = 0
    for a, b in alcancavel:
        alvo = ancora[b]
        L_pred = float(distancias[a][alvo[0], alvo[1]])  # type: ignore[index]
        L_gt = float(ref.gt_length[a, b])
        if not np.isfinite(L_pred) or L_gt <= 0:
            continue
        erros.append(abs(L_pred - L_gt) / L_gt)
        if L_pred < _ATALHO * L_gt:
            atalhos += 1

    out["geo_pairs_measured"] = float(len(erros))
    out["geo_rel_error_median"] = float(np.median(erros)) if erros else float("nan")
    out["geo_shortcut_frac"] = float(atalhos / len(erros)) if erros else float("nan")
    return out
