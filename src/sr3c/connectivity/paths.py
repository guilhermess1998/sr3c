"""Conectividade por caminho de custo mínimo — a terceira formulação.

## A linhagem

| trabalho | o que "conectividade" significa ali |
|---|---|
| ELEMENT (2020) | **feature do classificador**: densidade de vizinhos vaso, imediata e radial, atualizada em tempo real durante crescimento de região sequencial |
| R3C (2025) | **realimentação na imagem**: `A = M + α·C`, sem seeds, sem features, reavaliação paralela |
| este módulo | **caminho de custo mínimo entre fragmentos**, aceito por evidência e por direção |

O R3C não estendeu o ELEMENT — trocou o mecanismo preservando o conceito. Este
módulo exerce a mesma liberdade.

## Por que trocar o mecanismo: dilatação é local

Medido no DCA1 (ADR 0003), a recursão do R3C não supera um controle de dilatação
casado em número de pixels. Isso não é acidente de implementação, é estrutural:

A realimentação `A = M − α·C` escurece pixels **já segmentados**, e cada iteração
reavalia a imagem inteira em paralelo, com o campo receptivo do classificador.
Nenhuma informação atravessa um vão maior que esse campo receptivo. O laço é, em
essência, uma dilatação suave e iterativa — daí empatar com dilatação.

O ELEMENT também usa raio pequeno (0.7% da diagonal, ~3 px em 300×300). A diferença
é que suas features vivem dentro de um **crescimento de região sequencial**: a
informação viaja *ao longo* da estrutura, passo a passo. É o que o paper chama de
*"maintaining the tracing momentum of the vessels"*. O R3C trocou propagação
sequencial por reavaliação paralela, e é aí que a não-localidade se perdeu.

## O critério de projeto que decorre disso

Para vencer a dilatação é preciso usar informação **não-local**. Considere um vão
de 30 px:

- dilatação o fecha engrossando tudo em 15 px — paga precisão na imagem inteira
- um caminho o fecha adicionando uma linha de 1 px — paga quase nada

Estando o caminho correto, é estritamente melhor por construção, não por ajuste.

## O mapa de custo vem da probabilidade, não da imagem

Decisão central deste módulo: o custo é `1 − p`, com `p` o mapa de probabilidade do
classificador — **não** a intensidade da imagem.

Um vão na segmentação é, quase por definição, uma região onde a probabilidade ficou
logo **abaixo** do limiar. O caminho de custo mínimo através de `1 − p` percorre
exatamente a crista de evidência sub-limiar: *o vaso que o classificador quase viu*.

Isso é informação que a dilatação não tem acesso nenhum — ela enxerga só a máscara
binária. É o que dá ao método uma vantagem que não é ajuste de hiperparâmetro.

## Os dois critérios de aceitação

Um caminho candidato só é materializado se passar em ambos:

1. **Custo médio** por pixel abaixo de `max_mean_cost` — há evidência sustentada ao
   longo do trajeto, não apenas dois extremos plausíveis com um abismo no meio.
2. **Concordância direcional** com a tangente do vaso no endpoint. Vaso não faz
   curva de 90° numa ruptura; um caminho que sai perpendicular ao vaso é atalho
   entre ramos vizinhos, não continuação. É um prior anatômico que a dilatação
   também não tem.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage
from skimage.graph import MCP_Geometric

from .endpoints import EndpointSet, skeleton_endpoints

__all__ = ["PathLink", "LinkConfig", "cost_from_probability", "endpoint_tangent", "link_fragments", "recursive_path_refine"]

_K8 = np.ones((3, 3), dtype=int)


@dataclass(frozen=True)
class LinkConfig:
    """Parâmetros da ligação por caminho."""

    #: Vão máximo procurado, em pixels. Define a janela de busca.
    max_gap: int = 25
    #: Custo médio máximo por pixel do caminho, em [0, 1]. Menor = mais exigente.
    max_mean_cost: float = 0.75
    #: Cosseno mínimo entre a tangente do endpoint e a direção inicial do caminho.
    #: 0.0 aceita até 90°; 0.5 exige menos de 60°; 0.7 menos de 45°.
    min_direction: float = 0.3
    #: Pixels usados para estimar a tangente do esqueleto no endpoint.
    tangent_span: int = 6
    #: Iterações máximas do refinamento recursivo.
    max_iters: int = 5
    #: Espessura do caminho materializado (dilatação do traçado, em raio).
    path_radius: int = 1
    #: Ignora endpoints em componentes menores que isto (specks de ruído).
    min_component_size: int = 20
    #: Tamanho mínimo da componente de **destino**. `None` aceita qualquer alvo, que
    #: era o comportamento original: o filtro acima valia só para a origem.
    #:
    #: Medido na validação do DCA1 com a U-Net fraca: 62% das ligações aceitas
    #: envolviam fragmentos de ruído (31% vaso-ruído, 30% ruído-ruído), e os pixels
    #: que elas acrescentam estão fora do vaso em 95% a 100% dos casos. As ligações
    #: vaso-vaso, ao contrário, põem 91% dos pixels novos a até 1 px do vaso. O custo
    #: geométrico do método vinha de ligar ruído, não de traçar torto.
    min_target_size: int | None = None
    #: Uma única ligação por par de componentes a cada passada. Sem isso, as duas
    #: pontas de um mesmo vão calculam cada uma o seu caminho; quando as rotas
    #: diferem, formam um laço fino que o esqueleto lê como duas bifurcações falsas.
    #: Medido: 17% das ligações aceitas eram a segunda ligação de um mesmo par.
    dedupe_pairs: bool = False
    #: Cosseno mínimo entre a direção de **chegada** do caminho e o prolongamento do
    #: fragmento de destino, quando o caminho chega perto de uma ponta dele. `None`
    #: desliga o critério — comportamento original, em que só a saída era verificada.
    #:
    #: Motivação (ADR 0009): o caminho cola manchas de ruído à árvore. Um fragmento de
    #: vaso tem direção definida na ponta; uma mancha não tem — o esqueleto é curto
    #: demais para estimar a tangente, ou a tangente é arbitrária. Exigir concordância
    #: dos dois lados do vão é o mesmo prior anatômico do critério de saída, aplicado
    #: também ao destino.
    min_target_direction: float | None = None
    #: Distância máxima entre o ponto de chegada e uma ponta do esqueleto do destino
    #: para que a chegada conte como "pela ponta". Acima disso, é chegada pelo flanco.
    target_tip_radius: int = 4
    #: Aceitar chegadas pelo flanco quando o critério de destino está ligado. Um ramo que
    #: encontra o tronco lateralmente é anatomia legítima — mas também é como uma mancha
    #: grande é alcançada.
    flank_ok: bool = True
    #: Por onde o caminho passa. "prob" (padrão): menor custo `1 - p`, o método.
    #: "reta": menor comprimento, ignorando `p` — ablação da revisão (ADR 0019). A
    #: aceitação continua medida no custo `1 - p` dos pixels novos, de modo que a única
    #: diferença é o trajeto seguir ou não a evidência.
    route: str = "prob"


@dataclass
class PathLink:
    """Um caminho candidato entre dois fragmentos."""

    origem: tuple[int, int]
    destino: tuple[int, int]
    coords: np.ndarray  # (N, 2)
    mean_cost: float
    direction: float
    aceito: bool
    target_direction: float = float("nan")


@dataclass
class PathResult:
    mask: np.ndarray
    n_iters: int
    links: list[PathLink] = field(default_factory=list)
    initial_mask: np.ndarray | None = None

    @property
    def n_aceitos(self) -> int:
        return sum(1 for l in self.links if l.aceito)


def cost_from_probability(prob: np.ndarray, *, floor: float = 1e-3) -> np.ndarray:
    """Custo `1 − p`, com piso para evitar caminhos de custo zero.

    Sem o piso, um caminho inteiramente dentro de região de `p = 1` teria custo
    nulo e o critério de custo médio deixaria de discriminar.
    """
    p = np.clip(np.asarray(prob, dtype=np.float64), 0.0, 1.0)
    return np.maximum(1.0 - p, floor)


def endpoint_tangent(skel: np.ndarray, coord: tuple[int, int], span: int = 6) -> np.ndarray:
    """Vetor unitário apontando para **fora** do vaso, no endpoint.

    Caminha `span` passos pelo esqueleto a partir do endpoint e devolve a direção
    do deslocamento. Retorna vetor nulo se o ramo for curto demais para estimar.
    """
    y0, x0 = int(coord[0]), int(coord[1])
    visitados = {(y0, x0)}
    atual = (y0, x0)
    H, W = skel.shape

    for _ in range(span):
        prox = None
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                y, x = atual[0] + dy, atual[1] + dx
                if 0 <= y < H and 0 <= x < W and skel[y, x] and (y, x) not in visitados:
                    prox = (y, x)
                    break
            if prox:
                break
        if prox is None:
            break
        visitados.add(prox)
        atual = prox

    v = np.array([y0 - atual[0], x0 - atual[1]], dtype=np.float64)
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else np.zeros(2)


def _alinhamento_na_chegada(
    trecho: np.ndarray,
    alvo: int,
    lab: np.ndarray,
    eps: EndpointSet,
    rotulo_ponta: np.ndarray,
    cfg: LinkConfig,
) -> float:
    """Cosseno entre a direção de chegada e o prolongamento do fragmento de destino.

    Devolve `+inf` para chegada pelo flanco quando `flank_ok` (passa sempre), `-inf` para
    chegada pelo flanco quando não, e `-inf` para ponta sem direção estimável — o caso
    típico de mancha de ruído, cujo esqueleto é curto demais para a tangente.
    """
    chegada = trecho[-1]
    pontas = eps.coords[rotulo_ponta == alvo]
    if not len(pontas):
        # Componente sem ponta alguma no esqueleto: uma mancha arredondada, cujo esqueleto
        # se reduz a um pixel ou a um laço. Não tem direção — nem ponta nem flanco.
        return -np.inf
    d = np.hypot(pontas[:, 0] - chegada[0], pontas[:, 1] - chegada[1])
    k = int(np.argmin(d))
    if d[k] > cfg.target_tip_radius:
        return np.inf if cfg.flank_ok else -np.inf

    fora = endpoint_tangent(eps.skeleton, tuple(pontas[k]), cfg.tangent_span)
    if not fora.any():
        return -np.inf
    # Direção de viagem nos últimos passos: aponta para dentro do destino, logo deve
    # concordar com o oposto da tangente, que aponta para fora dele.
    passo = trecho[-1] - trecho[max(0, len(trecho) - 4)]
    n = np.linalg.norm(passo)
    if n < 1e-6:
        return -np.inf
    return float((passo / n) @ (-fora))


def link_fragments(
    mask: np.ndarray,
    cost: np.ndarray,
    cfg: LinkConfig | None = None,
    *,
    eps: EndpointSet | None = None,
    valid: np.ndarray | None = None,
) -> tuple[np.ndarray, list[PathLink]]:
    """Uma passada de ligação: devolve (máscara com caminhos, lista de candidatos)."""
    cfg = cfg or LinkConfig()
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return m.copy(), []

    eps = eps or skeleton_endpoints(m)
    if len(eps) == 0:
        return m.copy(), []

    lab, n_comp = ndimage.label(m, structure=_K8)
    if n_comp < 2:
        return m.copy(), []

    tamanhos = np.bincount(lab.ravel())
    rotulo_ponta = lab[eps.coords[:, 0], eps.coords[:, 1]]
    H, W = m.shape
    r = cfg.max_gap
    links: list[PathLink] = []
    pares: list[tuple[int, int]] = []
    saida = m.copy()

    for (y, x) in eps.coords:
        meu = lab[y, x]
        if meu == 0 or tamanhos[meu] < cfg.min_component_size:
            continue

        y0, y1 = max(0, y - r), min(H, y + r + 1)
        x0, x1 = max(0, x - r), min(W, x + r + 1)
        sub_lab = lab[y0:y1, x0:x1]
        alvos = (sub_lab > 0) & (sub_lab != meu)
        if cfg.min_target_size is not None:
            alvos &= tamanhos[sub_lab] >= cfg.min_target_size
        if not alvos.any():
            continue

        sub_cost = cost[y0:y1, x0:x1].copy()
        if valid is not None:
            # Fora do campo de visão o caminho é proibido.
            sub_cost = np.where(valid[y0:y1, x0:x1], sub_cost, 1e6)

        if cfg.route == "reta":
            rota = np.where(sub_cost >= 1e6, 1e6, 1.0)
        else:
            rota = sub_cost
        mcp = MCP_Geometric(rota)
        origem_local = (int(y - y0), int(x - x0))
        try:
            dists, _ = mcp.find_costs([origem_local])
        except ValueError:
            continue

        d_alvos = np.where(alvos, dists, np.inf)
        if not np.isfinite(d_alvos).any():
            continue
        idx = np.unravel_index(int(np.argmin(d_alvos)), d_alvos.shape)

        try:
            trecho = np.array(mcp.traceback(idx))
        except ValueError:
            continue
        if len(trecho) < 2:
            continue

        # Custo medido SÓ nos pixels que o caminho acrescenta — isto é, no vão.
        #
        # Medir sobre o caminho inteiro dilui: as duas pontas ficam dentro do vaso,
        # com custo baixo, e em vãos curtos elas dominam a média. Verificado: um
        # vão de 8 px sem evidência nenhuma (p = 0.02, custo 0.98) dava média 0.740
        # e passava num limite de 0.75, porque os pixels internos ao vaso puxavam
        # para baixo. Ou seja, o critério aceitava ligações sem evidência sempre que
        # o vão fosse curto — exatamente o comportamento de dilatação que o método
        # existe para evitar.
        sub_mask = m[y0:y1, x0:x1]
        novos = ~sub_mask[trecho[:, 0], trecho[:, 1]]
        custos = sub_cost[trecho[:, 0], trecho[:, 1]]
        mean_cost = float(custos[novos].mean()) if novos.any() else 0.0

        # Direção: tangente do endpoint contra os primeiros passos do caminho.
        tang = endpoint_tangent(eps.skeleton, (y, x), cfg.tangent_span)
        passo = trecho[min(3, len(trecho) - 1)] - trecho[0]
        npasso = np.linalg.norm(passo)
        direcao = float(tang @ (passo / npasso)) if (npasso > 1e-6 and tang.any()) else 0.0

        glob = trecho + np.array([y0, x0])
        destino = (int(idx[0] + y0), int(idx[1] + x0))
        aceito = mean_cost <= cfg.max_mean_cost and direcao >= cfg.min_direction
        chegada = float("nan")
        if cfg.min_target_direction is not None and aceito:
            chegada = _alinhamento_na_chegada(glob, int(lab[destino]), lab, eps,
                                              rotulo_ponta, cfg)
            aceito = chegada >= cfg.min_target_direction
        links.append(PathLink((int(y), int(x)), destino, glob, mean_cost, direcao, aceito,
                              chegada))
        pares.append((min(meu, lab[destino]), max(meu, lab[destino])))

    # Materialização depois de todas as candidaturas, para que a escolha de uma ligação
    # por par possa comparar as duas pontas do mesmo vão. Fica a de menor custo médio:
    # é a que atravessa o vão pela evidência mais forte.
    if cfg.dedupe_pairs:
        melhor: dict[tuple[int, int], int] = {}
        for k, (l, par) in enumerate(zip(links, pares)):
            if l.aceito and (par not in melhor or l.mean_cost < links[melhor[par]].mean_cost):
                melhor[par] = k
        manter = set(melhor.values())
        for k, l in enumerate(links):
            if l.aceito and k not in manter:
                l.aceito = False
    for l in links:
        if l.aceito:
            saida[l.coords[:, 0], l.coords[:, 1]] = True

    if cfg.path_radius > 0 and any(l.aceito for l in links):
        traco = saida & ~m
        if traco.any():
            from .endpoints import disk

            traco = ndimage.binary_dilation(traco, disk(cfg.path_radius))
            saida = m | traco
    if valid is not None:
        saida &= valid
    return saida, links


def recursive_path_refine(
    mask: np.ndarray,
    prob: np.ndarray,
    cfg: LinkConfig | None = None,
    *,
    valid: np.ndarray | None = None,
) -> PathResult:
    """Aplica a ligação repetidamente até nenhum caminho novo ser aceito.

    Mantém a estrutura recursiva do R3C — e a seletividade é intrínseca: só há
    materialização onde um endpoint teve caminho aprovado. A seletividade deixa de
    ser um remendo sobre a recursão global e passa a ser o próprio mecanismo.

    Diferente do R3C, **não reinvoca o classificador**. Opera sobre a máscara e o
    mapa de probabilidade já produzidos, o que torna verdadeira a promessa original
    de "pegar as saídas da rede e refinar por cima".
    """
    cfg = cfg or LinkConfig()
    cost = cost_from_probability(prob)

    atual = np.asarray(mask, dtype=bool).copy()
    inicial = atual.copy()
    todos: list[PathLink] = []

    for it in range(1, cfg.max_iters + 1):
        nova, links = link_fragments(atual, cost, cfg, valid=valid)
        todos.extend(links)
        if not any(l.aceito for l in links) or np.array_equal(nova, atual):
            return PathResult(mask=nova, n_iters=it, links=todos, initial_mask=inicial)
        atual = nova

    return PathResult(mask=atual, n_iters=cfg.max_iters, links=todos, initial_mask=inicial)
