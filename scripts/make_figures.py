"""Draws the figures of the article.

    python scripts/make_figures.py                 # all figures, into figures/
    python scripts/make_figures.py --only pipeline # figures whose file name contains "pipeline"
    python scripts/make_figures.py --png previews  # also writes PNG copies into previews/

Figure                         File                                   Needs
Fig. 1  fragmentation          fig-fragmentation.pdf                  DCA1, unet_dca1.pt
Fig. 2  reconnection steps     fig-pipeline.pdf                       nothing (synthetic)
Fig. 3  tangent                fig-tangent.pdf                        nothing (synthetic)
Fig. 4  cost criterion         fig-evidence.pdf                       nothing (synthetic)
Fig. 5  dataset examples       fig-examples-dca1.pdf, -xcad.pdf       DCA1, XCAD
Fig. 6  pixel-matched controls fig-controls.pdf                       DCA1, unet_fraca.pt
Fig. 7  graph task             fig-graph-task.pdf                     DCA1, unet_fraca.pt
Fig. 8  reachability           fig-reachability.pdf                   results of run_graph_test.py
                                                                      and run_externos_test.py
Fig. 9  qualitative results    fig-qualitative.pdf                    DCA1, unet_fraca.pt

Every case shown on real images is chosen by a rule written in the code (the median
image, the best-documented link of the validation split, and so on), never by hand.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from skimage.graph import MCP_Geometric

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from sr3c.connectivity.endpoints import skeleton_endpoints  # noqa: E402
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.metrics import evaluate, n_components  # noqa: E402

OUT = ROOT / "figures"
CHECKPOINTS = ROOT / "experiments" / "checkpoints"
RESULTS = ROOT / "results"
METHOD = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)  # Table 2
_C8 = np.ones((3, 3), dtype=int)  # 8-connectivity

BASE_RC = {"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
           "figure.dpi": 200, "savefig.bbox": "tight"}
plt.rcParams.update(BASE_RC)

PNG_DIR: Path | None = None


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name)
    if PNG_DIR is not None:
        PNG_DIR.mkdir(parents=True, exist_ok=True)
        fig.savefig(PNG_DIR / name.replace(".pdf", ".png"), dpi=110)
    plt.close(fig)
    print(f"  {name}")


def split_ids(part: str) -> list[str]:
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        return [str(i) for i in yaml.safe_load(fh)[part]]


def no_axes(ax, title: str = "") -> None:
    ax.set_xticks([]), ax.set_yticks([])
    if title:
        ax.set_title(title)


def unet(name: str, base: int):
    from sr3c.segmenters.unet import UNetSegmenter

    return UNetSegmenter(CHECKPOINTS / name, base=base)


# ---------------------------------------------------------------------------
# Fig. 1: a fragmented automatic segmentation
# ---------------------------------------------------------------------------

def fig_fragmentation() -> None:
    """DCA1 test image with the median number of components in the output of the
    intermediate U-Net. Largest component in blue, the other fragments in orange."""
    blue, orange, annotation = "#2a78d6", "#eb6834", "#3d3d3a"
    ds = PairedDataset("dca1")
    net = unet("unet_dca1.pt", 16)
    counts = []
    for i in split_ids("test"):
        s = ds[i]
        m = (net.predict(s.image) * s.fov) > 0.5
        counts.append((ndimage.label(m, structure=_C8)[1], i))
    counts.sort()
    n_med, id_med = counts[len(counts) // 2]

    s = ds[id_med]
    m = (net.predict(s.image) * s.fov) > 0.5
    lab, n = ndimage.label(m, structure=_C8)
    sizes = ndimage.sum(m, lab, range(1, n + 1))
    largest = lab == (int(np.argmax(sizes)) + 1)

    white = np.ones(m.shape + (3,))
    ann = white.copy()
    ann[s.mask > 0] = matplotlib.colors.to_rgb(annotation)
    seg = white.copy()
    seg[m & ~largest] = matplotlib.colors.to_rgb(orange)
    seg[largest] = matplotlib.colors.to_rgb(blue)

    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
    panels = ((s.image, "(a) angiogram", "gray"), (ann, "(b) expert annotation", None),
              (seg, "(c) automatic segmentation", None))
    for ax, (img, title, cmap) in zip(axs, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.set_xticks([]), ax.set_yticks([])
        for side in ax.spines.values():
            side.set_color("#b4b2ab")
    save(fig, "fig-fragmentation.pdf")
    print(f"    image {id_med}: {n_med} components (median of the test split)")


# ---------------------------------------------------------------------------
# Fig. 2: the reconnection steps on a synthetic case
# ---------------------------------------------------------------------------

def fig_pipeline() -> None:
    """Two interrupted vessels: the upper gap has probability just below the
    threshold and is bridged; the lower gap has no evidence and stays open."""
    from skimage.morphology import skeletonize

    from sr3c.connectivity.paths import cost_from_probability, link_fragments

    H, W = 76, 190
    prob = np.zeros((H, W), dtype=np.float32)
    prob[24:31, 12:76] = 0.92           # vessel A, left part
    prob[24:31, 96:178] = 0.92          # vessel A, right part
    prob[24:31, 76:96] = 0.42           # gap WITH evidence below the threshold
    prob[52:59, 12:76] = 0.92           # vessel B, left part
    prob[52:59, 96:178] = 0.92          # vessel B, right part
    prob[52:59, 76:96] = 0.03           # gap WITHOUT evidence
    rng = np.random.default_rng(1)
    prob = np.clip(prob + rng.normal(0, 0.015, prob.shape), 0, 1).astype(np.float32)

    base = prob > 0.5
    skel = skeletonize(base)
    eps = skeleton_endpoints(base)
    cost = cost_from_probability(prob)
    out, links = link_fragments(base, cost, LinkConfig(max_gap=30, max_mean_cost=0.85,
                                                       min_direction=0.3))

    blue, gray = (0.15, 0.35, 0.75), (0.75, 0.75, 0.75)
    green, red, orange = (0.10, 0.60, 0.25), (0.85, 0.20, 0.18), (0.95, 0.45, 0.05)

    fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.1))

    rgb = np.ones((H, W, 3))
    rgb[base] = blue
    ax[0].imshow(rgb)
    ax[0].set_title(r"(1) Mask $M$" "\n" rf"$\beta_0$ = {n_components(base)}", fontsize=7)

    rgb = np.ones((H, W, 3))
    rgb[base] = (0.88, 0.90, 0.94)
    rgb[skel] = (0.25, 0.25, 0.25)
    ax[1].imshow(rgb)
    if len(eps):
        ax[1].plot(eps.coords[:, 1], eps.coords[:, 0], "o", ms=3.2,
                   mfc="none", mec=red, mew=1.0)
    ax[1].set_title(f"(2) Skeleton and\n{len(eps)} endpoints", fontsize=7)

    ax[2].imshow(cost, cmap="gray", vmin=0, vmax=1)
    ax[2].set_title("(3) Cost $1-p$\n(dark = cheap)", fontsize=7)

    rgb = np.ones((H, W, 3))
    rgb[base] = (0.85, 0.87, 0.91)
    ax[3].imshow(rgb)
    n_acc = n_rej = 0
    for link in links:
        color, lw = (green, 1.3) if link.aceito else (red, 0.9)  # aceito = accepted
        ax[3].plot(link.coords[:, 1], link.coords[:, 0], "-" if link.aceito else ":",
                   color=color, lw=lw)
        n_acc += link.aceito
        n_rej += not link.aceito
    ax[3].set_title(f"(4) Candidates\n{n_acc} accepted, {n_rej} rejected", fontsize=7)

    rgb = np.ones((H, W, 3))
    rgb[out] = gray
    lab, n = ndimage.label(out, structure=_C8)
    if n:
        sizes = ndimage.sum_labels(out, lab, index=range(1, n + 1))
        rgb[lab == (1 + int(np.argmax(sizes)))] = blue
    rgb[out & ~base] = orange
    ax[4].imshow(rgb)
    ax[4].set_title(r"(5) Result" "\n" rf"$\beta_0$ = {n_components(out)}", fontsize=7)

    for a in ax:
        a.axis("off")
    fig.subplots_adjust(wspace=0.06)
    save(fig, "fig-pipeline.pdf")


# ---------------------------------------------------------------------------
# Fig. 3: tangent at the endpoint and direction criterion
# ---------------------------------------------------------------------------

def fig_tangent() -> None:
    blue, red = "#1f77b4", "#d62728"
    shape = (40, 60)
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    skel = np.zeros(shape, dtype=bool)
    pts = [(30 - int(round(0.15 * (x - 4) ** 1.0)), x) for x in range(4, 30)]
    for y, x in pts:
        skel[y, x] = True
    rgb = np.ones(shape + (3,))
    vessel = ndimage.binary_dilation(skel, iterations=2)
    rgb[vessel] = (0.85, 0.85, 0.85)
    rgb[skel] = (0.3, 0.3, 0.3)
    span = pts[-7:]  # the six pixels walked into the fragment, plus the endpoint
    for y, x in span:
        rgb[y, x] = matplotlib.colors.to_rgb(blue)
    ax.imshow(rgb, interpolation="nearest")
    yp, xp = pts[-1]
    y6, x6 = span[0]
    t = np.array([yp - y6, xp - x6], float)
    t /= np.linalg.norm(t)
    ax.annotate("", xy=(xp + 9 * t[1], yp + 9 * t[0]), xytext=(xp, yp),
                arrowprops=dict(arrowstyle="-|>", color=blue, lw=1.6))
    ax.text(xp + 6, yp + 3.5, "tangent", color=blue, fontsize=8)
    # accepted path (nearly aligned) and rejected path (perpendicular)
    ok = np.array([[yp, xp], [yp - 1, xp + 3], [yp - 2, xp + 7], [yp - 4, xp + 12],
                   [yp - 7, xp + 17]])
    bad = np.array([[yp, xp], [yp + 3, xp + 1], [yp + 6, xp + 1], [yp + 9, xp + 2]])
    ax.plot(ok[:, 1], ok[:, 0], color="#2ca02c", lw=1.6)
    ax.plot(bad[:, 1], bad[:, 0], color=red, lw=1.6, ls="--")
    ax.text(xp + 17.5, yp - 8, "accepted", color="#2ca02c", fontsize=8)
    ax.text(xp + 2.5, yp + 10, "rejected", color=red, fontsize=8)
    ax.plot([xp], [yp], "o", ms=5, mfc="white", mec="k")
    ax.text(xp - 3, yp - 6, "endpoint", fontsize=7, ha="center")
    no_axes(ax)
    save(fig, "fig-tangent.pdf")


# ---------------------------------------------------------------------------
# Fig. 4: the cost criterion separates gaps with and without evidence
# ---------------------------------------------------------------------------

def fig_evidence() -> None:
    threshold = 0.5

    def scene(evidence):
        """Curved, tapering vessel with a gap in the middle of its course."""
        H, W = 90, 200
        prob = np.zeros((H, W), dtype=np.float32)
        xs = np.arange(W)
        center = 45 + 16 * np.sin(xs / 34.0)
        width = 7 - 2.4 * xs / W
        for x in xs:
            y0 = int(center[x] - width[x] / 2)
            y1 = int(center[x] + width[x] / 2) + 1
            prob[y0:y1, x] = 0.92
        for x in range(88, 112):
            y0 = int(center[x] - width[x] / 2)
            y1 = int(center[x] + width[x] / 2) + 1
            prob[y0:y1, x] = evidence
        rng = np.random.default_rng(3)
        return np.clip(prob + rng.normal(0, 0.012, prob.shape), 0, 1).astype(np.float32)

    fig, ax = plt.subplots(2, 2, figsize=(6.8, 3.6),
                           gridspec_kw={"width_ratios": [2.1, 1.0]})
    for row, (evidence, label) in enumerate([(0.45, "(a) evidence below the threshold"),
                                             (0.02, "(b) no evidence")]):
        prob = scene(evidence)
        base = prob > threshold
        r = recursive_path_refine(base, prob, LinkConfig(max_gap=34))

        rgb = np.ones((*base.shape, 3))
        rgb[r.mask] = (0.15, 0.35, 0.75)
        rgb[r.mask & ~base] = (0.95, 0.45, 0.05)

        a = ax[row, 0]
        im = a.imshow(prob, cmap="gray_r", vmin=0, vmax=1)
        a.add_patch(plt.Rectangle((80, 26), 40, 40, fill=False, ec="#c0392b",
                                  lw=1.0, ls="--"))
        verdict = "path accepted" if r.n_aceitos else "path rejected"
        fig.text(0.06, 0.93 - 0.47 * row,
                 f"{label}   ($p = {evidence}$ in the gap)   $\\rightarrow$   {verdict}",
                 fontsize=8.5, ha="left", va="center")
        a.axis("off")
        cb = fig.colorbar(im, ax=a, fraction=0.028, pad=0.01)
        cb.ax.axhline(threshold, color="#c0392b", lw=1.3)
        cb.set_ticks([0, threshold, 1])
        cb.ax.tick_params(labelsize=6)

        b = ax[row, 1]
        b.imshow(rgb[26:66, 80:120], interpolation="nearest")
        b.set_title(rf"$\beta_0$ = {n_components(r.mask)}", fontsize=7.5)
        b.axis("off")

    fig.subplots_adjust(hspace=0.30, wspace=0.02, bottom=0.04)
    save(fig, "fig-evidence.pdf")


# ---------------------------------------------------------------------------
# Fig. 5: dataset examples
# ---------------------------------------------------------------------------

def fig_examples(dataset: str, name: str, ids) -> None:
    ds = PairedDataset(dataset)
    fig, ax = plt.subplots(3, len(ids), figsize=(2.2 * len(ids), 6.2))
    for col, i in enumerate(ids):
        s = ds[str(i)]
        overlay = np.stack([s.image] * 3, axis=-1)
        overlay[s.mask] = (0.85, 0.15, 0.12)
        for row, (img, cmap, title) in enumerate([
            (s.image, "gray", "angiogram"),
            (~s.mask, "gray", "reference annotation"),
            (overlay, None, "overlay"),
        ]):
            a = ax[row, col]
            a.imshow(img, cmap=cmap) if cmap else a.imshow(img)
            if col == 0:
                a.set_ylabel(title, fontsize=8)
            if row == 0:
                # the XCAD id is the file name; the extension adds nothing
                a.set_title(f"image {str(s.id).removesuffix('.png')}", fontsize=7.5)
            a.set_xticks([])
            a.set_yticks([])
            for side in ("top", "right", "bottom", "left"):
                a.spines[side].set_visible(False)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, name)


# ---------------------------------------------------------------------------
# Fig. 6 and Fig. 7: controls and graph task on validation images
# ---------------------------------------------------------------------------

def paint(base_mask, extra=None, extra_color="#ff7f0e") -> np.ndarray:
    rgb = np.ones(base_mask.shape + (3,))
    rgb[base_mask] = matplotlib.colors.to_rgb("#4a4a4a")
    if extra is not None:
        rgb[extra & ~base_mask] = matplotlib.colors.to_rgb(extra_color)
    return rgb


def window(center, shape, size=90):
    y0 = int(np.clip(center[0] - size // 2, 0, shape[0] - size))
    x0 = int(np.clip(center[1] - size // 2, 0, shape[1] - size))
    return slice(y0, y0 + size), slice(x0, x0 + size)


def validation_case(weak, ds):
    """Accepted vessel-to-vessel link (both components touch the annotation with at
    least 30 px), 10 to 25 px long, whose window has the fewest other added pixels."""
    best = None
    for i in split_ids("val"):
        s = ds[i]
        p = weak.predict(s.image) * s.fov
        b = p > 0.5
        res = recursive_path_refine(b, p, METHOD, valid=s.fov)
        reconnected = res.mask
        lab, _ = ndimage.label(b, structure=_C8)
        for link in res.links:
            if not link.aceito or not 10 <= len(link.coords) <= 25:
                continue
            a, d = lab[link.origem], lab[link.destino]
            if a == 0 or d == 0 or a == d:
                continue
            if (s.mask & (lab == a)).sum() < 30 or (s.mask & (lab == d)).sum() < 30:
                continue
            cy, cx = [int(v) for v in link.coords.mean(axis=0)]
            w = window((cy, cx), b.shape)
            clutter = int((reconnected & ~b)[w].sum()) - len(link.coords)
            if best is None or clutter < best[0]:
                best = (clutter, s, p, b, reconnected, (cy, cx))
    return best[1:]


def fig_controls(s, p, b, reconnected, center) -> None:
    from run_graph_test import lim_match
    from sr3c.connectivity.controls import dilatacao_exata

    budget = int(reconnected.sum())
    dil = dilatacao_exata(b, budget, p, s.fov)   # exact-budget dilation
    thr = lim_match(p, budget, 0.5, s.fov)       # lowered threshold
    w = window(center, b.shape)
    fig, axs = plt.subplots(1, 4, figsize=(7.6, 2.1))
    panels = [("(a) initial mask", b, None), ("(b) reconnection", b, reconnected),
              ("(c) exact-budget dilation", b, dil), ("(d) lowered threshold", b, thr)]
    for ax, (title, base, extra) in zip(axs, panels):
        ax.imshow(paint(base[w], None if extra is None else extra[w]),
                  interpolation="nearest")
        no_axes(ax, title)
    save(fig, "fig-controls.pdf")
    print(f"    pixels: initial {int(b.sum())}, reconnection {budget}, dilation "
          f"{int(dil.sum())}, threshold {int(thr.sum())}; image {s.id}")


def route(mask, a, b):
    cost = np.where(mask, 1.0, np.inf)
    mcp = MCP_Geometric(cost)
    mcp.find_costs([tuple(a)], [tuple(b)])
    return np.array(mcp.traceback(tuple(b)))


def anchor(mask, point, tol=3):
    dist, idx = ndimage.distance_transform_edt(~mask, return_indices=True)
    y, x = point
    if dist[y, x] > tol:
        return None
    return int(idx[0][y, x]), int(idx[1][y, x])


def fig_graph_task(weak, ds) -> None:
    """Pair of landmarks that reconnection makes reachable, 40 to 140 px apart along
    the annotation; among the validation images, the longest such pair."""
    from sr3c.eval.graph import reference_landmarks

    blue, red = "#1f77b4", "#d62728"
    best = None
    for i in split_ids("val"):
        s_ = ds[i]
        p_ = weak.predict(s_.image) * s_.fov
        b_ = p_ > 0.5
        r_ = recursive_path_refine(b_, p_, METHOD, valid=s_.fov).mask
        ref_ = reference_landmarks(s_.mask)
        lab_b, _ = ndimage.label(b_, structure=_C8)
        lab_r, _ = ndimage.label(r_, structure=_C8)
        for a, c in ref_.pairs:
            pa_b, pc_b = anchor(b_, ref_.landmarks[a]), anchor(b_, ref_.landmarks[c])
            pa_r, pc_r = anchor(r_, ref_.landmarks[a]), anchor(r_, ref_.landmarks[c])
            if None in (pa_b, pc_b, pa_r, pc_r):
                continue
            if lab_b[pa_b] != lab_b[pc_b] and lab_r[pa_r] == lab_r[pc_r]:
                length = ref_.gt_length[a, c]
                if 40 < length < 140 and (best is None or length > best[0]):
                    best = (length, a, c, pa_r, pc_r, s_, b_, r_, ref_)
    if best is None:
        print("    no reconnected pair with a suitable length")
        return
    _, a, c, pa, pc, s, b, rec, ref = best
    la, lc = tuple(ref.landmarks[a]), tuple(ref.landmarks[c])
    r_gt = route(s.mask, la, lc)
    r_rec = route(rec, pa, pc)
    ys = np.r_[r_gt[:, 0], r_rec[:, 0]]
    xs = np.r_[r_gt[:, 1], r_rec[:, 1]]
    m = 12
    w = (slice(max(0, ys.min() - m), min(b.shape[0], ys.max() + m)),
         slice(max(0, xs.min() - m), min(b.shape[1], xs.max() + m)))
    off = np.array([w[0].start, w[1].start])
    fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
    axs[0].imshow(paint(s.mask[w]), interpolation="nearest")
    for k, (y, x) in enumerate(ref.landmarks):
        if w[0].start <= y < w[0].stop and w[1].start <= x < w[1].stop:
            color = red if ref.kinds[k] == "tip" else blue
            axs[0].plot(x - off[1], y - off[0], "s", ms=3, color=color)
    axs[0].plot(r_gt[:, 1] - off[1], r_gt[:, 0] - off[0], color="#2ca02c", lw=1.4)
    no_axes(axs[0], "(a) annotation,\nlandmarks and route")
    colors = plt.get_cmap("tab20")
    rgb = np.ones(b[w].shape + (3,))
    lb, nb = ndimage.label(b[w], structure=_C8)
    for r in range(1, nb + 1):
        rgb[lb == r] = colors((r - 1) % 20)[:3]
    axs[1].imshow(rgb, interpolation="nearest")
    for (y, x) in (la, lc):
        axs[1].plot(x - off[1], y - off[0], "o", ms=5, mfc="none", mec="k")
    no_axes(axs[1], "(b) initial mask:\npair not reachable")
    axs[2].imshow(paint(b[w], rec[w]), interpolation="nearest")
    axs[2].plot(r_rec[:, 1] - off[1], r_rec[:, 0] - off[0], color="#2ca02c", lw=1.4)
    for (y, x) in (la, lc):
        axs[2].plot(x - off[1], y - off[0], "o", ms=5, mfc="none", mec="k")
    no_axes(axs[2], "(c) after reconnection:\npair reachable")
    save(fig, "fig-graph-task.pdf")
    print(f"    pair {best[0]:.0f} px apart along the annotation; image {s.id}")


# ---------------------------------------------------------------------------
# Fig. 8: reachability, from the CSV files of the experiments
# ---------------------------------------------------------------------------

def mean_of(df: pd.DataFrame, filters: dict, column: str) -> float:
    d = df
    for k, v in filters.items():
        d = d[d[k] == v]
    return float(d[column].mean())


def fig_reachability() -> None:
    """Mean reachability of the network output ("baseline"), the lowered threshold
    ("CTRL limiar") and the minimal path ("caminho"), as stored by the scripts."""
    needed = [RESULTS / "graph_dca1_test.csv", RESULTS / "graph_xcad_test.csv",
              RESULTS / "externos_frunet_dca1_test.csv",
              RESULTS / "externos_deepsa_xcad_test.csv"]
    missing = [p.name for p in needed if not p.exists()]
    if missing:
        print(f"  fig-reachability.pdf skipped: run the experiments first ({missing})")
        return
    gray, orange, blue = "#b4b2ab", "#eb6834", "#2a78d6"
    text, text2 = "#0b0b0b", "#52514e"
    methods = ("baseline", "CTRL limiar", "caminho")
    groups = []
    for ds, label in (("dca1", "DCA1"), ("xcad", "XCAD")):
        g = pd.read_csv(RESULTS / f"graph_{ds}_test.csv")
        for net, short in (("U-Net fraca", "weak"), ("U-Net treinada", "intermediate"),
                           ("U-Net forte", "strong")):
            groups.append((f"{short}\n{label}",
                           [mean_of(g, {"classificador": net, "m": m}, "pairs_reachable")
                            for m in methods]))
    for csv, label in (("externos_frunet_dca1_test.csv", "FR-UNet\nDCA1"),
                       ("externos_deepsa_xcad_test.csv", "DeepSA\nXCAD")):
        e = pd.read_csv(RESULTS / csv)
        groups.append((label, [mean_of(e, {"m": m}, "pairs_reachable") for m in methods]))

    rc = {"axes.edgecolor": text2, "axes.labelcolor": text, "xtick.color": text2,
          "ytick.color": text2, "axes.spines.top": False, "axes.spines.right": False}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(7.4, 3.0))
        x = np.arange(len(groups))
        width = 0.26
        series = (("network output", gray), ("lowered threshold", orange),
                  ("minimal path", blue))
        for k, (name, color) in enumerate(series):
            ax.bar(x + (k - 1) * (width + 0.02), [g[1][k] for g in groups], width=width,
                   color=color, label=name, edgecolor="white", linewidth=0.6)
        ax.axvline(5.5, color=text2, lw=0.6, ls=":")
        ax.set_xticks(x, [g[0] for g in groups])
        ax.set_ylabel("reachability")
        ax.set_ylim(0, 0.85)
        ax.yaxis.grid(True, color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        ax.text(2.5, 0.80, "U-Nets of this work", ha="center", fontsize=8, color=text2)
        ax.text(6.5, 0.80, "public models", ha="center", fontsize=8, color=text2)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False)
        save(fig, "fig-reachability.pdf")
    for label, v in groups:
        print(f"    {label.replace(chr(10), ' '):<20} " + "  ".join(f"{a:.3f}" for a in v))


# ---------------------------------------------------------------------------
# Fig. 9: test images with the smallest, median and largest coverage gain
# ---------------------------------------------------------------------------

def fig_qualitative(ds, weak) -> None:
    cases = []
    for i in split_ids("test"):
        s = ds[i]
        prob = weak.predict(s.image) * s.fov
        base = prob > 0.5
        r = recursive_path_refine(base, prob, METHOD, valid=s.fov)
        gain = (evaluate(r.mask, s.mask)["lcc_coverage"]
                - evaluate(base, s.mask)["lcc_coverage"])
        cases.append((gain, s.id, s, prob, base, r))
    cases.sort(key=lambda c: c[0])
    chosen = [("Smallest gain", cases[0]), ("Median gain", cases[len(cases) // 2]),
              ("Largest gain", cases[-1])]

    def largest(m):
        lab, n = ndimage.label(m, structure=_C8)
        if n == 0:
            return np.zeros_like(m)
        sizes = ndimage.sum_labels(m, lab, index=range(1, n + 1))
        return lab == (1 + int(np.argmax(sizes)))

    fig, ax = plt.subplots(3, 4, figsize=(7.0, 5.4))
    for row, (label, (gain, _, s, prob, base, r)) in enumerate(chosen):
        new = r.mask & ~base
        before = np.ones((*base.shape, 3))
        before[base] = (0.70, 0.70, 0.70)
        before[largest(base)] = (0.15, 0.35, 0.75)
        after = np.ones((*base.shape, 3))
        after[r.mask] = (0.70, 0.70, 0.70)
        after[largest(r.mask)] = (0.15, 0.35, 0.75)
        after[ndimage.binary_dilation(new, np.ones((2, 2)))] = (0.90, 0.35, 0.05)

        mb, mr = evaluate(base, s.mask), evaluate(r.mask, s.mask)
        panels = [
            (s.image, "gray", f"Angiogram (id {s.id})"),
            (~s.mask, "gray", "Reference"),
            (before, None, f"Before: cov. {mb['lcc_coverage']:.3f}, "
                           rf"$\beta_0$ {mb['n_components']:.0f}"),
            (after, None, f"After: cov. {mr['lcc_coverage']:.3f}, "
                          rf"$\beta_0$ {mr['n_components']:.0f}"),
        ]
        for col, (img, cmap, title) in enumerate(panels):
            a = ax[row, col]
            a.imshow(img, cmap=cmap) if cmap else a.imshow(img)
            a.set_title(title, fontsize=6.8)
            a.axis("off")
        ax[row, 0].text(-0.08, 0.5, f"{label}\n({gain:+.3f})", transform=ax[row, 0].transAxes,
                        rotation=90, va="center", ha="center", fontsize=7.5,
                        fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.28)
    save(fig, "fig-qualitative.pdf")
    print("    smallest / median / largest gain: "
          + ", ".join(f"{c[0]:+.3f}" for _, c in chosen))


def main() -> int:
    global PNG_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default=None,
                    help="draw only the figures whose file name contains this text")
    ap.add_argument("--png", type=Path, default=None,
                    help="also write PNG copies (110 dpi) into this folder")
    args = ap.parse_args()
    PNG_DIR = args.png

    def want(name: str) -> bool:
        return args.only is None or args.only in name

    print(f"writing into {OUT}")
    if want("fig-fragmentation"):
        fig_fragmentation()
    if want("fig-pipeline"):
        fig_pipeline()
    if want("fig-tangent"):
        fig_tangent()
    if want("fig-evidence"):
        fig_evidence()
    if want("fig-examples-dca1"):
        fig_examples("dca1", "fig-examples-dca1.pdf", [6, 20, 74])
    if want("fig-examples-xcad"):
        fig_examples("xcad", "fig-examples-xcad.pdf", PairedDataset("xcad").ids[:3])
    if any(want(n) for n in ("fig-controls", "fig-graph-task", "fig-qualitative")):
        ds = PairedDataset("dca1")
        weak = unet("unet_fraca.pt", 8)
        if want("fig-controls"):
            fig_controls(*validation_case(weak, ds))
        if want("fig-graph-task"):
            fig_graph_task(weak, ds)
        if want("fig-qualitative"):
            fig_qualitative(ds, weak)
    if want("fig-reachability"):
        fig_reachability()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
