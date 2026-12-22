"""Diagnosis of the accepted links on the DCA1 validation split (weak U-Net).

    python scripts/diagnose_links.py

Recomputes two analyses quoted in the results and the discussion of the article:

1. each accepted path is classified by the two components it joins, as vessel (the
   component touches the annotation) or noise, using the mask of the pass in which the
   path was found. For each class the script reports its share of the links, the
   fraction of the path pixels added outside the mask that lie within one pixel
   (8-neighborhood) of the annotation, and the median size of the smaller component;
2. the maximum probability of each component of the initial mask, with the median for
   vessel fragments and for noise blobs (the reason seed pruning separates them).

The annotation is used only here, to describe what the method did. The method itself
never sees it.

Output: results/diagnose_links_dca1_val.csv (one row per accepted path),
results/diagnose_components_dca1_val.csv (one row per component of the initial mask)
and a summary printed on the screen. On the machine of the article the run gave 343
paths, split 38% / 31% / 30%; small differences between GPUs change a few paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.connectivity.paths import (  # noqa: E402
    LinkConfig, cost_from_probability, link_fragments, recursive_path_refine)
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

METHOD = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
C8 = np.ones((3, 3), dtype=bool)
KINDS = ("vessel-vessel", "vessel-noise", "noise-noise")


def label_at(lab: np.ndarray, point: tuple[int, int]) -> int:
    """Label of the component at `point`, or of the nearest component when the point
    is not on the mask."""
    if lab[point]:
        return int(lab[point])
    _, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    return int(lab[iy[point], ix[point]])


def main() -> int:
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        ids = [str(i) for i in yaml.safe_load(fh)["val"]]
    ds = PairedDataset("dca1")
    net = UNetSegmenter(ROOT / "experiments/checkpoints/unet_fraca.pt", base=8)

    links, comps = [], []
    for i in ids:
        s = ds[i]
        p = net.predict(s.image) * s.fov
        b = p > 0.5
        near = ndimage.binary_dilation(s.mask, C8)  # within one pixel of the annotation

        lab, n = ndimage.label(b, structure=C8)
        idx = np.arange(1, n + 1)
        for size, touch, pmax in zip(ndimage.sum_labels(b, lab, idx),
                                     ndimage.maximum(s.mask, lab, idx),
                                     ndimage.maximum(p, lab, idx)):
            comps.append({"id": i, "size": int(size), "vessel": bool(touch),
                          "p_max": float(pmax)})

        # The passes of recursive_path_refine, repeated so that each path is classified
        # by the components of the mask it was found on.
        cost = cost_from_probability(p)
        current = b.copy()
        for _ in range(METHOD.max_iters):
            nxt, found = link_fragments(current, cost, METHOD, valid=s.fov)
            lab, n = ndimage.label(current, structure=C8)
            idx = np.arange(1, n + 1)
            sizes = ndimage.sum_labels(current, lab, idx)
            touches = ndimage.maximum(s.mask, lab, idx) > 0
            for link in found:
                if not link.aceito:  # aceito = accepted
                    continue
                a, d = label_at(lab, tuple(link.origem)), label_at(lab, tuple(link.destino))
                kind = "-".join(sorted(("vessel" if touches[a - 1] else "noise",
                                        "vessel" if touches[d - 1] else "noise"),
                                       reverse=True))
                line = np.zeros_like(b)
                line[link.coords[:, 0], link.coords[:, 1]] = True
                line &= ~current  # path pixels that the link adds
                links.append({"id": i, "kind": kind, "added": int(line.sum()),
                              "added_near_vessel": int((line & near).sum()),
                              "smaller_component": int(min(sizes[a - 1], sizes[d - 1]))})
            if not any(link.aceito for link in found) or np.array_equal(nxt, current):
                break
            current = nxt
        # same result as the method itself
        assert np.array_equal(nxt, recursive_path_refine(b, p, METHOD, valid=s.fov).mask)

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df, c = pd.DataFrame(links), pd.DataFrame(comps)
    df.to_csv(out / "diagnose_links_dca1_val.csv", index=False)
    c.to_csv(out / "diagnose_components_dca1_val.csv", index=False)

    print(f"{len(ids)} validation images, {len(df)} accepted paths "
          f"({len(df) / len(ids):.1f} per image)\n")
    print(f"{'link':<16}{'share':>8}{'added px within 1 px':>24}{'median smaller comp.':>24}")
    for kind in KINDS:
        g = df[df.kind == kind]
        print(f"{kind:<16}{100 * len(g) / len(df):>7.0f}%"
              f"{100 * g.added_near_vessel.sum() / max(g.added.sum(), 1):>23.0f}%"
              f"{g.smaller_component.median():>21.0f} px")
    print(f"\nmaximum probability of the initial-mask components (median): "
          f"vessel fragments {c[c.vessel].p_max.median():.2f}, "
          f"noise blobs {c[~c.vessel].p_max.median():.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
