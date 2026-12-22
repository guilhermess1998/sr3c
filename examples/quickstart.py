"""Quick start: refine the segmentation of one DCA1 test image.

    python examples/quickstart.py            # first image of the DCA1 test split
    python examples/quickstart.py 11         # a specific DCA1 image id

What it does, following Section 3 of the article:

1. the weak U-Net (experiments/checkpoints/unet_fraca.pt) gives a probability map p,
   and the initial mask is p > 0.5;
2. minimal-path reconnection links fragments through gaps where p stayed below the
   threshold (recursive_path_refine);
3. seed pruning keeps only the components with at least one pixel with p > 0.95
   (seed_prune).

It prints overlap and connectivity measures for the three masks and writes
quickstart.png next to this file. Requires the DCA1 images in data/raw/dca1
(see the README, "Data").
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))  # works with or without `pip install -e .`

from sr3c.connectivity.paths import LinkConfig, recursive_path_refine  # noqa: E402
from sr3c.connectivity.pruning import seed_prune  # noqa: E402
from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.eval.graph import evaluate_graph, reference_landmarks  # noqa: E402
from sr3c.metrics import evaluate  # noqa: E402
from sr3c.segmenters.unet import UNetSegmenter  # noqa: E402

# Parameters of the article (Table 2). The defaults of LinkConfig are NOT these.
CONFIG = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)
SEED_THRESHOLD = 0.95


def main() -> int:
    with (ROOT / "configs/datasets/dca1_splits.yaml").open(encoding="utf-8") as fh:
        test_ids = [str(i) for i in yaml.safe_load(fh)["test"]]
    image_id = sys.argv[1] if len(sys.argv) > 1 else test_ids[0]

    sample = PairedDataset("dca1")[image_id]
    network = UNetSegmenter(ROOT / "experiments/checkpoints/unet_fraca.pt", base=8)

    # 1. Network output. Outside the field of view the probability is set to zero.
    p = network.predict(sample.image) * sample.fov
    initial = p > 0.5

    # 2. Minimal-path reconnection. `valid` forbids paths outside the field of view.
    result = recursive_path_refine(initial, p, CONFIG, valid=sample.fov)
    reconnected = result.mask
    accepted = sum(link.aceito for link in result.links)  # aceito = accepted

    # 3. Seed pruning.
    final = seed_prune(reconnected, p, SEED_THRESHOLD)

    reference = reference_landmarks(sample.mask)  # landmarks of the graph task
    print(f"DCA1 image {image_id}: {accepted} paths accepted "
          f"in {result.n_iters} passes\n")
    print(f"{'mask':<22}{'pixels':>8}{'Dice':>8}{'clDice':>8}{'beta0':>7}"
          f"{'LCC cov.':>10}{'reach.':>8}")
    for name, mask in (("network output", initial), ("+ reconnection", reconnected),
                       ("+ seed pruning", final)):
        m = evaluate(mask, sample.mask)
        g = evaluate_graph(mask, reference)
        print(f"{name:<22}{int(mask.sum()):>8}{m['dice']:>8.3f}{m['cldice']:>8.3f}"
              f"{int(m['n_components']):>7}{m['lcc_coverage']:>10.3f}"
              f"{g['pairs_reachable']:>8.3f}")
    print(f"{'reference':<22}{int(sample.mask.sum()):>8}")

    # Figure: added pixels in orange, removed components in light gray.
    def paint(base, extra=None, removed=None):
        rgb = np.ones(base.shape + (3,))
        rgb[base] = (0.25, 0.25, 0.25)
        if extra is not None:
            rgb[extra & ~base] = (0.92, 0.41, 0.20)
        if removed is not None:
            rgb[removed] = (0.80, 0.80, 0.80)
        return rgb

    panels = [(sample.image, "angiogram"), (paint(sample.mask), "reference"),
              (paint(initial), "network output (p > 0.5)"),
              (paint(initial, reconnected), "reconnection (new pixels)"),
              (paint(final, removed=reconnected & ~final), "seed pruning (removed)")]
    fig, axes = plt.subplots(1, 5, figsize=(13, 3))
    for ax, (img, title) in zip(axes, panels):
        ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    out = Path(__file__).with_name("quickstart.png")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"\nfigure written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
