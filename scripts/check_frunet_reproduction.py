"""Checks that the public FR-UNet checkpoint reproduces its published Dice on DCA1.

    python scripts/check_frunet_reproduction.py

FR-UNet (Liu et al., IEEE JBHI 2022) was trained by its authors on DCA1 images 1 to 100
and reports Dice 0.8022 on images 101 to 134. This script runs the official checkpoint
with the official preprocessing (normalization by the mean and standard deviation of
the evaluated images, then min-max per image) and averages the per-image Dice of
p > 0.5 over the 34 test images, first on the whole image, as the authors do, and then
inside the field-of-view mask used in all the other evaluations of the article.

Requires experiments/externos/FR-UNet (see the README, "External models").
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sr3c.data.dataset import PairedDataset  # noqa: E402
from sr3c.metrics import dice  # noqa: E402
from sr3c.segmenters.externos import FRUNetSegmenter  # noqa: E402


def main() -> int:
    ds = PairedDataset("dca1")
    ids = [str(i) for i in range(101, 135)]
    stack = np.stack([ds[i].image for i in ids])
    net = FRUNetSegmenter(stack.mean(), stack.std(ddof=1))
    whole, inside = [], []
    for i in ids:
        s = ds[i]
        prob = net.predict(s.image)
        whole.append(dice(prob > 0.5, s.mask))
        inside.append(dice((prob * s.fov) > 0.5, s.mask))
    print(f"FR-UNet on DCA1 images 101-134 ({len(ids)} images)")
    print(f"  Dice, whole image (published: 0.8022): {np.mean(whole):.4f}")
    print(f"  Dice, inside the field of view:        {np.mean(inside):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
