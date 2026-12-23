# SR3C: minimal-path reconnection of coronary vessel segmentations

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25580560.svg)](https://doi.org/10.5281/zenodo.25580560)

This repository contains the code of the article

> G. S. da Silva, É. O. Rodrigues, M. H. D. M. Ribeiro. *Minimal-path reconnection of
> coronary vessel segmentations in X-ray angiography evaluated against pixel-matched
> controls*. Submitted to Computers in Biology and Medicine.

Segmentation networks for coronary angiography often return the vessel tree broken into
pieces. The method in this repository takes the probability map of any such network and
reconnects the pieces through paths of minimal cost, without running the network again.
The repository also contains everything needed to check whether a reconnection method
really reconnects, which is the main point of the article: every gain is compared with
controls that add exactly the same number of pixels to the mask.

You can use it in two ways:

- to apply the method to the output of your own network (see
  [Using the method on your own probability maps](#using-the-method-on-your-own-probability-maps));
- to reproduce every number and figure of the article with one command (see
  [Reproducing the article](#reproducing-the-article)).

![Reconnection steps on a synthetic case](docs/img/pipeline.png)

## Contents

1. [The method in three steps](#the-method-in-three-steps)
2. [Why pixel-matched controls](#why-pixel-matched-controls)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Data](#data)
6. [Trained networks](#trained-networks)
7. [External models](#external-models)
8. [Quick start](#quick-start)
9. [Using the method on your own probability maps](#using-the-method-on-your-own-probability-maps)
10. [Reproducing the article](#reproducing-the-article)
11. [Reading the result files](#reading-the-result-files)
12. [Tests](#tests)
13. [Citation and license](#citation-and-license)

## The method in three steps

The input is a probability map `p` produced by a trained network, with values in [0, 1]
and the same scale in every image (a sigmoid output, for example). The initial mask is
`p > 0.5`.

1. Endpoints and directions. The mask is skeletonized, and each skeleton endpoint of a
   fragment with at least 20 pixels gets a tangent, the direction in which its vessel would
   continue (estimated over the last six skeleton pixels).
2. Minimal paths. From each endpoint, Dijkstra's algorithm searches a 51 × 51 window
   on the cost `1 − p` and finds the cheapest route to another fragment. The route follows
   the stretches of vessel whose probability stayed just below the threshold. A path is
   accepted only if the mean cost of the pixels it adds is at most 0.85 (mean probability
   of at least 0.15 in the gap) and if it leaves the endpoint within 53° of the tangent.
   Accepted paths are drawn three pixels wide, and the search is repeated (at most five
   passes) until no new path is accepted.
3. Seed pruning. Connected components with no pixel above 0.95 are removed. Because it
   runs after the reconnection, a weak fragment that was joined to the tree survives.

The method only uses the mask and the probability map. The network is not retrained and
not run again, so it works with models trained by other people.

## Why pixel-matched controls

A larger mask joins more fragments, even without any reconnection method. A gain in
connectivity therefore says little unless it is compared with a mask that grew by the same
amount. The article compares each refined mask with two controls that add exactly the
same number of pixels to the same initial mask.

- Exact-budget dilation, which dilates the mask until the budget is spent;
- Lowered threshold, which lowers the threshold on the same probability map until the
  mask has the same size. It uses the same evidence below the threshold as the method and
  differs only in not using paths.

![The two controls spread the same pixels along the borders and reconnect nothing](docs/img/controls.png)

Connectivity is measured by a graph task: the fraction of pairs of anatomical landmarks
(endpoints and bifurcations of the annotation) that can be reached from one another inside
the segmentation. The main result of the article, which the code reproduces:

| Dataset | Network | Network output | Lowered threshold | Minimal path |
|---|---|---:|---:|---:|
| DCA1 | weak U-Net | 0.396 | 0.413 | **0.604** |
| DCA1 | intermediate U-Net | 0.545 | 0.544 | **0.620** |
| DCA1 | strong U-Net | 0.509 | 0.509 | **0.613** |
| XCAD | weak U-Net | 0.403 | 0.431 | **0.642** |
| XCAD | intermediate U-Net | 0.347 | 0.357 | **0.427** |
| XCAD | strong U-Net | 0.363 | 0.370 | **0.430** |
| DCA1 | FR-UNet | 0.618 | 0.639 | **0.769** |
| XCAD | DeepSA | 0.605 | 0.608 | **0.665** |

The lowered threshold, with the same pixels, barely changes reachability. The paths do.

## Repository layout

```
configs/datasets/        where each dataset lives on disk, and the DCA1 split (88/19/27)
src/sr3c/                the library
  connectivity/          paths.py (the method), pruning.py, controls.py, recursion.py (R3C)
  data/                  dataset loader and field-of-view mask
  eval/graph.py          graph task: landmarks, reachability, geodesic length errors
  metrics/               Dice, clDice, Betti numbers, largest-component coverage
  segmenters/            U-Net, wrappers for FR-UNet and DeepSA, test-time augmentation
scripts/                 one script per experiment, plus reproduce_article.py
examples/quickstart.py   the method on one image, step by step
experiments/checkpoints/ weights of the three U-Nets
experiments/externos/    FR-UNet and DeepSA, cloned by you (not versioned)
data/raw/                DCA1 and XCAD, downloaded by you (not versioned)
results/                 CSV files written by the scripts (not versioned)
figures/                 figures written by scripts/make_figures.py (not versioned)
tests/                   unit tests
```

The project started as a master's dissertation written in Portuguese at the Federal
University of Technology – Paraná (UTFPR). The scripts that run the experiments keep
their Portuguese comments and the Portuguese labels in their output files.
[Reading the result files](#reading-the-result-files) translates every label. Comments
that cite an "ADR" refer to the decision log kept during the dissertation, which is not
part of this repository.

## Installation

Python 3.11 or newer. The full reproduction was last checked with Python 3.12.10,
PyTorch 2.14.1 with CUDA 12.6, NumPy 2.5.5, SciPy 1.18.1, scikit-image 0.26.0 and
pandas 3.1.2, on a laptop with an NVIDIA RTX 4050. The numbers of the article were computed
earlier on another computer, with an NVIDIA GTX 1050, Python 3.14 and PyTorch 2.13.
[What to expect](#what-to-expect) shows how close the two runs are.

```bash
git clone https://github.com/guilhermess1998/sr3c.git
cd sr3c
python -m venv .venv
# Linux / macOS
source .venv/bin/activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1

# 1. PyTorch: pick the command for your system at https://pytorch.org/get-started/locally/
#    for example, with an NVIDIA GPU and CUDA 12.6:
pip install torch --index-url https://download.pytorch.org/whl/cu126

# 2. this package and its dependencies
pip install -e ".[test]"
```

A GPU is not required. Without one, the networks run on the CPU and the full reproduction
takes longer. The reconnection itself always runs on the CPU.

## Data

Both datasets are public. The script below downloads them into `data/raw/`:

```bash
python scripts/fetch_data.py --dataset all
```

| Dataset | Images | Size | Use in the article | Reference |
|---|---:|---|---|---|
| DCA1 | 134 | 300 × 300 | training (88), validation (19) and test (27) of the U-Nets | Cervantes-Sanchez et al., *Applied Sciences* 9(24):5507, 2019 |
| XCAD | 126 annotated | 512 × 512 | test only, for networks trained on DCA1 | Ma et al., *ICCV* 2021 |

If a download fails (the DCA1 server answers only on plain HTTP, port 8181), download the
zip files with a browser from the pages cited in `scripts/fetch_data.py`, put them in
`data/raw/`, and run the script again: it extracts them. The expected layout is

```
data/raw/dca1/Database_134_Angiograms/1.pgm, 1_gt.pgm, ..., 134.pgm, 134_gt.pgm
data/raw/xcad/XCAD/test/images/*.png
data/raw/xcad/XCAD/test/masks/*.png
```

The DCA1 page mentions 130 images, but the zip contains 134 pairs, and all of them are
used. The split of DCA1 is fixed in `configs/datasets/dca1_splits.yaml`, with every image
id written out.

## Trained networks

The weights of the three U-Nets of the article are in `experiments/checkpoints/`. The
names come from the dissertation:

| File | Network in the article | First-level channels | Parameters | Best epoch | Validation Dice |
|---|---|---:|---:|---:|---:|
| `unet_fraca.pt` | weak U-Net | 8 | 0.49 M | 15 of 15 | 0.652 |
| `unet_dca1.pt` | intermediate U-Net | 16 | 1.94 M | 100 of 150 | 0.756 |
| `unet_forte.pt` | strong U-Net | 24 | 4.37 M | 165 of 300 | 0.770 |

The weak network was undertrained on purpose, to test whether the gain of the method
decreases as the network improves. The `.json` file next to each checkpoint holds the
training history. To train them again (the strong one took about an hour on an NVIDIA
GTX 1050 with 4 GB):

```bash
python scripts/reproduce_article.py --only train-weak train-intermediate train-strong
```

Training used seed 0 without the deterministic mode of PyTorch, so new weights will be
close to the published ones but not identical. To reproduce the article exactly, keep the
published weights.

## External models

Two public models from other authors are evaluated with the method. Their code and weights
are not redistributed here. Clone them into `experiments/externos/`:

```bash
git clone https://github.com/lseventeen/FR-UNet experiments/externos/FR-UNet
git -C experiments/externos/FR-UNet checkout 1856bc206055fdfccde184d0ebf9ac8c3207387d

git clone https://github.com/newfyu/DeepSA experiments/externos/DeepSA
git -C experiments/externos/DeepSA checkout dfb93ebb69c63e90888204812f354f8502eb4650
```

The `checkout` lines pin the versions used in the article. Both repositories include their
checkpoints. The files used are

- FR-UNet (Liu et al., *IEEE JBHI* 2022): `models/` and the DCA1 checkpoint
  `pretrained_weights/DCA1/checkpoint-epoch40.pth`, trained by its authors on DCA1 images
  1 to 100. It is evaluated on images 101 to 134.
- DeepSA (Zeng et al., *Scientific Reports* 2024): `models.py` and the FS-Model checkpoint
  `ckpt/fscad_36249.ckpt`, fine-tuned on FS-CAD. It never saw DCA1 or XCAD.

A checkpoint is a Python pickle, which can run code when loaded. Before loading,
`src/sr3c/segmenters/externos.py` lists the classes referenced by the file and refuses it
if any class is unexpected.

## Quick start

With DCA1 downloaded, this runs the weak U-Net on one test image, applies the two stages
and compares the three masks:

```bash
python examples/quickstart.py
```

```
DCA1 image 6: 13 paths accepted in 4 passes

mask                    pixels    Dice  clDice  beta0  LCC cov.  reach.
network output            6108   0.574   0.694     26     0.734   0.200
+ reconnection            6387   0.585   0.708     15     0.854   0.667
+ seed pruning            6048   0.601   0.727      5     0.854   0.667
reference                 3282
```

`beta0` is the number of connected components, `LCC cov.` the fraction of the annotation
inside the largest component and `reach.` the reachability of the graph task. The script
also writes `examples/quickstart.png` with the five stages side by side.

## Using the method on your own probability maps

```python
import numpy as np
from sr3c.connectivity.paths import LinkConfig, recursive_path_refine
from sr3c.connectivity.pruning import seed_prune

# p: float array in [0, 1], the output of your network for one image
# fov (optional): bool array, True where paths may pass (the field of view)
config = LinkConfig(max_gap=25, max_mean_cost=0.85, min_direction=0.6)

mask = p > 0.5
result = recursive_path_refine(mask, p, config, valid=fov)  # valid=None if no field of view
refined = seed_prune(result.mask, p, 0.95)

print(sum(link.aceito for link in result.links), "paths accepted")  # aceito = accepted
```

Pass the configuration explicitly. The defaults of `LinkConfig` (`max_mean_cost=0.75`,
`min_direction=0.3`) are older values kept for the unit tests and are not the values
of the article.

Points to check before using the method on another dataset:

- the probability must have the same scale in every image. A map normalized separately in
  each image (for example, by its own maximum) does not work, because the acceptance
  criterion compares `p` with fixed values;
- the geometric parameters are in pixels. They were chosen on 300 × 300 images and applied
  unchanged to XCAD, whose vessels are about 1.8 times wider, but very different
  resolutions may call for a different window (`max_gap`);
- the method adds pixels and can attach noise blobs to the tree. Seed pruning removes most
  of what it can, and the article reports the cost on the graph task (Table 5).

## Reproducing the article

One command runs every experiment in the right order and writes the tables to `results/`
and the figures to `figures/`:

```bash
python scripts/reproduce_article.py --list    # what will run
python scripts/reproduce_article.py           # about 90 minutes with a laptop GPU
```

If the run stops, `--skip-existing` resumes it without repeating the finished steps. The
console output of each step goes to `results/logs/<step>.log`. Other options: `--only
<step> ...` runs a few steps, `--train` retrains the U-Nets first, and `--extras` also
runs the variants that were tried during development and discarded (Section 4.7 of the
article), which adds about 35 minutes. Most of the time goes to XCAD, whose images are
larger. The longest step is `graph-xcad`, with about 22 minutes. These times were
measured with an Intel Core i5-13420H and an NVIDIA RTX 4050 Laptop GPU.

The table below says where each result of the article comes from. "Step" is the name used
by `reproduce_article.py`. Labels between quotes are the values of the columns described
in [Reading the result files](#reading-the-result-files).

| Result in the article | Step | File in `results/` | How to read it |
|---|---|---|---|
| Table 3, validation Dice | (weights) | `experiments/checkpoints/*.json` | best `val_dice` |
| Table 3 and Section 4.2, calibration error | `calibration` | `revisao_calibracao_dca1_val.csv` | column `ece` |
| Section 4.2, FR-UNet reproduces its published Dice | `frunet-check` | console | printed |
| Section 4.3, best threshold and best size pruning | `baselines-val` | `explora_classicas_dca1_val.csv` | highest `dice` per `rede` |
| Sections 3.7 and 5.2, acceptance criteria | `sweep` | `sweep_criterios_dca1_val.csv` | `d_ctrl` (coverage gain) and `dice` |
| Sections 3.7 and 5.2, window size | `window` | `revisao_janela_dca1_val.csv` | `ganho` and `d_dice` per `janela` |
| Section 3.7, seed threshold and order of the stages | `combinations-val` | `explora_combinacoes_dca1_val.csv` | one row per `config` |
| Section 5.1, fragmentation | `controls-*` | `revisao_controles_*_test.csv` | `n_components`, `lcc_coverage` where `m` = "baseline" |
| Table 4, U-Nets | `controls-dca1`, `controls-xcad` | `revisao_controles_*_test.csv` | mean `pairs_reachable` per `classificador` and `m` |
| Table 4, FR-UNet and DeepSA | `controls-external` | `revisao_externos_test.csv` | same |
| Section 5.4, origin of the gain | `controls-*` | `revisao_controles_*_test.csv` | `m` = "caminho reto" against "caminho" |
| Table 5, errors of the graph task | `controls-*` | `revisao_controles_*_test.csv` | `geo_rel_error_median`, `geo_shortcut_frac`, `bifurcation_error` |
| Section 5.6, classes of the accepted links | `links-val` | `diagnose_links_dca1_val.csv` | summary printed in `results/logs/links-val.log` |
| Table 6, Dice and clDice | `usual-dca1`, `usual-xcad` | `classicas_*_test.csv` | `classificador` = "U-Net fraca", one row per `m` |
| Table 7, coverage gain | `controls-*` | `revisao_controles_*_test.csv` | `lcc_coverage` of "caminho" minus "baseline" or "CTRL limiar" |
| Section 5.7, CAL connectivity | `cal` | `cal_conectividade_dca1.csv` | column `cal_c` |
| Table 8 | `frunet`, `deepsa-xcad`, `tta-*` | `externos_*_test.csv`, `tta_*_test.csv` | one row per `m` |
| Section 5.9, R3C | `r3c-dca1`, `r3c-xcad` | `revisao_r3c_*_test.csv` | "R3C global" against its controls |
| Table 9, runtime | `runtime` | `tempo_execucao.csv` | `t_rede`, `t_religacao`, `t_poda` (seconds), `aceitos` |
| every p-value and confidence interval | `statistics` | `revisao_estatistica.md` | one table per family of tests |
| Discussion, oracle and border errors | `margin-val` | `analise_margem_dca1_val.csv` | `metodo` = "caminho -> semente" |
| Discussion, annotation shifted by one pixel | `shift` | `deslocamento_anotacao_dca1.csv` | mean `dice_desloc_1px` |
| Figures 1 to 9 | `figures` | `figures/*.pdf` | see the docstring of `scripts/make_figures.py` |

### What to expect

The whole reproduction was run on a second computer, with the published weights and the
versions listed in [Installation](#installation). We then compared 264 numbers from the
tables and from Section 5 of the article with the original results. After rounding as in
the article, 244 were equal and 20 differed by one to three units in the last printed
digit. The largest difference was in the reachability of the weak U-Net on XCAD with the
minimal path, which was 0.645 instead of 0.642. Every comparison that is significant
after Holm correction in the article was also significant in the reproduction, and
the other way round.

These differences come from the GPU and from the library versions. Network outputs change
in the last bits from one GPU to another, and a probability that lands on the other side
of 0.5 changes a few pixels and, sometimes, one path. Most of the 20 differences were in
the weak U-Net on XCAD.

The statistics step must run after all the test steps. It draws every bootstrap sample
from a single random generator, so its intervals depend on all the files being present.

## Reading the result files

The CSV files have one row per image and per method. These are the labels written by the
scripts and their names in the article.

Column `m` (method):

| Label | In the article |
|---|---|
| `baseline` | network output (`p > 0.5`) |
| `caminho` | minimal-path reconnection |
| `caminho reto` | straight-path ablation |
| `semente` | seed pruning alone |
| `caminho+semente` | full method (reconnection and seed pruning) |
| `CTRL dil exata` | exact-budget dilation |
| `CTRL limiar` | lowered threshold |
| `CTRL dilatacao` | dilation by whole iterations, an earlier control replaced by the exact-budget one |
| `CTRL limiar otimo` | best single threshold |
| `CTRL poda tamanho` | best size pruning |
| `DTI` | dual-threshold iteration of FR-UNet |
| `R3C global` | the recursion of R3C |
| `... (R3C)` | a control matched to the pixels added by R3C |
| `TTA ...` | the same, with test-time augmentation |

Columns `classificador` and `rede` (network): `U-Net fraca` is the weak U-Net, `U-Net
treinada` the intermediate one and `U-Net forte` the strong one.

Other columns: `pairs_reachable` reachability, `lcc_coverage` and `cobertura` LCC
coverage, `alcance` reachability, `n_components` and `componentes` number of components
(β0), `geo_rel_error_median` geodesic length error, `geo_shortcut_frac` shortcut fraction,
`aceitos` accepted paths, `ganho` gain, `janela` window, `limiar` threshold, `poda`
pruning, `t_rede`, `t_religacao` and `t_poda` time of the network, of the reconnection
and of the pruning. In `revisao_estatistica.md`, `comparação` is the comparison, `IC 95 %`
the 95% bootstrap interval, `à frente` the share of images in which the first method is
ahead, and `p Holm` the p-value after the Holm correction. In the code, `aceito`,
`origem` and `destino` mean accepted, origin and target.

## Tests

```bash
python -m pytest
```

Tests that need the datasets or the external models are skipped when those are missing.

## Citation and license

If you use this code, please cite the article above (see also `CITATION.cff`). The code is
archived on Zenodo under the DOI
[10.5281/zenodo.25580560](https://doi.org/10.5281/zenodo.25580560), which always points to
the latest version. Version 1.0.0, used in the article, has the DOI
[10.5281/zenodo.25580561](https://doi.org/10.5281/zenodo.25580561). The code is
released under the MIT license. The software is registered at the Brazilian National
Institute of Industrial Property (INPI, BR 51 2026 012948-6).

The datasets and the external models belong to their authors and keep their own terms:
DCA1 (Cervantes-Sanchez et al., 2019), XCAD (Ma et al., 2021), FR-UNet (Liu et al., 2022)
and DeepSA (Zeng et al., 2024). Please cite them when you use them.
