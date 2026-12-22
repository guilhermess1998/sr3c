"""Runs, in order, every experiment behind the numbers of the article.

    python scripts/reproduce_article.py --list            # show the steps and exit
    python scripts/reproduce_article.py                   # run the main steps
    python scripts/reproduce_article.py --skip-existing   # resume: skip steps whose outputs exist
    python scripts/reproduce_article.py --only controls-dca1 statistics
    python scripts/reproduce_article.py --train           # also retrain the three U-Nets first
    python scripts/reproduce_article.py --extras          # also run the variants discarded
                                                          # during development (Section 4.7)

Each step calls one script of scripts/ with the arguments used for the article, writes
its console output to results/logs/<step>.log and its tables to results/. The order
matters: some steps read the files written by earlier ones (for example, the test of
the usual post-processing steps reads the thresholds chosen on validation, and the
statistics read the files of all the test steps). On a laptop with an Intel Core
i5-13420H and an NVIDIA RTX 4050, the main run takes about 90 minutes and --extras adds
about 35.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@dataclass
class Step:
    key: str
    group: str          # train | validation | test | derived | extra
    script: str
    args: list[str]
    produces: str       # what the step feeds in the article
    outputs: list[str] = field(default_factory=list)  # files in results/


STEPS = [
    # The three U-Nets (weights already in experiments/checkpoints/).
    Step("train-weak", "train", "train_unet.py",
         ["--epochs", "15", "--base", "8", "--out", "experiments/checkpoints/unet_fraca.pt"],
         "weak U-Net (Table 3)"),
    Step("train-intermediate", "train", "train_unet.py",
         ["--epochs", "150", "--base", "16", "--out", "experiments/checkpoints/unet_dca1.pt"],
         "intermediate U-Net (Table 3)"),
    Step("train-strong", "train", "train_unet.py",
         ["--epochs", "300", "--base", "24", "--out", "experiments/checkpoints/unet_forte.pt"],
         "strong U-Net (Table 3)"),

    # Choices made on the DCA1 validation split.
    Step("sweep", "validation", "run_paths_test.py", ["--sweep"],
         "parameter selection, acceptance criteria (Sections 3.7 and 5.2)",
         ["sweep_criterios_dca1_val.csv"]),
    Step("window", "validation", "run_revisao_janela.py", [],
         "window sweep 15/25/35 px (Sections 3.7 and 5.2)", ["revisao_janela_dca1_val.csv"]),
    Step("calibration", "validation", "run_revisao_calibracao.py", [],
         "expected calibration error of the U-Nets (Section 4.2)",
         ["revisao_calibracao_dca1_val.csv"]),
    Step("baselines-val", "validation", "explora_classicas.py", [],
         "best single threshold and best size pruning per network (Section 4.3)",
         ["explora_classicas_dca1_val.csv"]),
    Step("combinations-val", "validation", "explora_combinacoes.py", [],
         "seed threshold and order of the two stages (Section 3.7)",
         ["explora_combinacoes_dca1_val.csv"]),
    Step("margin-val", "validation", "analise_margem.py", [],
         "oracle gain and share of border errors (Discussion)",
         ["analise_margem_dca1_val.csv"]),
    Step("links-val", "validation", "diagnose_links.py", [],
         "classification of the accepted links, maximum probability of blobs (Results)",
         ["diagnose_links_dca1_val.csv"]),

    # Measurements on the DCA1 test split and on XCAD.
    Step("controls-dca1", "test", "run_revisao_controles.py", ["--dataset", "dca1"],
         "Tables 4, 5 and 7 on DCA1: controls, straight path, graph task",
         ["revisao_controles_dca1_test.csv"]),
    Step("controls-xcad", "test", "run_revisao_controles.py",
         ["--dataset", "xcad", "--sem-frangi"],
         "Tables 4, 5 and 7 on XCAD", ["revisao_controles_xcad_test.csv"]),
    Step("usual-dca1", "test", "run_classicas_test.py", [],
         "Table 6 on DCA1: Dice and clDice against post-processing without paths",
         ["classicas_dca1_test.csv"]),
    Step("usual-xcad", "test", "run_classicas_test.py", ["--dataset", "xcad"],
         "Table 6 on XCAD", ["classicas_xcad_test.csv"]),
    Step("r3c-dca1", "test", "run_revisao_r3c_externos.py", ["--parte", "r3c", "--dataset", "dca1"],
         "R3C against the controls on DCA1 (Section 5.9)", ["revisao_r3c_dca1_test.csv"]),
    Step("r3c-xcad", "test", "run_revisao_r3c_externos.py", ["--parte", "r3c", "--dataset", "xcad"],
         "R3C against the controls on XCAD (Section 5.9)", ["revisao_r3c_xcad_test.csv"]),
    Step("controls-external", "test", "run_revisao_r3c_externos.py", ["--parte", "externos"],
         "Table 4, FR-UNet and DeepSA rows", ["revisao_externos_test.csv"]),
    Step("frunet", "test", "run_externos_test.py", ["--modelo", "frunet", "--dataset", "dca1"],
         "Table 8, FR-UNet", ["externos_frunet_dca1_test.csv"]),
    Step("deepsa-xcad", "test", "run_externos_test.py", ["--modelo", "deepsa", "--dataset", "xcad"],
         "Table 8, DeepSA", ["externos_deepsa_xcad_test.csv"]),
    Step("deepsa-dca1", "test", "run_externos_test.py", ["--modelo", "deepsa", "--dataset", "dca1"],
         "DeepSA on the 134 DCA1 images (secondary analysis)",
         ["externos_deepsa_dca1_test.csv"]),
    Step("frunet-check", "test", "check_frunet_reproduction.py", [],
         "published Dice of FR-UNet reproduced (Section 4.2)"),
    Step("tta-frunet", "test", "run_tta_test.py", ["--modelo", "frunet"],
         "Table 8, FR-UNet with TTA", ["tta_frunet_test.csv"]),
    Step("tta-deepsa", "test", "run_tta_test.py", ["--modelo", "deepsa"],
         "Table 8, DeepSA with TTA", ["tta_deepsa_test.csv"]),
    Step("graph-dca1", "test", "run_graph_test.py", ["--r3c"],
         "Fig. 8 (reachability), DCA1", ["graph_dca1_test.csv"]),
    Step("graph-xcad", "test", "run_graph_test.py", ["--r3c", "--dataset", "xcad"],
         "Fig. 8 (reachability), XCAD", ["graph_xcad_test.csv"]),

    # Numbers derived from the files above.
    Step("cal", "derived", "run_cal.py", [],
         "connectivity factor of the CAL measure (Section 5.7)", ["cal_conectividade_dca1.csv"]),
    Step("shift", "derived", "calc_deslocamento_anotacao.py", [],
         "Dice of the annotation shifted by one pixel (Discussion)",
         ["deslocamento_anotacao_dca1.csv"]),
    Step("statistics", "derived", "analise_revisao.py", [],
         "Wilcoxon tests, bootstrap intervals and Holm correction of Section 5",
         ["revisao_estatistica.md"]),
    Step("runtime", "derived", "medir_tempo.py", [],
         "Table 9, runtime per image", ["tempo_execucao.csv"]),
    Step("figures", "derived", "make_figures.py", [],
         "Figs. 1 to 9 (written to figures/)"),

    # Variants tried during development and discarded (Section 4.7).
    Step("target-val", "extra", "run_selecao_alvo.py", [],
         "minimum target size and one link per pair, on validation",
         ["selecao_alvo_dca1_val.csv"]),
    Step("dedupe-dca1", "extra", "run_graph_test.py",
         ["--dedupe", "--out", "results/graph_dca1_test_dedupe.csv"],
         "one link per pair, DCA1 test", ["graph_dca1_test_dedupe.csv"]),
    Step("dedupe-xcad", "extra", "run_graph_test.py",
         ["--dedupe", "--dataset", "xcad", "--out", "results/graph_xcad_test_dedupe.csv"],
         "one link per pair, XCAD", ["graph_xcad_test_dedupe.csv"]),
    Step("target20-dca1", "extra", "run_graph_test.py",
         ["--min-target", "20", "--out", "results/graph_dca1_test_alvo20.csv"],
         "minimum target size 20 px, DCA1 test", ["graph_dca1_test_alvo20.csv"]),
    Step("target20-xcad", "extra", "run_graph_test.py",
         ["--min-target", "20", "--dataset", "xcad", "--out", "results/graph_xcad_test_alvo20.csv"],
         "minimum target size 20 px, XCAD", ["graph_xcad_test_alvo20.csv"]),
    Step("width-val", "extra", "explora_largura.py", [],
         "path width of one pixel, on validation", ["explora_largura_dca1_val.csv"]),
    Step("arrival-val", "extra", "explora_chegada.py", [],
         "direction criterion at the arrival end, on validation",
         ["explora_chegada_dca1_val.csv"]),
    Step("scale-xcad", "extra", "run_escala_test.py", [],
         "inference on XCAD at the DCA1 scale", ["escala_xcad_test.csv"]),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    ap.add_argument("--only", nargs="+", metavar="STEP", help="run only these steps")
    ap.add_argument("--train", action="store_true", help="retrain the three U-Nets first")
    ap.add_argument("--extras", action="store_true", help="also run the discarded variants")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a step when all its output files already exist")
    args = ap.parse_args()

    if args.only:
        unknown = set(args.only) - {s.key for s in STEPS}
        if unknown:
            ap.error(f"unknown steps: {sorted(unknown)} (see --list)")
        steps = [s for s in STEPS if s.key in args.only]
    else:
        groups = {"validation", "test", "derived"}
        groups |= {"train"} if args.train else set()
        groups |= {"extra"} if args.extras else set()
        steps = [s for s in STEPS if s.group in groups]

    if args.list:
        for s in STEPS:
            mark = "*" if s in steps else " "
            print(f"{mark} {s.key:<20}{s.group:<12}{s.script:<30}{s.produces}")
        print("\n* = would run with the options given")
        return 0

    env = dict(os.environ, PYTHONPATH=os.pathsep.join(
        [str(ROOT / "src"), str(ROOT / "scripts"), os.environ.get("PYTHONPATH", "")]),
        PYTHONIOENCODING="utf-8")
    logs = RESULTS / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for n, s in enumerate(steps, 1):
        if args.skip_existing and s.outputs and all((RESULTS / o).exists() for o in s.outputs):
            print(f"[{n}/{len(steps)}] {s.key}: outputs exist, skipped")
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / s.script), *s.args]
        print(f"[{n}/{len(steps)}] {s.key}: python scripts/{s.script} {' '.join(s.args)}")
        print(f"        for: {s.produces}")
        t0 = time.time()
        with (logs / f"{s.key}.log").open("w", encoding="utf-8") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log,
                                  stderr=subprocess.STDOUT)
        print(f"        {'done' if proc.returncode == 0 else 'FAILED'} in "
              f"{(time.time() - t0) / 60:.1f} min (log: results/logs/{s.key}.log)")
        if proc.returncode != 0:
            print(f"Stopped. See results/logs/{s.key}.log", file=sys.stderr)
            return proc.returncode
    print(f"\nAll steps finished in {(time.time() - start) / 60:.0f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
