"""Treina a U-Net compacta no DCA1.

    python scripts/train_unet.py --epochs 120

Objetivo: obter **uma** rede treinada, não a melhor rede, para responder à
pergunta do ADR 0003 — se a recursão de conectividade supera o controle de
dilatação quando o classificador é uma rede em vez de um filtro fixo.

Split provisório em `configs/datasets/dca1_splits.yaml` (88/19/27, determinístico).
O ADR 0002 continua em aberto; este split não é o protocolo final.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sr3c.data.dataset import PairedDataset
from sr3c.metrics import dice as dice_metric
from sr3c.segmenters.unet import build_unet

ROOT = Path(__file__).resolve().parents[1]


def carregar_split() -> dict:
    with (ROOT / "configs" / "datasets" / "dca1_splits.yaml").open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def dice_loss(logits, alvo, eps: float = 1.0):
    """Dice soft + BCE.

    Dice puro é instável no começo do treino (gradiente some quando a predição é
    quase toda zero); BCE sozinho, com ~5% de pixels positivos, converge para
    prever tudo fundo. A soma resolve os dois problemas.
    """
    import torch
    import torch.nn.functional as F

    prob = torch.sigmoid(logits)
    num = 2 * (prob * alvo).sum() + eps
    den = prob.sum() + alvo.sum() + eps
    return F.binary_cross_entropy_with_logits(logits, alvo) + (1 - num / den)


def amostrar_patches(img, msk, fov, n: int, tam: int, rng):
    """Recorta patches aleatórios; 4 GB não comportam 300x300 com batch decente."""
    H, W = img.shape
    xs, ys, ms = [], [], []
    for _ in range(n):
        y = int(rng.integers(0, max(1, H - tam)))
        x = int(rng.integers(0, max(1, W - tam)))
        xs.append(img[y : y + tam, x : x + tam])
        ys.append(msk[y : y + tam, x : x + tam])
        ms.append(fov[y : y + tam, x : x + tam])
    return np.stack(xs), np.stack(ys), np.stack(ms)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--patch", type=int, default=128)
    ap.add_argument("--patches-per-image", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/checkpoints/unet_dca1.pt")
    args = ap.parse_args()

    import torch

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"dispositivo: {dev}")
    if dev.type == "cuda":
        print(f"  {torch.cuda.get_device_name(0)}  cap={torch.cuda.get_device_capability(0)}")
        print(f"  arch_list da build: {torch.cuda.get_arch_list()}")

    ds = PairedDataset("dca1")
    split = carregar_split()
    treino = [ds[str(i)] for i in split["train"]]
    val = [ds[str(i)] for i in split["val"]]
    print(f"treino={len(treino)}  val={len(val)}  teste={len(split['test'])}")

    model = build_unet(base=args.base).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"parâmetros: {n_par / 1e3:.0f}k")

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    melhor = -1.0
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    hist: list[dict] = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        model.train()
        # Um "epoch" = alguns patches de cada imagem de treino, embaralhados.
        X, Y = [], []
        for s in treino:
            xs, ys, _ = amostrar_patches(
                s.image, s.mask.astype(np.float32), s.fov, args.patches_per_image, args.patch, rng
            )
            X.append(xs)
            Y.append(ys)
        X = np.concatenate(X)[:, None]
        Y = np.concatenate(Y)[:, None]
        ordem = rng.permutation(len(X))

        perda_total = 0.0
        n_lotes = 0
        for i in range(0, len(ordem), args.batch):
            idx = ordem[i : i + args.batch]
            xb = torch.from_numpy(X[idx]).to(dev)
            yb = torch.from_numpy(Y[idx]).to(dev)
            # Espelhamentos: aumento barato e seguro para vaso (sem orientação canônica).
            if rng.random() < 0.5:
                xb, yb = torch.flip(xb, [-1]), torch.flip(yb, [-1])
            if rng.random() < 0.5:
                xb, yb = torch.flip(xb, [-2]), torch.flip(yb, [-2])

            opt.zero_grad(set_to_none=True)
            perda = dice_loss(model(xb), yb)
            perda.backward()
            opt.step()
            perda_total += float(perda)
            n_lotes += 1
        sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            model.eval()
            dices = []
            with torch.no_grad():
                for s in val:
                    H, W = s.image.shape
                    ph, pw = (-H) % 16, (-W) % 16
                    im = np.pad(s.image, ((0, ph), (0, pw)), mode="reflect")
                    x = torch.from_numpy(im)[None, None].to(dev)
                    p = torch.sigmoid(model(x))[0, 0].cpu().numpy()[:H, :W]
                    dices.append(dice_metric((p > 0.5) & s.fov, s.mask))
            d = float(np.mean(dices))
            hist.append({"epoch": ep, "loss": perda_total / n_lotes, "val_dice": d})
            marca = ""
            if d > melhor:
                melhor = d
                torch.save(
                    {"model": model.state_dict(), "base": args.base, "val_dice": d, "epoch": ep},
                    out,
                )
                marca = "  <- salvo"
            print(f"  época {ep:4d}  perda={perda_total / n_lotes:.4f}  val_dice={d:.4f}{marca}")

    print(f"\nmelhor val_dice = {melhor:.4f}   tempo = {time.perf_counter() - t0:.0f}s")
    print(f"checkpoint: {out.relative_to(ROOT)}")
    (out.with_suffix(".json")).write_text(json.dumps(hist, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
