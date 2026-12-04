r"""
evaluate.py - full evaluation of PatchCore on one MVTec AD category.

Usage:
  python src\evaluate.py                                   # metal_nut, 224 px, 10% coreset
  python src\evaluate.py --category screw                  # another category
  python src\evaluate.py --category screw --roi            # score only inside the part
  python src\evaluate.py --category screw --image-size 320 --coreset 0.01
  python src\evaluate.py --refit                           # force rebuilding the memory bank

Memory banks are saved as models/memory_bank_<category>_<size>px_c<percent>_YYYYMMDD_HHMM.pt
Outputs go to results/<category>[_<size>px_c<percent>][_roi]_YYYYMMDD_HHMM/:
  metrics.json          image AUROC, pixel AUROC, threshold analysis
  scores.csv            score of every test image, most anomalous first
  examples.png          original | true defect | heatmap, one per type
  score_histogram.png   good vs defective scores + threshold
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import IMAGENET_MEAN, IMAGENET_STD, MVTecDataset
from features import FeatureExtractor
from patchcore import PatchCore

DATA_ROOT = "data/mvtec"
STAMP = datetime.now().strftime("%Y%m%d_%H%M")


def to_rgb(img):
    """Undo the ImageNet normalisation so the image can be shown."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (img * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def otsu_threshold(gray):
    """Find the brightness value that best splits dark pixels from light ones."""
    hist, edges = np.histogram(gray, bins=256, range=(0, 1))
    centers = (edges[:-1] + edges[1:]) / 2
    w_dark = np.cumsum(hist)                      # pixels at or below each level
    w_light = w_dark[-1] - w_dark                 # pixels above
    sum_dark = np.cumsum(hist * centers)
    mean_dark = sum_dark / np.maximum(w_dark, 1)
    mean_light = (sum_dark[-1] - sum_dark) / np.maximum(w_light, 1)
    between_var = w_dark * w_light * (mean_dark - mean_light) ** 2
    return centers[np.argmax(between_var)]


def roi_mask(images, dilate_px=15):
    """Region of interest = where the (dark) part is, grown by a margin.
    images: B x 3 x H x W (normalised) -> B x 1 x H x W, 1 inside the part"""
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    gray = (images * std + mean).clamp(0, 1).mean(dim=1)      # B x H x W
    masks = [g < otsu_threshold(g) for g in gray.numpy()]     # dark = part
    m = torch.tensor(np.stack(masks), dtype=torch.float32).unsqueeze(1)
    # Dilation: grow the region so edges and thread tips stay inside
    return F.max_pool2d(m, kernel_size=2 * dilate_px + 1, stride=1, padding=dilate_px)


def setting_tag(image_size, coreset):
    """e.g. '224px_c10' for 224 px images and a 10% coreset"""
    return f"{image_size}px_c{round(coreset * 100)}"


def get_model(category, refit, image_size, coreset):
    """Load the newest saved memory bank for these settings, or build and save one."""
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    model = PatchCore(FeatureExtractor(), coreset_ratio=coreset, image_size=image_size)
    tag = setting_tag(image_size, coreset)

    saved = sorted(model_dir.glob(f"memory_bank_{category}_{tag}_*.pt"))
    if saved and not refit:
        print(f"Loading memory bank: {saved[-1]}")
        model.memory_bank = torch.load(saved[-1])
    else:
        train_ds = MVTecDataset(DATA_ROOT, category, split="train", image_size=image_size)
        model.fit(DataLoader(train_ds, batch_size=8))
        path = model_dir / f"memory_bank_{category}_{tag}_{STAMP}.pt"
        torch.save(model.memory_bank, path)
        print(f"Saved memory bank: {path}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--category", default="metal_nut")
    parser.add_argument("--refit", action="store_true")
    parser.add_argument("--roi", action="store_true",
                        help="score only inside the part (dark part on light background)")
    parser.add_argument("--image-size", type=int, default=224,
                        help="images are resized to this many pixels per side")
    parser.add_argument("--coreset", type=float, default=0.1,
                        help="fraction of patches kept in the memory bank (0.1 = 10%%)")
    args = parser.parse_args()

    start = time.time()
    run_name = args.category
    if args.image_size != 224 or args.coreset != 0.1:
        run_name += "_" + setting_tag(args.image_size, args.coreset)
    if args.roi:
        run_name += "_roi"
    out_dir = Path("results") / f"{run_name}_{STAMP}"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = get_model(args.category, args.refit, args.image_size, args.coreset)
    test_ds = MVTecDataset(DATA_ROOT, args.category, split="test",
                           image_size=args.image_size)
    dilate_px = round(15 * args.image_size / 224)   # same margin at any resolution

    # ---- Score every test image ----
    scores, maps, masks, labels, types = [], [], [], [], []
    for batch in tqdm(DataLoader(test_ds, batch_size=8), desc="scoring (test)"):
        s, m = model.predict(batch["image"])
        if args.roi:
            m = m * roi_mask(batch["image"], dilate_px)   # heatmap = 0 outside the part
            s = m.amax(dim=(1, 2, 3))                     # part score from inside only
        scores.append(s.numpy())
        maps.append(m.squeeze(1).numpy())
        masks.append(batch["mask"].squeeze(1).numpy())
        labels += batch["label"].tolist()
        types += batch["defect_type"]
    scores = np.concatenate(scores)
    maps = np.concatenate(maps)
    masks = np.concatenate(masks).astype(int)
    labels = np.array(labels)
    types = np.array(types)

    # ---- 1. AUROC ----
    image_auroc = roc_auc_score(labels, scores)
    pixel_auroc = roc_auc_score(masks.ravel(), maps.ravel())

    # ---- 2. Threshold analysis (quality-engineer view) ----
    good, bad = scores[labels == 0], scores[labels == 1]

    # a) Zero escapes: reject everything at least as bad as the mildest defect
    thr_catch_all = float(bad.min())
    false_rejects = int((good >= thr_catch_all).sum())

    # b) Zero false rejects: only reject parts worse than the worst good part
    thr_no_false = float(good.max())
    escapes = int((bad <= thr_no_false).sum())

    mean_by_type = defaultdict(list)
    for t, s in zip(types, scores):
        mean_by_type[t].append(float(s))
    mean_by_type = {t: round(float(np.mean(v)), 3) for t, v in sorted(mean_by_type.items())}

    metrics = {
        "category": args.category,
        "image_size": args.image_size,
        "coreset_ratio": args.coreset,
        "roi": args.roi,
        "n_test_good": int(len(good)),
        "n_test_defective": int(len(bad)),
        "image_auroc": round(float(image_auroc), 4),
        "pixel_auroc": round(float(pixel_auroc), 4),
        "zero_escapes": {
            "threshold": round(thr_catch_all, 4),
            "false_rejects": false_rejects,
            "false_reject_rate": round(false_rejects / len(good), 4),
        },
        "zero_false_rejects": {
            "threshold": round(thr_no_false, 4),
            "escapes": escapes,
            "escape_rate": round(escapes / len(bad), 4),
        },
        "mean_score_by_type": mean_by_type,
        "memory_bank_size": int(len(model.memory_bank)),
    }
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    # ---- Per-image scores, most anomalous first ----
    order = np.argsort(-scores)
    with open(out_dir / "scores.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "defect_type", "label", "score"])
        for i in order:
            writer.writerow([str(test_ds.samples[i][0]), types[i],
                             int(labels[i]), round(float(scores[i]), 4)])

    # ---- 3. Figure: score histogram ----
    plt.figure(figsize=(7, 4))
    bins = np.linspace(scores.min(), scores.max(), 30)
    plt.hist(good, bins=bins, alpha=0.6, label=f"good (n={len(good)})", color="tab:green")
    plt.hist(bad, bins=bins, alpha=0.6, label=f"defective (n={len(bad)})", color="tab:red")
    plt.axvline(thr_catch_all, color="black", linestyle="--",
                label=f"zero-escape threshold ({false_rejects} false rejects)")
    plt.xlabel("anomaly score (higher = more unusual)")
    plt.ylabel("number of parts")
    plt.title(f"{run_name}: anomaly scores")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "score_histogram.png", dpi=150)
    plt.close()

    # ---- 4. Figure: one example per type ----
    type_names = sorted(set(types))
    vmin, vmax = np.percentile(maps, 1), maps.max()   # same colour scale for all
    fig, axes = plt.subplots(3, len(type_names), figsize=(3 * len(type_names), 9))
    for col, t in enumerate(type_names):
        i = int(np.where(types == t)[0][0])          # first image of this type
        sample = test_ds[i]
        rgb = to_rgb(sample["image"])
        verdict = "NOK" if scores[i] >= thr_catch_all else "OK"

        axes[0, col].imshow(rgb)
        axes[0, col].set_title(t)
        axes[1, col].imshow(masks[i], cmap="gray", vmin=0, vmax=1)
        axes[1, col].set_title("true defect")
        axes[2, col].imshow(rgb)
        axes[2, col].imshow(maps[i], cmap="jet", alpha=0.5, vmin=vmin, vmax=vmax)
        axes[2, col].set_title(f"score {scores[i]:.2f} -> {verdict}")
        for r in range(3):
            axes[r, col].axis("off")
    plt.tight_layout()
    plt.savefig(out_dir / "examples.png", dpi=120)
    plt.close()

    # ---- Report ----
    print(f"\n=== {run_name} ===")
    print(f"Image AUROC: {image_auroc:.3f}   (OK/NOK decision)")
    print(f"Pixel AUROC: {pixel_auroc:.3f}   (heatmap points at the right spot)")
    print(f"Zero escapes:       threshold {thr_catch_all:.3f} -> "
          f"{false_rejects}/{len(good)} good parts falsely rejected")
    print(f"Zero false rejects: threshold {thr_no_false:.3f} -> "
          f"{escapes}/{len(bad)} defects would escape")

    print("Hardest defects (lowest scores):")
    bad_idx = np.where(labels == 1)[0]
    for i in bad_idx[np.argsort(scores[bad_idx])][:5]:
        print(f"  {types[i]:18s} {Path(test_ds.samples[i][0]).name}  {scores[i]:.3f}")
    print(f"Highest-scoring good part: {good.max():.3f}")

    print(f"Saved to: {out_dir}")
    print(f"Total time: {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()