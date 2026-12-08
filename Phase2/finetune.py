"""
Phase 2 - fine-tune YOLO11n (COCO-pretrained) on the VisDrone2019-DET train set.

Decisions (see ai-interactions/phase2_ai.md):
- 6 classes with the same mapping as everywhere else in the project (utils.CLASS_MAPPING):
  pedestrian + people -> person, van -> car, bicycle, motor -> motorcycle, bus, truck; tricycles dropped.
  Training class ids 0..5 correspond to the COCO ids [0, 1, 2, 3, 5, 7] (sorted), see FT_TO_COCO.
- imgsz 640 (same input size as our main analysis), 30 epochs, early stopping after 10 epochs without improvement.
- Validation during training on ~10 % of the TRAIN set, held out by whole video sequences.
  The official VisDrone val set stays untouched and is used only for the evaluation in Phase2/AI_pair.ipynb.
- VisDrone "ignored regions" (score 0) are dropped, as in the standard Ultralytics conversion.

Usage (from the repo root, env AI_and_Viz):
    python Phase2/finetune.py                 # build dataset (if needed) and train
    python Phase2/finetune.py --resume        # continue an interrupted run
    python Phase2/finetune.py --epochs 1 --fraction 0.03 --name smoke   # quick smoke test

Outputs:
    Data/VisDrone2019-DET-ft/        YOLO-format dataset (symlinks to the images, labels, data.yaml)  [git-ignored]
    runs/finetune/<name>/            Ultralytics run (weights, results.csv, plots)                     [git-ignored]
    model/yolo11n_visdrone_640.pt    copy of best.pt                                                   [git-ignored]
    Results/Phase 2/finetune/        results.csv, args.yaml and the sequence split (small, tracked)
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))
from utils import CLASS_MAPPING, COCO_NAMES  # noqa: E402

SRC = ROOT_DIR / "Data" / "VisDrone2019-DET-train"
DST = ROOT_DIR / "Data" / "VisDrone2019-DET-ft"
RUN_DIR = ROOT_DIR / "runs" / "finetune"
RESULT_DIR = ROOT_DIR / "Results" / "Phase 2" / "finetune"
BASE_MODEL = ROOT_DIR / "model" / "yolo11n.pt"
OUT_MODEL = ROOT_DIR / "model" / "yolo11n_visdrone_640.pt"

FT_TO_COCO = sorted(set(CLASS_MAPPING.values()))           # training id i -> COCO id FT_TO_COCO[i]
COCO_TO_FT = {c: i for i, c in enumerate(FT_TO_COCO)}
HOLDOUT_SHARE = 0.10
SEED = 0


def build_dataset():
    images = sorted((SRC / "images").glob("*.jpg"))
    assert len(images) == len(list((SRC / "annotations").glob("*.txt"))), "images and annotations do not match"

    # hold out whole video sequences (image name prefix = sequence id)
    seqs = sorted({p.name[:7] for p in images})
    rng = np.random.default_rng(SEED)
    rng.shuffle(seqs)
    n_per_seq = {s: sum(p.name.startswith(s) for p in images) for s in seqs}
    holdout, n = set(), 0
    for s in seqs:
        if n >= HOLDOUT_SHARE * len(images):
            break
        holdout.add(s)
        n += n_per_seq[s]

    counts = {"train": np.zeros(len(FT_TO_COCO), int), "holdout": np.zeros(len(FT_TO_COCO), int)}
    n_img = {"train": 0, "holdout": 0}
    for split in counts:
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)

    for p in images:
        split = "holdout" if p.name[:7] in holdout else "train"
        link = DST / "images" / split / p.name
        if not link.exists():
            os.symlink(p.resolve(), link)
        w, h = Image.open(p).size
        lines = []
        for line in (SRC / "annotations" / f"{p.stem}.txt").read_text().splitlines():
            v = line.strip().rstrip(",").split(",")
            if len(v) < 6:
                continue
            x, y, bw, bh, score, cls = map(int, v[:6])
            vis_class = cls - 1                                   # annotation files are 1-based
            if score == 0 or vis_class not in CLASS_MAPPING:
                continue
            x1, y1, x2, y2 = max(x, 0), max(y, 0), min(x + bw, w), min(y + bh, h)
            if x2 <= x1 or y2 <= y1:
                continue
            c = COCO_TO_FT[CLASS_MAPPING[vis_class]]
            counts[split][c] += 1
            lines.append(f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        (DST / "labels" / split / f"{p.stem}.txt").write_text("\n".join(lines))
        n_img[split] += 1

    names = "".join(f"  {i}: {COCO_NAMES[c]}\n" for i, c in enumerate(FT_TO_COCO))
    (DST / "data.yaml").write_text(f"path: {DST}\ntrain: images/train\nval: images/holdout\nnames:\n{names}")

    split_info = {"seed": SEED, "holdout_sequences": sorted(holdout), "images": n_img,
                  "objects_per_class": {s: {COCO_NAMES[c]: int(k) for c, k in zip(FT_TO_COCO, v)} for s, v in counts.items()},
                  "ft_to_coco": FT_TO_COCO}
    (DST / "split.json").write_text(json.dumps(split_info, indent=2))
    print(json.dumps(split_info["images"]), json.dumps(split_info["objects_per_class"], indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--fraction", type=float, default=1.0, help="share of the training images (for smoke tests)")
    ap.add_argument("--name", default="yolo11n_visdrone_640")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the YOLO-format dataset")
    args = ap.parse_args()

    from ultralytics import YOLO

    if args.resume:
        last = RUN_DIR / args.name / "weights" / "last.pt"
        assert last.exists(), f"nothing to resume: {last}"
        YOLO(str(last)).train(resume=True)
    else:
        if args.rebuild and DST.exists():
            shutil.rmtree(DST)
        if not (DST / "data.yaml").exists():
            build_dataset()
        YOLO(str(BASE_MODEL)).train(
            data=str(DST / "data.yaml"), epochs=args.epochs, patience=10, imgsz=640, batch=16,
            device=args.device, workers=4, seed=SEED, amp=False, fraction=args.fraction,
            project=str(RUN_DIR), name=args.name, exist_ok=True, plots=True)

    run = RUN_DIR / args.name
    best = run / "weights" / "best.pt"
    assert best.exists(), "training finished without best.pt"
    if args.name == "yolo11n_visdrone_640":                      # only the real run is published
        shutil.copy(best, OUT_MODEL)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        for f in ("results.csv", "args.yaml"):
            if (run / f).exists():
                shutil.copy(run / f, RESULT_DIR / f)
        shutil.copy(DST / "split.json", RESULT_DIR / "split.json")
        print("saved", OUT_MODEL)


if __name__ == "__main__":
    main()
