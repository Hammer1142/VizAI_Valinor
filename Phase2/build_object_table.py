"""
Phase 2 - gemeinsame Objekttabelle (AI-aided pair).

Baut aus den VisDrone-val Ground-Truth-Annotationen und den YOLO11n-Detektionen aus Phase 1
(imgsz=640 und imgsz=1280, conf >= 0.1) eine Tabelle mit einer Zeile pro annotiertem Objekt
und zieht daraus die Analyse-Stichproben fuer Phase 2.

Konventionen (bewusst gleich wie Phase1/ai_analysis.ipynb, damit die Zahlen vergleichbar sind):
- Klassen-Mapping aus utils.CLASS_MAPPING (tricycle / awning-tricycle entfallen, ignored regions (score=0) entfallen)
- object_id = "<image>:<zeilennummer in der Annotationsdatei>"
- Boxen werden auf die Bildgrenzen geclippt
- One-to-one Matching bei IoU >= 0.5; zuerst Paare mit richtiger Klasse, dann hoechste IoU
  -> status: "Detected" (richtige Klasse) / "Wrong class" (Box passt, Klasse falsch) / "Missed"
- Effektive Groesse = sqrt(Box-Flaeche) * imgsz / max(Bildbreite, Bildhoehe)   (Ultralytics-Letterbox-Skalierung)

Outputs (Results/Phase 2/):
- object_table.csv       eine Zeile pro GT-Objekt, beide imgsz
- same_size_pairs.csv    Gruppe C: Paare (verpasst vs. gefunden) gleicher Groesse, gleiches Bild, gleiche Klasse, imgsz=640
- analysis_sample.csv    gezogene Stichprobe fuer Gruppen A, B, C (long format)
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from utils import CLASS_MAPPING, COCO_NAMES  # noqa: E402

ANNOTATION_DIR = ROOT_DIR / "Data" / "VisDrone2019-DET-val" / "annotations"
PRED_FILES = {
    640: ROOT_DIR / "Results" / "Phase1" / "no_ai_detections_imgsz-640_conf-0.1.csv",
    1280: ROOT_DIR / "Results" / "Phase1" / "no_ai_detections_imgsz-1280_conf-0.1.csv",
}
OUT_DIR = ROOT_DIR / "Results" / "Phase 2"

IOU_THR = 0.5
IMG_SIZES = (640, 1280)
EFF_BINS = [0, 4, 8, 16, 32, np.inf]
EFF_LABELS = ["<4", "4-8", "8-16", "16-32", ">32"]
PAIR_SIZE_RATIO = 1.20      # wie Phase 1: Flaechen duerfen sich um max. 20 % unterscheiden
SAMPLE_CAP = 1000           # pro Gruppe; Person/Car werden auf 1000 gezogen, andere Klassen: alle verfuegbaren (max. 1000)
SEED = 42

N_IMAGES = 548


# --------------------------------------------------------------------------------------------
# Ground Truth
# --------------------------------------------------------------------------------------------
def load_ground_truth(image_sizes: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for txt in sorted(ANNOTATION_DIR.glob("*.txt")):
        image = txt.stem
        w_img, h_img = image_sizes.loc[image, ["image_width", "image_height"]]
        for line_no, line in enumerate(txt.read_text(encoding="utf-8").splitlines(), start=1):
            line = line.strip().rstrip(",")
            if not line:
                continue
            x, y, bw, bh, score, cls, trunc, occ = (int(v) for v in line.split(","))
            vis_class = cls - 1  # Annotationen sind 1-basiert, CLASS_MAPPING 0-basiert
            if score == 0 or vis_class not in CLASS_MAPPING:
                continue
            x1, x2 = np.clip([x, x + bw], 0, w_img)
            y1, y2 = np.clip([y, y + bh], 0, h_img)
            if x2 <= x1 or y2 <= y1:
                continue
            coco = CLASS_MAPPING[vis_class]
            rows.append({
                "object_id": f"{image}:{line_no}",
                "image": image,
                "vis_class": vis_class,
                "gt_class": coco,
                "category": COCO_NAMES[coco].capitalize(),
                "x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2),
                "box_w": float(x2 - x1), "box_h": float(y2 - y1),
                "occlusion": occ,       # 0 none, 1 partial (1-50 %), 2 heavy (>50 %)
                "truncation": trunc,    # 0 none, 1 partial
                "image_width": int(w_img), "image_height": int(h_img),
            })
    gt = pd.DataFrame(rows)
    gt["area_px"] = gt["box_w"] * gt["box_h"]
    gt["size_orig"] = np.sqrt(gt["area_px"])
    gt["aspect_ratio"] = gt["box_w"] / gt["box_h"]
    gt["n_objects_in_image"] = gt.groupby("image")["object_id"].transform("size")
    gt["n_same_class_in_image"] = gt.groupby(["image", "gt_class"])["object_id"].transform("size")
    return gt


# --------------------------------------------------------------------------------------------
# Matching
# --------------------------------------------------------------------------------------------
def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a: (n,4), b: (m,4) in x1,y1,x2,y2 -> (n,m) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)


def match_imgsz(gt: pd.DataFrame, pred: pd.DataFrame, imgsz: int) -> pd.DataFrame:
    """Gibt pro GT-Objekt (gleicher Index wie gt) die Matching-Spalten fuer ein imgsz zurueck."""
    pred = pred[pred["class"].isin(COCO_NAMES.keys())]
    pred_by_img = {img: p for img, p in pred.groupby("image")}
    s = f"_{imgsz}"
    out = pd.DataFrame(index=gt.index)
    out["status" + s] = "Missed"
    for col in ["pred_class", "pred_conf", "match_iou", "pred_x1", "pred_y1", "pred_x2", "pred_y2",
                "best_iou_same_class", "best_iou_same_class_conf"]:
        out[col + s] = np.nan

    for img, g in gt.groupby("image"):
        p = pred_by_img.get(img)
        if p is None or p.empty:
            continue
        gb = g[["x1", "y1", "x2", "y2"]].to_numpy(float)
        pb = p[["x1", "y1", "x2", "y2"]].to_numpy(float)
        pcls = p["class"].to_numpy()
        pconf = p["conf"].to_numpy()
        gcls = g["gt_class"].to_numpy()
        ious = iou_matrix(gb, pb)
        same = gcls[:, None] == pcls[None, :]

        # Beste IoU mit irgendeiner Vorhersage gleicher Klasse (auch unter der Schwelle) -> Lokalisierungsfehler erkennbar
        ious_same = np.where(same, ious, 0.0)
        best_j = ious_same.argmax(axis=1)
        best = ious_same[np.arange(len(g)), best_j]
        out.loc[g.index, "best_iou_same_class" + s] = best
        out.loc[g.index, "best_iou_same_class_conf" + s] = np.where(best > 0, pconf[best_j], np.nan)

        # One-to-one Matching: richtige Klasse zuerst, dann hoechste IoU
        ii, jj = np.nonzero(ious >= IOU_THR)
        order = np.lexsort((-ious[ii, jj], ~same[ii, jj]))
        used_g, used_p = set(), set()
        idx = g.index.to_numpy()
        for k in order:
            i, j = ii[k], jj[k]
            if i in used_g or j in used_p:
                continue
            used_g.add(i)
            used_p.add(j)
            r = idx[i]
            out.at[r, "status" + s] = "Detected" if same[i, j] else "Wrong class"
            out.at[r, "pred_class" + s] = pcls[j]
            out.at[r, "pred_conf" + s] = pconf[j]
            out.at[r, "match_iou" + s] = ious[i, j]
            out.at[r, "pred_x1" + s], out.at[r, "pred_y1" + s], out.at[r, "pred_x2" + s], out.at[r, "pred_y2" + s] = pb[j]

    out["detected" + s] = out["status" + s] == "Detected"
    return out


def add_effective_size(df: pd.DataFrame, imgsz: int) -> None:
    s = f"_{imgsz}"
    scale = imgsz / df[["image_width", "image_height"]].max(axis=1)
    df["scale" + s] = scale
    df["size_eff" + s] = df["size_orig"] * scale
    df["box_w_eff" + s] = df["box_w"] * scale
    df["box_h_eff" + s] = df["box_h"] * scale
    df["size_bin_eff" + s] = pd.cut(df["size_eff" + s], EFF_BINS, labels=EFF_LABELS, right=False)


# --------------------------------------------------------------------------------------------
# Gruppe C: Paare gleicher Groesse (verpasst vs. gefunden), wie Phase 1 Abschnitt 7
# --------------------------------------------------------------------------------------------
def same_size_pairs(df: pd.DataFrame, imgsz: int = 640) -> pd.DataFrame:
    s = f"_{imgsz}"
    rows = []
    for (img, cat), g in df.groupby(["image", "category"]):
        miss = g[g["status" + s] == "Missed"]
        det = g[g["status" + s] == "Detected"]
        if miss.empty or det.empty:
            continue
        det_area = det["area_px"].to_numpy()
        for _, m in miss.iterrows():
            ratios = np.maximum(det_area / m.area_px, m.area_px / det_area)
            b = int(np.argmin(ratios))
            if ratios[b] <= PAIR_SIZE_RATIO:
                d = det.iloc[b]
                rows.append({
                    "image": img, "category": cat,
                    "missed_id": m.object_id, "detected_id": d.object_id,
                    "missed_area": m.area_px, "detected_area": d.area_px, "size_ratio": ratios[b],
                    "missed_size_eff": m["size_eff" + s], "detected_size_eff": d["size_eff" + s],
                    "missed_occlusion": m.occlusion, "detected_occlusion": d.occlusion,
                    "missed_truncation": m.truncation, "detected_truncation": d.truncation,
                })
    pairs = pd.DataFrame(rows)
    pairs["occlusion_diff"] = pairs["missed_occlusion"] - pairs["detected_occlusion"]
    pairs.insert(0, "pair_id", [f"C{imgsz}_{i:05d}" for i in range(len(pairs))])
    return pairs


# --------------------------------------------------------------------------------------------
# Stichprobe
# --------------------------------------------------------------------------------------------
def draw(df: pd.DataFrame, rng: np.random.Generator, cap: int = SAMPLE_CAP) -> pd.DataFrame:
    if len(df) <= cap:
        return df
    return df.sample(n=cap, random_state=rng.integers(1 << 31))


def build_sample(objects: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    parts = []

    # A: gleiches Objekt, bei 640 verpasst und bei 1280 gefunden -> gleicher Inhalt, nur mehr Pixel
    a = objects[(objects["status_640"] == "Missed") & objects["detected_1280"]]
    for cat, g in a.groupby("category"):
        parts.append(draw(g, rng)[["object_id", "category"]].assign(group="A", subgroup="missed640_found1280", imgsz="640+1280"))

    # B: effektive Groessenklasse x Ergebnis, getrennt fuer beide imgsz
    for imgsz in IMG_SIZES:
        s = f"_{imgsz}"
        b = objects[objects["status" + s] != "Wrong class"]  # Wrong class separat, nicht Teil des Kontrasts
        for (cat, sbin, det), g in b.groupby(["category", "size_bin_eff" + s, "detected" + s], observed=True):
            parts.append(draw(g, rng)[["object_id", "category"]].assign(
                group="B", subgroup=f"{sbin}|{'detected' if det else 'missed'}", imgsz=str(imgsz)))

    # C: Paare gleicher Groesse (640), gezogen wird auf Paar-Ebene
    for cat, g in pairs.groupby("category"):
        g = draw(g, rng)
        for role in ("missed", "detected"):
            parts.append(pd.DataFrame({
                "object_id": g[f"{role}_id"].to_numpy(), "category": cat,
                "group": "C", "subgroup": role, "imgsz": "640", "pair_id": g["pair_id"].to_numpy()}))

    sample = pd.concat(parts, ignore_index=True)
    return sample[["group", "subgroup", "imgsz", "category", "object_id", "pair_id"]]


# --------------------------------------------------------------------------------------------
def main() -> None:
    preds = {k: pd.read_csv(v, sep=";") for k, v in PRED_FILES.items()}
    image_sizes = (preds[640].drop_duplicates("image").set_index("image")[["width", "height"]]
                   .rename(columns={"width": "image_width", "height": "image_height"}))
    assert len(image_sizes) == N_IMAGES

    objects = load_ground_truth(image_sizes)
    for imgsz in IMG_SIZES:
        pred = preds[imgsz][preds[imgsz]["class"] != 99]
        objects = objects.join(match_imgsz(objects, pred, imgsz))
        add_effective_size(objects, imgsz)

    objects["outcome_640_1280"] = np.select(
        [objects["detected_640"] & objects["detected_1280"], objects["detected_1280"], objects["detected_640"]],
        ["both", "only_1280", "only_640"], default="neither")

    pairs = same_size_pairs(objects, 640)
    sample = build_sample(objects, pairs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    objects.to_csv(OUT_DIR / "object_table.csv", index=False)
    pairs.to_csv(OUT_DIR / "same_size_pairs.csv", index=False)
    sample.to_csv(OUT_DIR / "analysis_sample.csv", index=False)

    # ---- kurze Zusammenfassung ----
    print(f"Objekte: {len(objects)} in {objects['image'].nunique()} Bildern")
    for imgsz in IMG_SIZES:
        s = f"_{imgsz}"
        print(f"\nimgsz={imgsz}: Recall {objects['detected' + s].mean():.3f}")
        print(objects["status" + s].value_counts().to_string())
        print(objects.groupby("size_bin_eff" + s, observed=True)["detected" + s].agg(["size", "mean"]).round(3).to_string())
    print("\nOutcome 640 -> 1280:\n" + objects["outcome_640_1280"].value_counts().to_string())
    print(f"\nPaare gleicher Groesse (640): {len(pairs)}, missed staerker verdeckt: {(pairs.occlusion_diff > 0).sum()}, "
          f"schwaecher: {(pairs.occlusion_diff < 0).sum()}")
    print("\nStichprobe (Objekte pro Gruppe/Klasse):")
    print(sample.groupby(["group", "imgsz", "category"]).size().unstack("category", fill_value=0).to_string())


if __name__ == "__main__":
    main()
