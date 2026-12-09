# Phase II — human-only pair (Ashraf Rumman, Yasaman Afsharnaderi)

**Question:** what differences in YOLO11n's learned representations can explain why similarly sized objects are correctly detected in some cases and missed in others?

**Answer:** missed objects stand out less from their background inside the model: their features are closer to their surroundings, and they get less Grad-CAM evidence and a lower class score. Most misses (45 %) are low-confidence candidates, and 1280 rescues 63 % of them (42 % of all misses). 17 % get no candidate at all, and nothing we tried rescues them. Occlusion and truncation contribute only partly.
**Link to Phase I:** size is the main factor (detection threshold ≈ 8–16 px at the network input; larger vs smaller half of cars: 63 % vs 20 % detected), but it doesn't explain every miss.



## Setup
- VisDrone2019-DET val: 548 images, 35,207 objects in 6 COCO classes. YOLO11n pretrained on COCO, no fine-tuning, `imgsz=640`.
- **109 matched pairs** (one detected and one missed object, same image, same class, areas within 25 %), each re-checked with the model: Person 30, Car 30, Motorcycle 30, Truck 13, Bus 5, Bicycle 1. Bicycle is only in the pooled group, and no conclusion is drawn for Bus alone.
- **Matching:** IoU ≥ 0.5, confidence ≥ 0.1. Phase I (human-only) used IoU 0.7, so the two are not directly comparable. *Van* is not mapped to *car* here (in `utils.py` it is).

## Methods
- **Failure-stage diagnosis:** re-run at confidence 0.001 and with loose NMS. Was there a candidate below the threshold, one removed by NMS, one of the wrong class, one poorly placed, or none?
- **Technique 1, feature similarity:** cosine similarity between the object's features and its surroundings' at layer 4 and layer 16 (P3, stride 8), compared within each pair.
- **Technique 2, Grad-CAM:** gradient evidence inside the box (enrichment), plus the class score at the object's location in the P3 head, compared within each pair.
- **Interventions:** blurred or flat background, contrast boost inside the box, partial covering, `imgsz=1280`.

## Findings (figures in `Results/Phase 2/human_only/`)
1. **Most misses are seen but not trusted.** Of 109 missed objects: low-confidence candidate 49 (45 %), other class 20 (18 %), no candidate 19 (17 %), weakly localized 18 (17 %), removed by NMS 3 (3 %). → `failure_diagnosis/failure_patterns_overview.png`
2. **Missed objects blend into their background inside the network:** more similar to their surroundings than their detected partner in 75 of 109 pairs (layer 4) and 76 of 109 (layer 16), Wilcoxon p < 0.00001. → `technique_1_feature_similarity/matched_context_similarity.png`
3. **Grad-CAM agrees:** less evidence inside the box in 69 of 109 pairs (median 1.4 vs 2.3, p = 0.0001), and a lower class score in 80 of 109 (0.05 vs 0.20, p < 0.0001). → `technique_2_gradcam/gradcam_detected_vs_missed.png`
4. **Resolution rescues near-misses only.** At 1280, 46 of 109 missed objects are detected (42 %) and 96 of 109 detected ones are kept: 31 of 49 low-confidence (63 %) vs 0 of 19 no-candidate. A contrast boost rescues 13 of 49 low-confidence objects (27 %) and none of any other type. → `experiments/resolution_rescue_by_failure_pattern.png`
5. **The model depends heavily on context.** Blur removes 76 of 109 detected objects (70 %) and a flat background 88 (81 %), but rescues only 11–13 % of missed ones. So this shows context dependence, not the cause of the misses. Covering ¼ of an object's width keeps 21 of 46 detections; covering ½ keeps 9. → `experiments/recovery_and_fragility.png`
6. **Combined, there are two kinds of miss.** *Near-misses* (45 %): the evidence is weak, and more pixels or contrast fix them. *Invisible* (17 %): the most similar to their background (median gap 0.034 at layer 16), the least Grad-CAM evidence (−0.98) and the lowest class score. Nothing rescues them. → `combined_evidence_by_failure_pattern.png`

## Limitations
- Per-class results for Truck (13) and Bus (5) are weak, and Bicycle has 1 pair. The pooled results are solid.
- Grad-CAM at stride 8 is coarse for objects only 1–2 feature cells wide, so it is used for paired comparison only.
- Borderline objects are sensitive to the software version: re-running our first 54-pair setup with Ultralytics 8.4.230 gave the same pairs and patterns, but blur rescued 4 instead of 7.
- Blur and flat backgrounds are out of distribution, so they show context dependence, not causes.

## How to run
Put VisDrone val in `Data/VisDrone2019-DET-val/` (`images/`, `annotations/`). `yolo11n.pt` goes in `model/`, or Ultralytics downloads it. The notebook reads `Results/Phase1/no_ai_detections_imgsz-640_conf-0.1.csv`. Run `Phase2/Human_pair.ipynb` from inside the repo (about 5 minutes on a CPU). The outputs, including `headline_numbers.txt`, go to `Results/Phase 2/human_only/`.
