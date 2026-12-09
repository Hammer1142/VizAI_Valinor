# Valinor: Drone-Based Object Detection

## Task

We study how object size affects detection performance in aerial imagery. Drone images show the same object classes (cars, pedestrians, bicycles, …) at very different scales, depending on flight height and distance.

- **Phase I: How does the model behave?** The model is treated as a black box. We compare its predictions with the ground truth across object sizes, image sizes (640 vs. 1280 px) and occlusion levels to find patterns in the detection errors.
- **Phase II: What did the model learn?** We open the black box to understand why small objects are missed. We look at the raw head scores before the confidence threshold, activation maps layer by layer, HiResCAM / Grad-CAM saliency maps and occlusion examples. Finally we fine-tune the model on VisDrone to separate domain effects from architectural limits.

Following the assignment, the group works in two pairs: one **AI-aided pair** (Generative AI as an active collaborator) and one **human-only pair**. The pairs switch roles between the two phases.

| Phase | AI-aided pair | Human-only pair |
|---|---|---|
| I | Ashraf Rumman, Yasaman Afsharnaderi | Fabian Hammerschmid, Jakob De Jesus Silva |
| II | Fabian Hammerschmid, Jakob De Jesus Silva | Ashraf Rumman, Yasaman Afsharnaderi |

## Model

- **YOLO11n** (Ultralytics), pretrained on COCO, used without further training in Phase I and in most of Phase II.
  - Repository: <https://github.com/ultralytics/ultralytics>
  - Checkpoint: <https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt>, saved as `model/yolo11n.pt`
  - Documentation: <https://docs.ultralytics.com/models/yolo11>
- **YOLO11n fine-tuned on VisDrone** (Phase II, AI-aided pair). Training starts from the COCO weights: 30 epochs, 640 px, 6 classes. It is created by [`Phase2/finetune.py`](Phase2/finetune.py) and saved. (Model weights are not stored in the repository)

## Dataset

**VisDrone2019-DET** (<https://github.com/VisDrone/VisDrone-Dataset>), drone images with bounding-box annotations.

| Split | Images | Used for |
|---|---|---|
| `VisDrone2019-DET-val` | 548 | Evaluation in both phases |
| `VisDrone2019-DET-train` | 6,471 | Fine-tuning only (Phase II). 10 % of the sequences are held out for model selection |

VisDrone classes are mapped to the compatible COCO classes in [`utils.py`](utils.py) (`CLASS_MAPPING`):
- pedestrian + people → person
- bicycle → bicycle
- car + van → car
- truck → truck
- bus → bus
- motor → motorcycle

Tricycle and awning-tricycle have no COCO equivalent and are not used.

The images are not stored in the repository. Download the splits and place them in `Data/` (each with an `images/` and an `annotations/` folder):

```
Data/
├── VisDrone.yaml
├── VisDrone2019-DET-val/{images,annotations}
└── VisDrone2019-DET-train/{images,annotations}   # only needed for fine-tuning
```

## Repository structure

```
.
├── README.md
├── Assignment_Description.MD       # assignment text
├── selected_task.MD                # task, model and dataset as submitted
├── team-info.json, workload.json   # team members and workload split
├── requirements.txt                # Python environment (conda env "AI_and_Viz")
├── utils.py                        # shared class mapping VisDrone → COCO
│
├── Phase1/                         # Phase I: black-box analysis
│   ├── ai_analysis.ipynb           # AI-aided pair
│   ├── no_ai.py                    # human-only pair: runs YOLO11n on val (640 / 1280 px)
│   ├── no_ai_analysis.ipynb        # human-only pair: analysis and visualizations
│   └── decisions.MD                # human-only pair: design decisions
│
├── Phase2/                         # Phase II: what did the model learn?
│   ├── AI_pair.ipynb               # AI-aided pair: head scores, activation maps, HiResCAM/Grad-CAM, occlusion examples, fine-tuning 
│   ├── Human_pair.ipynb            # human-only pair for phase 2
│   ├── build_object_table.py       # AI-aided pair: object table and analysis samples used by the notebook
│   └── finetune.py                 # AI-aided pair: fine-tuning on VisDrone-train
│
├── Tools/
│   └── gradCam_Yolo11.py           # standalone Grad-CAM visualisation tool
│
├── Results/
│   ├── Phase1/                     # Phase I detections (CSV) and the human-only pair's qualitative notes
│   └── Phase 2/                    # cached results for both pairs
│       ├── occlusion_examples/     # figures of occluded examples
│       └── finetune/               # training curve, split, fine-tuned detections and head scores
│
├── ai-interactions/                # Generative AI logs of the AI-aided pair
│   ├── phase1_ai.md
│   └── phase2_ai.md
├── ai_reflection_final.md          # final AI reflection for Phase II
├── ai_reflection_midpoint.md       # AI reflection at the Phase I midpoint
├── ideas.MD, thoughts_and_problems.MD   # working notes
│
├── Presentations/                  # presentation slides
│
├── Data/                           # datasets [git-ignored, see "Dataset"]
├── model/                          # model weights [git-ignored, see "Model"]
└── runs/                           # Ultralytics output during fine-tuning [git-ignored]
```

## Where is the code of each phase and pair?

| Phase | Pair | Code | Results |
|---|---|---|---|
| I | AI-aided | [`Phase1/ai_analysis.ipynb`](Phase1/ai_analysis.ipynb) | in the notebook, `Results/Phase1/ai_object_results.csv` |
| I | Human-only | [`Phase1/no_ai.py`](Phase1/no_ai.py), [`Phase1/no_ai_analysis.ipynb`](Phase1/no_ai_analysis.ipynb) | `Results/Phase1/no_ai_detections_*.csv`, `Results/Phase1/no_ai.MD` |
| II | AI-aided | [`Phase2/AI_pair.ipynb`](Phase2/AI_pair.ipynb), [`Phase2/build_object_table.py`](Phase2/build_object_table.py), [`Phase2/finetune.py`](Phase2/finetune.py) | `Results/Phase 2/` |
| II | Human-only | [`Phase2/Human_pair.ipynb`](Phase2/Human_pair.ipynb) | `Results/Phase 2/` |

## Setup

```bash
conda create -n AI_and_Viz python=3.11
conda activate AI_and_Viz
pip install -r requirements.txt
python -m ipykernel install --user --name ai_and_viz
```
