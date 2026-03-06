# MultiTask U-Net (ISIC 2018)

Multi-task segmentation and classification project on dermatology images from the ISIC 2018 challenge.  
The model is a MultiTask U-Net that predicts simultaneously:
- skin lesion segmentation (boundary + 5 attributes)
- disease classification (7 classes)
---

## Prerequisites

- [uv](https://docs.astral.sh/uv/getting-started/installation/) installed on your machine
- Python 3.14
- GPU NVIDIA with CUDA 12.8 recommended

---

## 1. Installation

```bash
git clone <url-du-repo>
cd <dir>

uv sync
```

uv reads `pyproject.toml` and automatically installs PyTorch along with all other dependencies


---

## 2. Downloading the Data

The data comes from the [ISIC 2018 Challenge](https://challenge.isic-archive.com/data/#2018).  
Download the following archives from the official website:  

### Segmentation (Task 1 & Task 2)

| Archive | Description |
|---|---|
| `ISIC2018_Task1-2_Training_Input` | Training images |
| `ISIC2018_Task1_Training_GroundTruth` | Boundary masks (train) |
| `ISIC2018_Task2_Training_GroundTruth_v3` | Lesion attribute masks (train) |
| `ISIC2018_Task1-2_Validation_Input` | Validation images |
| `ISIC2018_Task1_Validation_GroundTruth` | Boundary masks (val) |
| `ISIC2018_Task2_Validation_GroundTruth` | Lesion attribute masks (val) |

### Classification (Task 3)

| Archive | Description |
|---|---|
| `ISIC2018_Task3_Training_Input` | Training images |
| `ISIC2018_Task3_Training_GroundTruth` | Labels CSV (train) |
| `ISIC2018_Task3_Validation_Input` | Validation images |
| `ISIC2018_Task3_Validation_GroundTruth` | Labels CSV (val) |

---

## 3. Data organization

Unzip each archive and place the folders following this structure:  

```
belle_interview/
└── data/
    ├── seg/
    │   ├── ISIC2018_Task1-2_Training_Input/
    │   ├── ISIC2018_Task1_Training_GroundTruth/
    │   ├── ISIC2018_Task2_Training_GroundTruth_v3/
    │   ├── ISIC2018_Task1-2_Validation_Input/
    │   ├── ISIC2018_Task1_Validation_GroundTruth/
    │   └── ISIC2018_Task2_Validation_GroundTruth/
    └── classif/
        ├── ISIC2018_Task3_Training_Input/
        ├── ISIC2018_Task3_Training_GroundTruth/
        ├── ISIC2018_Task3_Validation_Input/
        └── ISIC2018_Task3_Validation_GroundTruth/
```


Folder names must be kept exactly as shown.

---

## 4. Launch Jupyter

```bash
uv run jupyter notebook
```

This opens Jupyter in your browser. Run the notebooks in the following order.

---

## 5. Notebook 1 — Exploratory Analysis (`Data_analysis.ipynb`)

Open `Data_analysis.ipynb` and run all cells.  
(Running all cells takes a long time)

This notebook allows you to:  
- visualize class distributions (segmentation and classification)
- display sample images with their masks
- check that the data is loaded correctly

---

## 6. Notebook 2 — Training (`Training.ipynb`)

Open `Training.ipynb` and run all cells.

This notebook:
- Loads both datasets (segmentation + classification)
- Instantiates the MultiTask U-Net model
- Trains for `NUM_EPOCHS` epochs (default 5)
- Displays metrics per epoch: loss, Dice per mask, classification accuracy
- Saves the best model to `data/multitask_unet_best.pth`
- Plots learning curves (loss, Dice, accuracy)

### Configurable Parameters (cell `Configuration`)

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `IMAGE_SIZE` | `256` | Input image resolution |
| `BATCH_SIZE` | `10` | Batch size |
| `LEARNING_RATE` | `1e-3` | Learning rate |
| `NUM_EPOCHS` | `5` | Number of epochs |
| `SEG_CLASSIF_RATIO` | `0.5` | Weight of classification loss vs segmentation loss |

