# Belle Interview — MultiTask U-Net (ISIC 2018)

Projet de segmentation et classification multi-tâche sur les images dermatologiques du challenge ISIC 2018.
Le modèle est un **U-Net multi-tâche** qui prédit simultanément :
- la segmentation des lésions cutanées (boundary + 5 attributs)
- la classification de la maladie (7 classes)

---

## Prérequis

- [uv](https://docs.astral.sh/uv/getting-started/installation/) installé sur votre machine
- Python 3.14 (géré automatiquement par uv)
- GPU NVIDIA avec **CUDA 12.8** recommandé (le training tourne sur CPU sinon, mais sera très lent)

---

## 1. Installation

```bash
# Cloner le repo
git clone <url-du-repo>
cd belle_interview

# Créer l'environnement virtuel et installer toutes les dépendances
uv sync
```

> uv lit `pyproject.toml` et installe automatiquement PyTorch (GPU CUDA 12.8) ainsi que toutes les autres dépendances.

---

## 2. Téléchargement des données

Les données proviennent du [challenge ISIC 2018](https://challenge.isic-archive.com/data/#2018).
Télécharger les archives suivantes depuis le site officiel :

### Segmentation (Task 1 & Task 2)

| Archive | Description |
|---|---|
| `ISIC2018_Task1-2_Training_Input` | Images d'entraînement |
| `ISIC2018_Task1_Training_GroundTruth` | Masques boundary (train) |
| `ISIC2018_Task2_Training_GroundTruth_v3` | Masques attributs de lésions (train) |
| `ISIC2018_Task1-2_Validation_Input` | Images de validation |
| `ISIC2018_Task1_Validation_GroundTruth` | Masques boundary (val) |
| `ISIC2018_Task2_Validation_GroundTruth` | Masques attributs de lésions (val) |

### Classification (Task 3)

| Archive | Description |
|---|---|
| `ISIC2018_Task3_Training_Input` | Images d'entraînement |
| `ISIC2018_Task3_Training_GroundTruth` | CSV des labels (train) |
| `ISIC2018_Task3_Validation_Input` | Images de validation |
| `ISIC2018_Task3_Validation_GroundTruth` | CSV des labels (val) |

---

## 3. Organisation des données

Dézipper chaque archive et placer les dossiers selon la structure suivante :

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

> Les noms de dossiers doivent être respectés à l'identique — ils sont référencés en dur dans les notebooks.

---

## 4. Lancer Jupyter

```bash
uv run jupyter notebook
```

Cela ouvre Jupyter dans votre navigateur. Exécuter les notebooks dans l'ordre suivant.

---

## 5. Notebook 1 — Analyse exploratoire (`Data_analysis.ipynb`)

Ouvrir `Data_analysis.ipynb` et exécuter toutes les cellules (`Run All`).

Ce notebook permet de :
- visualiser la distribution des classes (segmentation et classification)
- afficher des exemples d'images avec leurs masques
- vérifier que les données sont correctement chargées

> A exécuter en premier pour valider l'installation des données avant de lancer le training.

---

## 6. Notebook 2 — Entraînement (`Training.ipynb`)

Ouvrir `Training.ipynb` et exécuter toutes les cellules (`Run All`).

Ce notebook :
1. Charge les deux datasets (segmentation + classification)
2. Instancie le modèle **MultiTask U-Net**
3. Entraîne pendant `NUM_EPOCHS` époques (5 par défaut)
4. Affiche les métriques par époque : loss, Dice par masque, accuracy classification
5. Sauvegarde le meilleur modèle dans `data/multitask_unet_best.pth`
6. Affiche les courbes d'apprentissage (loss, Dice, accuracy)

### Paramètres configurables (cellule `Configuration`)

| Paramètre | Valeur par défaut | Description |
|---|---|---|
| `IMAGE_SIZE` | `256` | Résolution des images en entrée |
| `BATCH_SIZE` | `10` | Taille des batches |
| `LEARNING_RATE` | `1e-3` | Taux d'apprentissage |
| `NUM_EPOCHS` | `5` | Nombre d'époques |
| `SEG_CLASSIF_RATIO` | `0.5` | Poids de la loss classification vs segmentation |

### Résultats attendus après 5 époques

| Métrique | Valeur attendue |
|---|---|
| Dice boundary | ~0.75 – 0.85 |
| Dice attributs (moyenné) | ~0.10 – 0.35 |
| Accuracy classification | ~0.55 – 0.70 |

---

## Structure du projet

```
belle_interview/
├── data/                        # Données (non versionnées)
│   ├── seg/
│   ├── classif/
│   └── multitask_unet_best.pth  # Modèle sauvegardé après training
├── Data_analysis.ipynb          # Exploration des données
├── Training.ipynb               # Entraînement du modèle
├── pyproject.toml               # Dépendances (uv)
└── README.md
```
