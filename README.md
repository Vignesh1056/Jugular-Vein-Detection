## External Jugular Vein Detection — Training Notebook

This notebook trains and evaluates YOLOv8n-seg and YOLOv11n-seg models 
for External Jugular Vein (EJV) segmentation using the YOLO instance 
segmentation pipeline on Kaggle with dual T4 GPUs.

---

## What This Notebook Does

1. Verifies dataset structure and runs a data quality check
2. Visualizes a sample annotation to confirm polygon mask format
3. Trains YOLOv8n-seg as the baseline model
4. Trains YOLOv11n-seg as the comparison model
5. Evaluates both models on the test set
6. Runs a chi-square statistical comparison between both models
7. Exports both models to NCNN format for Raspberry Pi 4B deployment

---

## Dataset

- **Source:** Kaggle — Jugular Vein Dataset (narendra8247)
- **Total images:** 8,000 (Train: 6,400 / Val: 800 / Test: 800)
- **Annotation:** YOLO instance segmentation polygon masks
- **Classes:** 1 — External Jugular Vein

---

## Results

### Model Comparison

| Model | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|
| YOLOv8n-seg | 95.94% | 92.39% | 93.76% | 57.51% |
| YOLOv11n-seg | 97.21% | 94.13% | 94.46% | 58.79% |

YOLOv11n-seg outperforms YOLOv8n-seg across all metrics.

### Chi-Square Statistical Test

| Metric | Chi2 | p-value | Significant |
|---|---|---|---|
| Mask Precision | 1.8829 | 0.1700 | No |
| Mask Recall | 1.6781 | 0.1952 | No |
| Mask mAP@50 | 0.2826 | 0.5950 | No |
| Mask mAP@50-95 | 0.2080 | 0.6483 | No |

The performance difference between models is not statistically 
significant (p > 0.05). However YOLOv11n-seg is selected for 
deployment due to consistent improvement across all metrics.

---

## How to Run

**1. Add the dataset**

Add this dataset to your Kaggle notebook:narendra8247/jugular-vein-dataset

**2. Install dependencies**
```python
!pip install ultralytics -q
```

**3. Set paths**
```python
dataset_path = '/kaggle/input/datasets/narendra8247/jugular-vein-dataset'
yaml_path = '/kaggle/working/data.yaml'
```

**4. Run all cells in order**

The notebook is structured sequentially — just run all cells 
from top to bottom.

---

## Requirements

- Kaggle notebook with GPU T4 x2 accelerator enabled
- Python 3.10+
- ultralytics >= 8.4.0
