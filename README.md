# Brain Tumor Detection using Deep Learning

## Overview

This project detects brain tumors from MRI images using a deep learning model.

## Model

* Architecture: EfficientNetB0
* Accuracy: ~89%
* ROC-AUC: ~0.98

## Classes

* Glioma
* Meningioma
* Pituitary
* No Tumor

## Features

* Full evaluation metrics (Precision, Recall, F1-score)
* Confusion Matrix
* ROC Curve
* Grad-CAM Visualization
* GUI for real-time prediction

## Files

* main.py → Training + evaluation
* roc_only.py → ROC curve generation
* gui_app.py → User interface
* best_model.h5 → Trained model

## Note

Dataset was provided by hackathon organizers and is not included.

## How to Run

```bash
python gui_app.py
```
