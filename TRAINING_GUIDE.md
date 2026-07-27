# 🩺 Women's Health App - Training Guide & Progress Summary
**Last Updated: March 8, 2026**

This document summarizes today's progress and provides instructions for running the image-based diagnosis models.

## ✅ Accomplishments Today

1.  **Environment Setup**: Installed `torch`, `torchvision`, and `ultralytics` in the virtual environment.
2.  **PCOS Model Script**: Created `train_pcos_image_model.py` (EfficientNet-B0).
    *   Verified parsing for the new **COCO format** dataset.
    *   Reached **76.7% Val Accuracy** in initial tests.
3.  **Thyroid Model Script**: Created `train_thyroid_image_model.py` (YOLOv11).
    *   Added automatic path patching for the dataset.
4.  **Clinical Analysis Fix**: Updated `app.py` to use a more robust SHAP explainer, resolving "GradientBoostingClassifier" warnings in your symptom-based analysis.
5.  **Script Optimizations**: Reduced memory usage and fixed Unicode errors in the training scripts.

---

## 🚀 How to Run Training

When you're ready to start the training, open your terminal (PowerShell) in the `e:\WomensHealthApp` directory and run these commands **one at a time**.

### 1. Train PCOS Model
```powershell
C:\Users\arlen\OneDrive\Desktop\WomensHealthApp\venv\Scripts\python.exe train_pcos_image_model.py
```

### 2. Train Thyroid Model
```powershell
C:\Users\arlen\OneDrive\Desktop\WomensHealthApp\venv\Scripts\python.exe train_thyroid_image_model.py
```

---

## 📂 Expected Results
The final models will be saved to the `models/` directory:
- `models/PCOS_image_model.pth`
- `models/Thyroid_yolo_model.pt`

Both scripts will show live progress (Loss, Accuracy, etc.) in the terminal.
