# 🌸 SHEANALYZE: AI-POWERED WOMEN’S HEALTH PREDICTION AND MONITORING PLATFORM 

> **Her Health in Focus.**  
> An end-to-end, multi-modal artificial intelligence platform designed for predictive risk assessment, clinical explanation, and medical ultrasound image analysis for major women's health conditions.

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Key Features](#-key-features)
3. [Supported Health Conditions](#-supported-health-conditions)
4. [System Architecture](#-system-architecture)
5. [Datasets & Machine Learning Models](#-datasets--machine-learning-models)
6. [Prerequisites & Requirements](#-prerequisites--requirements)
7. [Step-by-Step Installation & Setup](#-step-by-step-installation--setup)
8. [Running the Application](#-running-the-application)
9. [Project Directory Structure](#-project-directory-structure)
10. [Troubleshooting & FAQs](#-troubleshooting--faqs)

---

## 📖 Overview

**SheAnalyze** is a Python Flask healthcare web application that integrates tabular Machine Learning risk classification, SHAP feature explainability, and Computer Vision (PyTorch EfficientNet & YOLOv11 object detection) to help predict, analyze, and monitor key women's health disorders:

- **PCOS (Polycystic Ovary Syndrome)**: Predicts risk score based on hormonal/lifestyle data and analyzes ovarian ultrasound scans.
- **Thyroid Disorders**: Evaluates thyroid risk profiles and identifies thyroid nodules in neck ultrasound scans using YOLOv11 object detection.
- **Infertility Risk**: Assesses fertility indicators and reproductive health markers.
- **Menopause Health**: Evaluates perimenopausal/menopausal symptom progression.

The system is complete with **User Authentication** (SQLAlchemy DB + Flask-Login), **Personalized Dashboard Hub**, **Clinical PDF Report Generation** (ReportLab), and an **AI Health Assistant Chatbot**.

---

## ✨ Key Features

- 👤 **User Authentication & Dashboard Hub**: Secure registration, login, and personalized user dashboard displaying past assessment trends and ultrasound scan histories right on the home page.
- 📋 **Comprehensive Symptom Assessment**: Interactive multi-step assessment collecting demographic, menstrual, lab, and lifestyle data.
- 🔬 **AI Ultrasound Image Analysis**:
  - **PCOS Image Classification**: PyTorch (EfficientNet-B0) trained to classify ovarian ultrasound scans with strict gray-scale/ultrasound validation.
  - **Thyroid Nodule Detection**: YOLOv11 Object Detection model for locating and highlighting thyroid nodules on ultrasound images.
- 🧠 **Explainable AI (SHAP)**: Provides top risk factors for every assessment to give transparent clinical reasoning.
- 📄 **Clinical PDF Report Generation**: Downloads automated clinical summary reports formatted for patient records and doctor consultation.
- 💬 **Interactive AI Health Chatbot**: Integrated assistant providing instant answers on women's health questions and guidance.

---

## 🩺 Supported Health Conditions

| Condition | Predictive Method | Input Data / Modality | Output |
| :--- | :--- | :--- | :--- |
| **PCOS** | Gradient Boosting + EfficientNet-B0 | Symptoms, BMI, Cycle + Ovarian Ultrasound | Risk Score (%) + Image Classification |
| **Thyroid** | Gradient Boosting + YOLOv11 | Lab Values (TSH, T3, T4) + Neck Ultrasound | Risk Score (%) + Nodule Bounding Boxes |
| **Infertility** | Gradient Boosting Classifier | Reproductive History, LH/FSH, Hormones | Risk Stratification (Low/Mod/High) |
| **Menopause** | Stacked Calibrated Classifier | Age, Vasomotor Symptoms, Hormones | Risk Stratification & Recommendations |

---

## 🏗️ System Architecture

```
                                USER (Browser)
                                      │
                                      ▼
             ┌──────────────────────────────────────────────────┐
             │       Flask Web Server (App Layer)               │
             │                                                  │
             │  app.py ─────────► auth.py                       │
             │    │                 │                           │
             │    ├─► dashboard.py  └─► models_db.py (SQLite)  │
             │    ├─► chatbot.py                                │
             │    └─► pdf_generator.py                          │
             └──────────────────────────────────────────────────┘
                                      │
                   ┌──────────────────┴──────────────────┐
                   ▼                                     ▼
     ┌───────────────────────────┐         ┌───────────────────────────┐
     │ Tabular ML Models (.pkl)  │         │ Deep Learning Vision      │
     │                           │         │                           │
     │ • PCOS GB Bootstrap       │         │ • PyTorch PCOS (EffNet)   │
     │ • Thyroid GB Bootstrap    │         │ • Ultralytics YOLOv11     │
     │ • Infertility GB Model    │         │   Thyroid Nodule Model    │
     │ • Menopause GB Model      │         │                           │
     │ • SHAP Explainability     │         │                           │
     └───────────────────────────┘         └───────────────────────────┘
```

---

## 📊 Datasets & Machine Learning Models

### 1. Included Datasets (`data/`)
All tabular training datasets and bootstrapped datasets are included in the repository under `data/`:
- `PCOS_health_dataset.csv` & `PCOS_health_dataset_bootstrapped.csv`
- `Thyroid_health_dataset.csv` & `Thyroid_health_dataset_bootstrapped.csv`
- `Infertility_health_dataset.csv` & `Infertility_health_dataset_bootstrapped.csv`
- `Menopause_health_dataset.csv` & `Menopause_health_dataset_bootstrapped.csv`

### 2. Pre-trained ML & Vision Models (`models/`)
All trained models are included in `models/`:
- `PCOS_GB_Bootstrap.pkl` & `PCOS_image_model.pth`
- `Thyroid_GB_Bootstrap.pkl` & `Thyroid_yolo_model.pt`
- `Infertility_GB_Bootstrap.pkl`
- `Menopause_GB_Bootstrap.pkl`

---

## ⚙️ Prerequisites & Requirements

Before setting up the project on another computer, ensure you have installed:
- **Python**: Version `3.9`, `3.10`, or `3.11` (recommended)
- **Git**: Installed on your system

---

## 🚀 Step-by-Step Installation & Setup

### Step 1: Clone the Repository
Open Command Prompt (Windows) or Terminal (macOS/Linux) and run:
```bash
git clone https://github.com/arlene006/EXAMPLE.git
cd EXAMPLE
```
*(Or if downloading as ZIP, extract the folder and navigate inside `cd WomensHealthApp`)*

### Step 2: Create a Virtual Environment
It is recommended to run the project inside an isolated virtual environment:

**On Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**On macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
Install all required Python packages:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ▶️ Running the Application

### Step 1: Start the Flask Server
Run the application launcher:
```bash
python app.py
```

### Step 2: Open in Web Browser
Once started, open your web browser and navigate to:
```
http://127.0.0.1:5000
```
or
```
http://localhost:5000
```

### Step 3: Explore Features
1. **Sign Up / Login**: Create a new account or log in.
2. **Home Dashboard**: View your personalized user header `👋 Hi, <username>` and personal health summary.
3. **Start Assessment**: Fill in health details to receive instant risk scores and SHAP factor explanations.
4. **Image Analysis**: Upload ovarian or thyroid ultrasound images for AI computer vision classification and nodule detection.
5. **Download PDF Report**: Export your clinical summary as a PDF.

---

## 📁 Project Directory Structure

```
WomensHealthApp/
├── app.py                          # Main Flask server & route orchestrator
├── auth.py                         # Authentication blueprint (Login, Signup, OAuth)
├── dashboard.py                    # User dashboard & report management blueprint
├── models_db.py                    # SQLAlchemy Database models (User, Report, ImageReport)
├── chatbot.py                      # AI Health Chatbot assistant logic
├── pdf_generator.py                # ReportLab PDF report generation engine
├── recommendations.py              # Personal advice & lifestyle recommendation generator
├── requirements.txt                # Python project dependencies
├── .gitignore                      # Git exclusion rules
│
├── data/                           # Tabular training datasets (CSV)
│   ├── PCOS_health_dataset.csv
│   ├── Thyroid_health_dataset.csv
│   ├── Infertility_health_dataset.csv
│   └── Menopause_health_dataset.csv
│
├── models/                         # Pre-trained ML & Deep Learning models
│   ├── PCOS_GB_Bootstrap.pkl
│   ├── PCOS_image_model.pth        # PyTorch EfficientNet-B0 PCOS model
│   ├── Thyroid_GB_Bootstrap.pkl
│   ├── Thyroid_yolo_model.pt       # YOLOv11 Thyroid nodule detection model
│   ├── Infertility_GB_Bootstrap.pkl
│   └── Menopause_GB_Bootstrap.pkl
│
├── static/                         # Static assets (CSS, JS, videos, icons)
│   ├── css/
│   │   └── style.css
│   └── videos/
│       └── health.mp4
│
└── templates/                      # Jinja HTML templates (18 templates)
    ├── home.html                   # Home page with top navigation & home dashboard
    ├── index.html                  # Assessment form
    ├── dashboard.html              # Full health dashboard
    ├── image_analysis.html         # Ultrasound upload form
    ├── image_result.html           # Ultrasound AI analysis results
    ├── login.html                  # User login page
    ├── signup.html                 # User registration page
    └── chatbot_widget.html         # Chatbot widget component
```

---

## ❓ Troubleshooting & FAQs

### Q: PyTorch / YOLO model failing to load?
**A:** Ensure PyTorch and Ultralytics installed cleanly via `pip install -r requirements.txt`. If GPU CUDA is available it will automatically use CUDA, otherwise it defaults to CPU smoothly.

### Q: SQLAlchemy legacy warning in terminal?
**A:** This is a minor notification for SQLAlchemy 2.0 compatibility. It does not impact database execution or functionality.

### Q: Port 5000 is already in use?
**A:** You can change the port in `app.py` at line 1135:
```python
app.run(debug=True, port=5001)
```

---

## 📜 License & Citation

Developed with 💜 for Women's Health Healthcare AI Research. All rights reserved.
