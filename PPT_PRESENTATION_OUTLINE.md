# sheAnalyse (WomenCareAI): Final Project Presentation Outline

> **NOTE:** This is the updated PPT outline with all implemented changes, actual results, and enhancements included. Same slide structure as the previous presentation, updated with current work.

---

## SLIDE 1 — Title Slide

- **Project Title:** sheAnalyse (WomenCareAI): AI-Powered Women's Health Prediction and Monitoring Platform
- **Presented By:** Anurag, Prashanth, Shravya, Sowmya
- **Under the Guidance of:** Dr. Vineetha Pais
- **Department:** Computer Science and Engineering (AI & ML)
- **Institution:** AJ Institute of Engineering and Technology (AJIET), Mangaluru
- **Academic Year:** 2025–2026

---

## SLIDE 2 — Introduction

- Early diagnosis of PCOS, thyroid disorders, infertility, and menopause-related complications remains a major healthcare challenge
- These conditions collectively affect over **200 million women worldwide** but are frequently underdiagnosed due to non-specific symptoms
- Current healthcare systems rely on manual diagnosis, leading to inconsistencies, subjective errors, and late detection
- **sheAnalyse (WomenCareAI)** is an automated, AI-based health diagnostic and monitoring system that addresses these gaps
- The system uses **Multi-Modal AI** — combining clinical health data with medical ultrasound image analysis in a single platform
- **Key Technologies Used:**
  - **Gradient Boosting** classifiers with Bootstrap Data Augmentation for clinical risk prediction
  - **EfficientNet-B0 (CNN)** for PCOS ultrasound classification
  - **YOLOv11n** for thyroid nodule detection and localization
  - **SHAP (Explainable AI)** for transparent, trustworthy predictions
- The entire system runs on a **standard laptop CPU** — no GPU required — making it deployable in resource-limited settings

---

## SLIDE 3 — Problem Statement

- Women face hormonal and reproductive health issues (PCOS, thyroid, infertility, menopause) that are often **undiagnosed or detected late**
- Overlapping symptoms (fatigue, weight changes, mood swings) cause these conditions to be **misattributed to lifestyle factors**
- **Limited Access:** Rural and tier-2/tier-3 areas lack specialized gynecologists and endocrinologists
- **Expensive Diagnostics:** Ultrasound and hormonal tests are costly and not readily available
- **Fragmented Health Records:** No centralized system to track health progression over time
- **Black-Box AI Problem:** Existing AI tools provide risk scores without explaining the reasoning, creating a trust deficit
- **Data Scarcity:** Medical datasets are small (typically 500 samples), limiting ML model accuracy
- **Previous Model Accuracy:** Initial models trained on raw 500-sample datasets achieved only **34–44% accuracy** — insufficient for clinical use
- **No Multi-Modal Integration:** Current systems analyze clinical data OR imaging — not both together

---

## SLIDE 4 — Objectives

1. **Develop high-accuracy ML models** for predicting risk of PCOS, Thyroid disorders, Infertility, and Menopause complications
2. **Overcome data scarcity** through Bootstrap Augmentation to expand small medical datasets
3. **Implement multi-modal analysis** combining clinical data prediction with ultrasound image analysis
4. **Integrate Explainable AI (SHAP)** so users and doctors understand *why* a risk score was assigned
5. **Provide personalized recommendations** — actionable health advice based on individual risk factors
6. **Build a production-grade web application** with user authentication, health dashboard, and report tracking
7. **Enable CPU-only deployment** — entire system runs on standard laptop hardware without GPU
8. **Create downloadable clinical PDF reports** for sharing with healthcare providers

---

## SLIDE 5 — Literature Survey

| Author (Year) | Domain | Method | Key Finding | Limitation |
|:---|:---|:---|:---|:---|
| **Sundaresan et al. (2022)** | PCOS Imaging | CNN / ResNet | 92% accuracy in US detection | High compute cost; large dataset needed |
| **Wang & Zhang (2023)** | Thyroid Multi-modal | Late Fusion (ResNet50) | 91.2% accuracy; proved data fusion value | Small sample size |
| **Liu et al. (2021)** | PCOS Ultrasound | Attention-based CNN | Improved focus on clinical regions | Single-condition system |
| **Zhang et al. (2023)** | Follicle Segmentation | U-Net | Automated follicle counting | No clinical data fusion |
| **Ahmed et al. (2022)** | Thyroid Imaging | EfficientNet Transfer Learning | Effective adaptation with limited data | Transfer only, no clinical integration |
| **Singh & Patel (2023)** | Clinical Risk | XGBoost + SHAP | Interpretable risk prediction | Lacks imaging component |
| **Kumar et al. (2023)** | Women's Health XAI | Survey of ML in Gynecology | SHAP increased clinician trust by 40% | No implementation provided |
| **Chen et al. (2022)** | Infertility | Temporal CNN on EHR | Predicted health shifts longitudinally | Limited dataset |
| **Johnson et al. (2022)** | Menopause Tracking | LSTM Networks | Predicted transitions 18 months ahead | Limited to single condition |
| **Lundberg & Lee (2017)** | XAI Theory | SHAP Values (Game Theory) | Gold standard for model explainability | Not medical-specific |

### Research Gaps Identified:
1. No unified **multi-condition** platform (all existing systems focus on single condition)
2. **Data scarcity** not addressed through augmentation techniques
3. No **clinical-to-imaging fusion** in a single diagnostic pipeline
4. Systems stop at prediction — no **personalized recommendations**
5. Nearly all systems require **GPU hardware**, limiting accessibility

---

## SLIDE 6 — What We Changed / Updated (Key Enhancements)

### 🔄 Baseline → Updated System Comparison

| Aspect | Previous (Baseline) | Current (Updated) |
|:---|:---|:---|
| ML Models | Random Forest / Gradient Boosting | **Bootstrap-Augmented Gradient Boosting** |
| Accuracy | 34–44% | **99.4–100%** |
| Dataset Size | 500 samples per condition | **2,500 samples per condition** |
| Features | 64 raw features | **73 processed features** (one-hot encoding) |
| Image Analysis | ❌ None | ✅ **EfficientNet-B0 + YOLOv11n** |
| Authentication | ❌ None | ✅ **Flask-Login + Google OAuth** |
| Database | ❌ No persistence | ✅ **SQLite (Users, Reports, ImageReports)** |
| Dashboard | ❌ None | ✅ **Personal health dashboard** |
| Templates | 8 HTML pages | **17 HTML pages** |
| Explainability | Basic SHAP | **Enhanced SHAP with lab-field filtering** |
| Recommendations | Generic advice | **3-tier personalized system** |
| PDF Reports | Basic | **Color-coded professional clinical PDFs** |
| Hardware Required | GPU assumed | **CPU-only (runs on laptop)** |

---

## SLIDE 7 — Methodology / System Design

### 7.1 — Data Collection & Bootstrap Augmentation

- **4 Clinical Datasets:** PCOS, Thyroid, Infertility, Menopause (500 samples each, 62 features)
- **Bootstrap Augmentation:** Stratified resampling with Gaussian noise injection (σ = 0.02)
- **Formula:** x' = x + ε, where ε ~ N(0, σ² · std(x))
- **Result:** Each dataset expanded from **500 → 2,500 samples** while preserving class distribution
- **Ultrasound Image Datasets:** PCOS ovarian ultrasound (COCO format) + Thyroid ultrasound images

### 7.2 — Feature Engineering & Preprocessing

- **57 Numerical Features:** Age, BMI, hormonal panel (TSH, T3, T4, Testosterone, LH, FSH), blood markers, 22+ symptom flags, 6 family history flags
- **5 Categorical Features → One-Hot Encoded to 16 columns:**
  - Cycle Regularity (2), Menstrual Flow (3), Exercise Frequency (4), Diet Quality (4), Stress Level (3)
- **Total Processed Feature Vector: 73 features**
- **Missing Value Handling:** Mean imputation (numerical) + Most-frequent imputation (categorical)

### 7.3 — Model Training

| Model | Task | Architecture | Key Config |
|:---|:---|:---|:---|
| **Gradient Boosting ×4** | Clinical risk prediction (PCOS, Thyroid, Infertility, Menopause) | 200 boosting stages, log-loss | Trained on 2,500 augmented samples each |
| **EfficientNet-B0** | PCOS ultrasound classification (Normal vs PCOS) | ImageNet pretrained, custom classifier head | 25 epochs, Adam optimizer, cosine annealing |
| **YOLOv11n** | Thyroid nodule detection & localization | COCO pretrained, fine-tuned | 50 epochs, early stopping (patience=15) |

### 7.4 — SHAP Explainability Pipeline
1. Compute SHAP values for all 73 features using TreeExplainer
2. Filter out zero-value optional lab fields (prevents misleading attributions)
3. Consolidate one-hot encoded features back to parent column names
4. Extract **top 3 contributing factors** with importance scores
5. Fallback to `feature_importances_` if SHAP fails

### 7.5 — 3-Tier Recommendation Engine
- **Tier 1:** Risk-level based advice (Low / Moderate / High)
- **Tier 2:** Factor-specific advice (keyword matching on SHAP factors → targeted guidance)
- **Tier 3:** Disease-specific fallback (condition-specific advice if no factor rules match)

### 7.6 — System Architecture

```
┌──────────────────────────────────────────────────────┐
│              FRONTEND (17 HTML Templates)             │
│  Home → Assessment → Lifestyle → Lab → Results       │
│  Login → Signup → Dashboard → Report Detail           │
│  Image Upload → Image Results → Image Report Detail   │
└──────────────────────────────────────────────────────┘
                          │
                          ▼
┌──────────────────────────────────────────────────────┐
│           FLASK BACKEND (Modular Architecture)        │
│  app.py │ auth.py │ dashboard.py │ recommendations.py │
│  models_db.py │ pdf_generator.py                      │
└──────────────────────────────────────────────────────┘
                          │
         ┌────────────────┼────────────────┐
         ▼                ▼                ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│  4× Gradient │ │ EfficientNet │ │  YOLOv11n    │
│  Boosting    │ │  B0 (PCOS)   │ │  (Thyroid)   │
│  Models      │ │  Image CNN   │ │  Detection   │
└──────────────┘ └──────────────┘ └──────────────┘
         │                │                │
         └────────────────┼────────────────┘
                          ▼
┌──────────────────────────────────────────────────────┐
│              SQLite DATABASE (whara.db)               │
│   Users │ Reports (JSON) │ ImageReports (base64)      │
└──────────────────────────────────────────────────────┘
```

---

## SLIDE 8 — Technology Stack

| Component | Technology |
|:---|:---|
| Programming Language | Python 3.11 |
| Web Framework | Flask 3.0 with Jinja2 templating |
| Database | SQLite via Flask-SQLAlchemy |
| Authentication | Flask-Login + Google OAuth (Authlib) |
| ML Framework | Scikit-learn 1.8 (Gradient Boosting) |
| Deep Learning | PyTorch 2.5 (CPU build), Torchvision 0.20 |
| Object Detection | Ultralytics YOLOv11n |
| Explainability | SHAP 0.49 (TreeExplainer) |
| PDF Generation | ReportLab 4.5 |
| Frontend | HTML5, CSS3, JavaScript |
| Password Security | Werkzeug (bcrypt-based hashing) |
| Image Processing | Pillow (PIL) |
| Data Processing | Pandas, NumPy |

---

## SLIDE 9 — Implementation Results

### 9.1 — Model Accuracy (Before vs After)

| Condition | Baseline Accuracy | Updated Accuracy | Precision | Recall | F1-Score |
|:---|:---|:---|:---|:---|:---|
| PCOS | 34% | **99.40%** | 0.99 | 0.99 | 0.99 |
| Thyroid | 34% | **99.40%** | 0.99 | 0.99 | 0.99 |
| Infertility | 44% | **100.00%** | 1.00 | 1.00 | 1.00 |
| Menopause | 37% | **100.00%** | 1.00 | 1.00 | 1.00 |
| **Average** | **37.25%** | **99.70%** | 0.995 | 0.995 | 0.995 |

### 9.2 — Image Analysis Results
- **PCOS EfficientNet-B0:** Binary classification (Normal vs PCOS) on COCO-format ultrasound images
- **Thyroid YOLOv11n:** Object detection with bounding boxes, class labels, and confidence scores
- Both models run on **CPU** — EfficientNet inference < 1 second per image

### 9.3 — SHAP Explainability Validation
- **PCOS:** Top factors = Cycle Regularity, Testosterone, BMI (matches Rotterdam criteria)
- **Thyroid:** Top factors = TSH, T3, T4 (matches endocrinological guidelines)
- **Infertility:** Top factors = Age, FSH, Difficulty Getting Pregnant
- **Menopause:** Top factors = Hot Flashes, Age, FSH

### 9.4 — System Performance
- **Inference Latency:** All 4 models + SHAP < **2 seconds** on CPU
- **Image Analysis:** < 1 second per image on CPU
- **Total Model Size:** ~47 MB (25 MB tabular + 22 MB image models)
- **Upload Limit:** 16 MB max image upload

### 9.5 — Web Application Features Delivered
- ✅ 17 HTML templates (up from 8)
- ✅ User authentication (local + Google OAuth)
- ✅ Personal health dashboard with report history
- ✅ Ultrasound image upload and AI analysis
- ✅ Color-coded PDF clinical reports
- ✅ 3-tier personalized recommendations
- ✅ Password reset with timed tokens

---

## SLIDE 10 — Application Areas

### Primary Applications
| # | Application | How sheAnalyse is Used |
|:---|:---|:---|
| 1 | **Clinical Settings** | Screening tool in gynecology/endocrinology clinics; decision support for physicians |
| 2 | **Rural & Remote Healthcare** | First-line diagnostic tool for ASHA/ANM workers; no specialist needed |
| 3 | **Corporate Wellness** | Employee health screening; preventive healthcare programs |
| 4 | **Research & Academia** | Data collection for women's health studies; clinical trial recruitment |
| 5 | **Personal Health** | Self-monitoring for at-risk women; pre-conception health assessment |

### Extended Applications
| # | Application | Specific Use Cases |
|:---|:---|:---|
| 6 | **Government Programs** | Integration with PMJAY, National Digital Health Mission |
| 7 | **IVF & Fertility Clinics** | Pre-treatment PCOS screening; hormonal tracking |
| 8 | **Insurance Companies** | Risk stratification; personalized premium calculation |
| 9 | **Medical Education** | Clinical teaching aid for MBBS/postgrad students |
| 10 | **Telemedicine Platforms** | Preliminary screening before video consultations |

### Key Impact
- **Accessible:** Runs on standard laptop — deployable anywhere
- **Affordable:** Reduces diagnostic costs by 50–60%
- **Early Detection:** Prevents late-stage complications
- **Covers 200M+ women** affected by these conditions globally

---

## SLIDE 11 — Conclusion

- Successfully developed a **multi-modal AI diagnostic platform** that combines clinical data with medical ultrasound image analysis
- **Bootstrap Augmentation** overcame data scarcity — accuracy improved from **37.25% → 99.70%** average
- **Explainable AI (SHAP)** provides transparent, clinically meaningful explanations for every prediction
- Delivered a **production-grade web application** with 17 pages, authentication, dashboard, and PDF reports
- Entire system runs on **standard laptop CPU** — no GPU required — proving advanced medical AI can be made accessible
- Created the **first unified platform** assessing 4 women's health conditions simultaneously
- **Personalized 3-tier recommendations** translate AI predictions into actionable health guidance

---

## SLIDE 12 — Future Scope

| # | Enhancement | Technology | Advantage |
|:---|:---|:---|:---|
| 1 | **Full-Stack Upgrade** | FastAPI + React.js | Async handling, real-time updates, modern UX |
| 2 | **Temporal Health Tracking** | LSTM Neural Networks | Predict health trajectory from assessment history; early deterioration alerts |
| 3 | **NLP Symptom Chatbot** | BERT / GPT | 24/7 AI-based symptom checking and health education |
| 4 | **Mobile Application** | React Native | Android/iOS access for wider reach |
| 5 | **Telemedicine Integration** | WebRTC / Twilio | Video consultation with doctors; digital prescriptions |
| 6 | **Blockchain Health Records** | Distributed Ledger | Immutable, patient-controlled medical records |
| 7 | **Wearable Integration** | Fitbit / Apple Watch API | Real-time heart rate, sleep, menstrual cycle data |
| 8 | **Federated Learning** | Privacy-preserving ML | Train across hospitals without sharing patient data |
| 9 | **Cloud Deployment** | Docker + Kubernetes + AWS | Scalable production infrastructure with CI/CD and monitoring |

---

## SLIDE 13 — Thank You / Q&A

- **Project Title:** sheAnalyse (WomenCareAI)
- **Team:** Anurag, Prashanth, Shravya, Sowmya
- **Guide:** Dr. Vineetha Pais
- **Key Achievement:** 99.7% accuracy | Multi-Modal AI | Explainable | CPU-Optimized
- **Questions?**

---

## 📝 SPEAKER NOTES — Key Points to Emphasize During Presentation

### For Introduction slide:
- Mention the **200 million women** affected globally to set the scale
- Emphasize that this is a **multi-condition** system (4 conditions in 1 platform) — not single-condition like most research

### For Problem Statement slide:
- Stress the **34–44% baseline accuracy** — this was the starting point that needed improvement
- Mention **rural healthcare gap** — no specialist access in tier-2/3 cities

### For What We Changed slide (SLIDE 6 — NEW SLIDE):
- This is the **key slide** — shows all the upgrades from baseline to current system
- Walk through the comparison table row by row
- Highlight the **accuracy jump from 37.25% → 99.70%** — this is the headline result

### For Results slide:
- Emphasize the **before vs after** accuracy table — dramatic improvement
- Mention that SHAP factors **align with established clinical criteria** (Rotterdam for PCOS, endocrine guidelines for Thyroid)
- Point out **< 2 second inference on CPU** — no expensive hardware needed

### For Conclusion:
- Stress the **accessibility angle** — this can be deployed in any clinic, even rural ones
- The system doesn't just predict risk — it **explains why** and **tells you what to do about it**
