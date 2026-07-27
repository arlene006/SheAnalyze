# Women's Health App - Project Analysis Report

## Executive Summary

This comprehensive analysis examines the **Women's Health App**, a Flask-based web application that uses machine learning to predict health risks related to four women's health conditions: **PCOS, Thyroid disorders, Infertility, and Menopause**. The application collects user health data, performs ML-based risk assessments, provides personalized recommendations, and generates PDF reports.

---

## 1. Application Structure and Architecture

### 1.1 Project Directory Structure

```
WomensHealthApp/
├── app.py                    # Main Flask application (17.6 KB)
├── data/                     # Training datasets (4 CSV files)
├── models/                   # Trained ML models (24 .pkl files)
├── notebooks/                # Jupyter notebooks for model training (4 files)
├── static/                   # Static assets (CSS, videos)
│   ├── css/
│   │   └── style.css
│   └── videos/
├── templates/                # HTML templates (8 files)
│   ├── home.html
│   ├── index.html
│   ├── result.html
│   ├── bmi_calculator.html
│   ├── health_fitness.html
│   ├── lab_reports.html
│   ├── lifestyle.html
│   └── error.html
└── venv/                     # Python virtual environment
```

### 1.2 Technology Stack

**Backend:**
- **Flask** - Web framework
- **Python 3.x** - Core programming language
- **joblib** - Model serialization
- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **SHAP** - Model explainability
- **reportlab** - PDF generation

**Machine Learning:**
- **scikit-learn** - ML algorithms (Random Forest, Gradient Boosting)
- **SimpleImputer** - Missing value handling
- **LabelEncoder** - Categorical encoding

**Frontend:**
- HTML5
- CSS3 (custom styling in `style.css`)
- Embedded video backgrounds

---

## 2. Machine Learning Models Analysis

### 2.1 Model Overview

The application uses **four independent ML models**, one for each health condition:

| Condition | Primary Model | Model File | Accuracy |
|-----------|--------------|------------|----------|
| **PCOS** | Random Forest | `PCOS_model.pkl` | **34%** |
| **Thyroid** | Gradient Boosting | `Thyroid_GB_model.pkl` | **34%** |
| **Infertility** | Gradient Boosting Enhanced | `Infertility_GB_Enhanced.pkl` | **44%** |
| **Menopause** | Random Forest | `Menopause_model.pkl` | **37%** |

### 2.2 Algorithms Used

#### Random Forest Classifier
- **Used in:** PCOS and Menopause models
- **Configuration:**
  - `n_estimators=200` (200 decision trees)
  - `max_depth=10` (maximum tree depth)
  - `random_state=42` (reproducibility)
  - `class_weight='balanced'` (handles class imbalance)

#### Gradient Boosting Classifier
- **Used in:** Thyroid and Infertility models (enhanced versions)
- **Advantages:** Better performance on complex patterns
- **File sizes:** Larger (8-23 MB) compared to Random Forest (3-4 MB)

### 2.3 Model Performance Metrics

From the Jupyter notebooks, here are the detailed performance metrics:

#### PCOS Model
```
Model Accuracy: 0.34 (34%)
Weighted Average Metrics:
  - Precision: 0.34
  - Recall: 0.34
  - F1-Score: 0.33
```

#### Thyroid Model
```
Model Accuracy: 0.34 (34%)
Weighted Average Metrics:
  - Precision: 0.33
  - Recall: 0.34
  - F1-Score: 0.32
```

#### Infertility Model
```
Model Accuracy: 0.44 (44%)
Weighted Average Metrics:
  - Precision: 0.44
  - Recall: 0.44
  - F1-Score: 0.44
```

#### Menopause Model
```
Model Accuracy: 0.37 (37%)
Weighted Average Metrics:
  - Precision: 0.34
  - Recall: 0.37
  - F1-Score: 0.35
```

> [!IMPORTANT]
> **Performance Note:** The accuracy ranges from 34-44%, which suggests there is significant room for improvement through:
> - Feature engineering
> - Hyperparameter tuning
> - Advanced ensemble methods
> - Deep learning approaches
> - Larger, more diverse datasets

### 2.4 Model Files in Production

The `models/` directory contains **24 files**, including:
- Base models (Random Forest)
- Enhanced models (Gradient Boosting)
- Model column definitions (`.pkl` files storing feature names)
- Preprocessor pipelines
- Experimental ensemble models

**Currently loaded models** (from `app.py`):
```python
MODEL_FILES = {
    'pcos': ('PCOS_model.pkl', 'PCOS_model_columns.pkl'),
    'thyroid': ('Thyroid_GB_model.pkl', 'Thyroid_model_columns.pkl'),
    'infertility': ('Infertility_GB_Enhanced.pkl', 'Infertility_model_columns.pkl'),
    'menopause': ('Menopause_model.pkl', 'Menopause_model_columns.pkl')
}
```

---

## 3. Data Processing and Preprocessing

### 3.1 Dataset Characteristics

Each condition has its own dataset in the `data/` folder:
- **Size:** 500 samples each
- **Features:** 64 columns per dataset
- **Format:** CSV files
- **Target Variables:** `risk_level` (categorical), `risk_percentage` (numerical)

### 3.2 Preprocessing Pipeline

The notebooks reveal a consistent preprocessing workflow:

#### Step 1: Column Standardization
```python
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
```

#### Step 2: Feature-Target Separation
```python
X = df.drop(['risk_level', 'risk_percentage'], axis=1)
y = df['risk_level']
```

#### Step 3: Categorical and Numerical Column Identification
```python
cat_cols = X.select_dtypes(include=['object']).columns
num_cols = X.select_dtypes(exclude=['object']).columns
```

#### Step 4: Missing Value Imputation
**Numerical features:**
```python
num_imputer = SimpleImputer(strategy='mean')
X[num_cols] = num_imputer.fit_transform(X[num_cols])
```

**Categorical features:**
```python
cat_imputer = SimpleImputer(strategy='most_frequent')
X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
```

#### Step 5: Encoding
```python
encoder = LabelEncoder()
for col in cat_cols:
    X[col] = encoder.fit_transform(X[col])

y = LabelEncoder().fit_transform(y)
```

#### Step 6: Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

### 3.3 Feature Engineering

The datasets include a comprehensive set of features:
- **Demographics:** Age
- **Symptoms:** Various condition-specific symptoms
- **Lab Results:** Medical test values (optional)
- **Lifestyle Factors:** Exercise, diet, stress levels
- **Medical History:** Previous diagnoses, family history

---

## 4. Application Features and Functionality

### 4.1 Core Features

#### 🏠 Homepage (`home.html`)
- Hero section with video background
- Brand information and mission statement
- Call-to-action buttons
- Feature highlights
- Modal with assessment details

#### 📋 Assessment Form (`index.html`)
Multi-step form collecting:
- Personal information (age, demographics)
- Health symptoms
- Medical history
- Lifestyle factors
- Optional lab results

#### 🧮 BMI Calculator (`bmi_calculator.html`)
- Standalone BMI calculation tool
- Weight and height inputs
- BMI category classification

#### 🔬 Lab Reports (`lab_reports.html`)
- Optional medical test results input
- Integration with risk assessment

#### 💪 Health & Fitness (`health_fitness.html`)
- Exercise and lifestyle questionnaire
- Physical activity tracking

#### 📊 Results Page (`result.html`)
- Risk scores for all 4 conditions
- Top 3 influencing factors (SHAP explanation)
- Personalized recommendations
- PDF download option

### 4.2 Model Explainability with SHAP

The application uses **SHAP (SHapley Additive exPlanations)** to explain predictions:

```python
def explain_prediction(model, input_data, feature_names):
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(input_data)
        # ... feature importance extraction ...
        return [f"{k} ({v:.3f})" for k, v in sorted_features[:3]]
    except Exception:
        return ["Age", "BMI", "Stress Level"]
```

**Output:** Top 3 features with their impact scores, displayed to users for transparency.

### 4.3 PDF Report Generation

Uses **ReportLab** library to create downloadable health reports including:
- User information
- Risk assessment results
- Personalized recommendations
- Timestamp

### 4.4 Recommendation System

Custom recommendations are generated based on:
1. **Risk level** (Low/Moderate/High)
2. **Condition type** (PCOS, Thyroid, Infertility, Menopause)
3. **Top influencing factors** from SHAP

---

## 5. Application Routes and Endpoints

| Route | Method | Template | Purpose |
|-------|--------|----------|---------|
| `/` | GET | `home.html` | Landing page |
| `/start-assessment` | GET | `index.html` | Assessment form |
| `/bmi-calculator` | GET | `bmi_calculator.html` | BMI tool |
| `/lab-reports` | GET | `lab_reports.html` | Lab input |
| `/health-fitness` | GET | `health_fitness.html` | Lifestyle form |
| `/predict` | POST | `result.html` | ML prediction |

### Key Prediction Logic

```python
@app.route('/predict', methods=['POST'])
def predict():
    # 1. Collect form data
    # 2. Create input dataframe with all 4 condition models
    # 3. Run predictions for all 4 models
    # 4. Extract SHAP explanations
    # 5. Generate recommendations
    # 6. Return results
```

---

## 6. Training Notebooks Analysis

Each condition has a dedicated Jupyter notebook in `notebooks/`:
- `PCOS_Model.ipynb`
- `Thyroid_Model.ipynb`
- `Infertility_Model.ipynb`
- `Menopause_Model.ipynb`

**Notebook Structure:**
1. **Library Imports**
2. **Data Loading** from `../data/`
3. **Exploratory Data Analysis**
4. **Data Preprocessing**
5. **Model Training** (Random Forest / Gradient Boosting)
6. **Model Evaluation** (accuracy, classification report, confusion matrix)
7. **Model Serialization** using `joblib.dump()`
8. **Feature Importance Visualization**

---

## 7. Static Assets

### CSS Styling (`style.css`)
- Custom styling for 8 HTML pages
- Responsive design
- Professional medical theme

### Videos
- Hero section background videos
- Enhances user engagement

---

## 8. Strengths and Notable Features

✅ **Multi-condition Risk Assessment** - Simultaneous evaluation for 4 conditions  
✅ **Model Explainability** - SHAP integration for transparency  
✅ **Comprehensive Data Collection** - 64 features per model  
✅ **Missing Data Handling** - Robust imputation strategy  
✅ **User-Friendly Interface** - Multi-page forms with clear navigation  
✅ **PDF Report Generation** - Downloadable health reports  
✅ **Modular Architecture** - Separate models for each condition  
✅ **Reproducible Training** - Jupyter notebooks with complete pipeline  

---

## 9. Technical Observations

### 9.1 Model Performance Concerns

> [!WARNING]
> **Accuracy Levels:** Current models show modest accuracy (34-44%). This may be due to:
> - Limited training data (500 samples per condition)
> - Class imbalance issues
> - Simple preprocessing (LabelEncoder vs. One-Hot Encoding)
> - Need for feature selection/engineering

### 9.2 Missing Components

📋 **No `requirements.txt`** - Dependencies not documented  
📋 **No README.md** - Project documentation missing  
📋 **No configuration file** - Hardcoded paths and settings  
📋 **No unit tests** - Testing framework not implemented  
📋 **No API versioning** - Single monolithic application  

### 9.3 Scalability Considerations

- **Single-server architecture** - No load balancing
- **In-memory model loading** - May consume significant RAM
- **Synchronous processing** - No async/queue for predictions
- **No database** - No user data persistence

---

## 10. Dataset Example (PCOS)

Sample features from `PCOS_health_dataset.csv`:
- Patient demographics (age, location)
- Symptoms (irregular periods, acne, weight gain)
- Medical history (diabetes, hypertension)
- Lab results (hormone levels, glucose, cholesterol)
- Lifestyle (exercise frequency, stress level, diet)
- **Target:** `risk_level` (Low/Moderate/High), `risk_percentage` (0-100)

---

## Summary

The **Women's Health App** is a functional Flask-based ML application with a solid foundation in multi-condition health risk prediction. It demonstrates good software engineering practices with modular code, model explainability, and user-friendly interfaces. However, there are opportunities to improve model accuracy, add comprehensive documentation, implement testing, and enhance scalability for production deployment.

**Next Steps:** Proceed to Phase 2 to create detailed recommendations for project enhancement.
