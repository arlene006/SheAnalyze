from flask import Flask, render_template, request, Response, jsonify
import joblib
import numpy as np
import pandas as pd
import os
from dotenv import load_dotenv

# Load environment variables (e.g. GEMINI_API_KEY)
load_dotenv()

import re
import traceback
import shap
import base64
import io as _io
from pathlib import Path
from PIL import Image as PILImage
import json

from flask_login import LoginManager, current_user, login_required
from models_db import db, User, Report, ImageReport
from auth import auth_bp, setup_oauth
from dashboard import dashboard_bp
from recommendations import generate_recommendations, generate_image_recommendations

# PyTorch / torchvision for PCOS image model
import torch
import torch.nn as nn
from torchvision import models, transforms

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB upload limit

# Auth & DB Config
app.config['SECRET_KEY'] = 'sheanalyze-super-secret-key-123' # Change in prod
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///sheanalyze.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

# Init DB
db.init_app(app)

# Init Login Manager
login_manager = LoginManager()
login_manager.login_view = 'auth.login'
login_manager.login_message_category = 'info'
login_manager.init_app(app)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Init OAuth (Google)
setup_oauth(app)

# Register Blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(dashboard_bp)

# Create DB tables if they don't exist
with app.app_context():
    db.create_all()

# ==========================================================
# CHATBOT API
# ==========================================================

from chatbot import get_chatbot_response

@app.route('/api/chat', methods=['POST'])
def chat_api():
    try:
        data = request.get_json()
        if not data or 'message' not in data:
            return jsonify({'error': 'Message is required'}), 400
        
        user_message = data['message']
        html_response = get_chatbot_response(user_message)
        
        return jsonify({'html_response': html_response})
    except Exception as e:
        print(f"Chatbot API error: {e}")
        return jsonify({'error': 'Internal server error processing chat'}), 500

# =====================================================
#  Load Tabular Models, Preprocessors & Columns
# =====================================================
MODELS_DIR = 'models'

# =====================================================
#  Load Image Models (PCOS EfficientNet-B0 + Thyroid YOLOv11n)
# =====================================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PCOS_IMG_SIZE = 224
PCOS_CLASSES = ['normal', 'pcos']  # sorted alphabetically as during training

# --- PCOS Image Model ---
pcos_image_model = None
try:
    pcos_ckpt_path = os.path.join(MODELS_DIR, 'PCOS_image_model.pth')
    pcos_ckpt = torch.load(pcos_ckpt_path, map_location=DEVICE, weights_only=False)
    num_classes = pcos_ckpt.get('num_classes', 2)
    pcos_image_model = models.efficientnet_b0(weights=None)
    pcos_image_model.classifier[1] = nn.Linear(
        pcos_image_model.classifier[1].in_features, num_classes
    )
    pcos_image_model.load_state_dict(pcos_ckpt['model_state_dict'])
    pcos_image_model.to(DEVICE).eval()
    print(f"[LOADED] PCOS Image Model (EfficientNet-B0) — val_acc={pcos_ckpt.get('val_acc', '?'):.2%}")
except Exception as e:
    print(f"[LOAD ERROR] PCOS Image Model: {e}")
    pcos_image_model = None

# Preprocessing transform for PCOS inference (same as val_tf in training)
pcos_inference_tf = transforms.Compose([
    transforms.Resize((PCOS_IMG_SIZE, PCOS_IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# --- Thyroid YOLO Model ---
thyroid_yolo_model = None
try:
    from ultralytics import YOLO
    thyroid_model_path = os.path.join(MODELS_DIR, 'Thyroid_yolo_model.pt')
    thyroid_yolo_model = YOLO(thyroid_model_path)
    print(f"[LOADED] Thyroid YOLO Model (YOLOv11n) OK")
except Exception as e:
    print(f"[LOAD ERROR] Thyroid YOLO Model: {e}")
    thyroid_yolo_model = None

MODEL_FILES = {
    'pcos': ('PCOS_GB_Bootstrap.pkl', 'PCOS_model_columns.pkl'),
    'thyroid': ('Thyroid_GB_Bootstrap.pkl', 'Thyroid_model_columns.pkl'),
    'infertility': ('Infertility_GB_Bootstrap.pkl', 'Infertility_model_columns.pkl'),
    'menopause': ('Menopause_GB_Bootstrap.pkl', 'Menopause_model_columns.pkl')
}

models = {}
preprocessors = {}
label_encoders = {}
model_columns = {}

def _patch_preprocessor_imputers(prep):
    """
    Fix sklearn version-mismatch: models trained with sklearn 1.7.x have
    SimpleImputer objects that are missing `_fill_dtype` when loaded in 1.8.x+.
    This walks the preprocessor pipeline tree and patches each SimpleImputer.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    import numpy as np

    def _patch_imputer(imp):
        if isinstance(imp, SimpleImputer) and not hasattr(imp, '_fill_dtype'):
            # Infer dtype from the fitted statistics, or default to float64
            if hasattr(imp, 'statistics_') and imp.statistics_ is not None:
                imp._fill_dtype = np.asarray(imp.statistics_).dtype
            else:
                imp._fill_dtype = np.float64
            print(f"  [PATCH] Added _fill_dtype={imp._fill_dtype} to SimpleImputer")

    def _walk(obj):
        if isinstance(obj, SimpleImputer):
            _patch_imputer(obj)
        elif isinstance(obj, Pipeline):
            for name, step in obj.steps:
                _walk(step)
        elif isinstance(obj, ColumnTransformer):
            for name, trans, cols in obj.transformers_:
                _walk(trans)
            if hasattr(obj, 'remainder') and hasattr(obj, '_remainder'):
                _walk(obj._remainder[1] if isinstance(obj._remainder, tuple) else obj._remainder)

    if prep is not None:
        _walk(prep)

for key, (model_fn, cols_fn) in MODEL_FILES.items():
    model_path = os.path.join(MODELS_DIR, model_fn)
    cols_path = os.path.join(MODELS_DIR, cols_fn)
    try:
        loaded = joblib.load(model_path)
        if isinstance(loaded, dict):
            models[key] = loaded.get("model")
            preprocessors[key] = loaded.get("preprocessor")
            label_encoders[key] = loaded.get("label_encoder")
        else:
            models[key] = loaded
            preprocessors[key] = None
            label_encoders[key] = None
        # Patch any SimpleImputer objects missing _fill_dtype (sklearn version mismatch fix)
        _patch_preprocessor_imputers(preprocessors[key])
        print(f"[LOADED] {key.upper()} model OK")
    except Exception as e:
        print(f"[LOAD ERROR] Could not load model for {key}: {e}")
        models[key] = None
        preprocessors[key] = None
        label_encoders[key] = None
    try:
        model_columns[key] = joblib.load(cols_path)
        print(f"[LOADED] {key.upper()} columns OK")
    except Exception as e:
        print(f"[COLUMNS WARNING] Missing columns for {key}: {e}")
        model_columns[key] = None

# =====================================================
#  Preprocessor Input Column Names (Title_Case as trained)
# =====================================================
NUMERIC_COLS = [
    'Age', 'BMI', 'Hemoglobin', 'Ferritin', 'Serum_Iron', 'Vitamin_B12',
    'TSH', 'T3', 'T4', 'Testosterone', 'LH', 'FSH', 'Prolactin',
    'Fasting_Glucose', 'HbA1c', 'Vitamin_D', 'Total_Cholesterol',
    'Sleep_Hours', 'Water_Intake',
    'Irregular_or_absent_periods', 'Excessive_hair_growth', 'Weight_gain',
    'Acne', 'Hair_loss_thinning', 'Dark_patches_skin',
    'Difficulty_getting_pregnant', 'Unexplained_weight_changes',
    'Extreme_fatigue', 'Cold_or_heat_sensitivity', 'Dry_skin_or_sweating',
    'Heart_palpitations', 'Anxiety_depression', 'Constipation_or_frequent_bowel',
    'Memory_issues', 'Pale_skin', 'Shortness_of_breath', 'Cold_hands_feet',
    'Brittle_nails', 'Unusual_cravings', 'Restless_leg_syndrome',
    'Heavy_menstrual_periods', 'Hot_flashes', 'Vaginal_dryness', 'Joint_pain',
    'Reduced_fertility', 'Bone_loss', 'Mood_swings', 'Sleep_problems',
    'Decreased_libido', 'Breast_tenderness', 'Pelvic_pain',
    'FH_PCOS', 'FH_Thyroid', 'FH_Diabetes', 'FH_Infertility',
    'FH_Anemia', 'FH_Early_Menopause'
]
CATEGORICAL_COLS = ['Cycle_Regularity', 'Menstrual_Flow', 'Exercise_Frequency', 'Diet_Quality', 'Stress_Level']
# OHE category values (same order as sklearn fit)
CAT_CATEGORIES = {
    'Cycle_Regularity':   ['Irregular', 'Regular'],
    'Menstrual_Flow':     ['Heavy', 'Light', 'Normal'],
    'Exercise_Frequency': ['1-2/week', '3-4/week', 'Daily', 'Rarely'],
    'Diet_Quality':       ['Excellent', 'Fair', 'Good', 'Poor'],
    'Stress_Level':       ['High', 'Low', 'Moderate'],
}
# Full list of 73 feature names after preprocessing (57 numeric + 16 OHE)
PROCESSED_FEATURE_NAMES = list(NUMERIC_COLS)  # indices 0-56
for cat_col, cats in CAT_CATEGORIES.items():
    for c in cats:
        PROCESSED_FEATURE_NAMES.append(f"{cat_col}={c}")

# Optional lab fields — if left at 0 they should NOT appear as key factors
OPTIONAL_LAB_COLS = {
    'Hemoglobin', 'Ferritin', 'Serum_Iron', 'Vitamin_B12', 'TSH', 'T3', 'T4',
    'Testosterone', 'LH', 'FSH', 'Prolactin', 'Fasting_Glucose', 'HbA1c',
    'Vitamin_D', 'Total_Cholesterol'
}

ALL_PREPROCESSOR_COLS = NUMERIC_COLS + CATEGORICAL_COLS
print(f"[OK] Preprocessor input columns: {len(ALL_PREPROCESSOR_COLS)} -> processed: {len(PROCESSED_FEATURE_NAMES)}")

# =====================================================
#  Helper Functions
# =====================================================
def explain_with_shap(model, X_processed, row_dict):
    """
    Use SHAP TreeExplainer on the preprocessed input.
    Returns top-3 human-readable factor names, skipping zero-value optional labs.
    """
    try:
        import shap as _shap
        # Using the base Explainer often avoids specific library-level version checks that TreeExplainer performs
        explainer = _shap.Explainer(model)
        shap_result = explainer(X_processed)

        # Handle different SHAP return types (array vs Explanation object)
        if hasattr(shap_result, "values"):
            # New SHAP API (v0.36+)
            vals = shap_result.values[0]
            # For classification, vals is often (features, classes) or just (features)
            if len(vals.shape) > 1:
                sv = np.abs(vals[:, 1]) # Take positive class
            else:
                sv = np.abs(vals)
        else:
            # Older SHAP API
            shap_values = explainer.shap_values(X_processed)
            if isinstance(shap_values, list):
                sv = np.abs(shap_values[1][0]) if len(shap_values) > 1 else np.abs(shap_values[0][0])
            else:
                sv = np.abs(shap_values[0])

        sv = np.array(sv).flatten()

        # Build sorted (name, importance) pairs, skipping zero-value optional labs
        pairs = []
        for idx, importance in enumerate(sv):
            if idx >= len(PROCESSED_FEATURE_NAMES):
                break
            raw_name = PROCESSED_FEATURE_NAMES[idx]   # e.g. 'TSH' or 'Cycle_Regularity=Regular'
            # Extract the base column name (before '=')
            base_col = raw_name.split('=')[0]
            # Skip optional lab columns that user left blank (value == 0)
            if base_col in OPTIONAL_LAB_COLS and row_dict.get(base_col, 0) == 0:
                continue
            # Make human-readable label
            if '=' in raw_name:
                # Categorical OHE — show parent column only
                label = base_col.replace('_', ' ')
            else:
                label = raw_name.replace('_', ' ')
            pairs.append((label, importance))

        # Sort by importance descending
        pairs.sort(key=lambda x: x[1], reverse=True)
        # De-duplicate labels (multiple OHE cols may have same parent)
        seen = set()
        top = []
        for label, imp in pairs:
            if label not in seen:
                seen.add(label)
                top.append(f"{label} ({imp:.3f})")
            if len(top) == 3:
                break

        return top if top else ["Unable to calculate key factors"]

    except Exception as e:
        print(f"[WARN] SHAP failed: {e}, falling back to feature_importances_")
        return explain_with_feature_importance(model, row_dict)


def explain_with_feature_importance(model, row_dict):
    """Fallback: use global feature_importances_, skip zero optional labs."""
    try:
        if not hasattr(model, "feature_importances_"):
            return ["Unable to calculate key factors"]
        imp = model.feature_importances_
        pairs = []
        for idx, importance in enumerate(imp):
            if idx >= len(PROCESSED_FEATURE_NAMES):
                break
            raw_name = PROCESSED_FEATURE_NAMES[idx]
            base_col = raw_name.split('=')[0]
            if base_col in OPTIONAL_LAB_COLS and row_dict.get(base_col, 0) == 0:
                continue
            label = base_col.replace('_', ' ') if '=' in raw_name else raw_name.replace('_', ' ')
            pairs.append((label, importance))
        pairs.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        top = []
        for label, importance in pairs:
            if label not in seen:
                seen.add(label)
                top.append(f"{label} ({importance:.3f})")
            if len(top) == 3:
                break
        return top if top else ["Unable to calculate key factors"]
    except Exception as e:
        print(f"[WARN] feature_importances_ fallback failed: {e}")
        return ["Unable to calculate key factors"]

def format_factors_readably(factors):
    if not factors or "Unable" in factors[0]:
        return "Unable to determine key factors based on current data."
    clean = [f.split('(')[0].replace('_', ' ').strip() for f in factors]
    if len(clean) == 1:
        return f"Your {clean[0]} is the main influencing factor."
    elif len(clean) == 2:
        return f"Your {clean[0]} and {clean[1]} are the main influencing factors."
    else:
        return f"Your {clean[0]}, {clean[1]}, and {clean[2]} are the most significant factors influencing this result."

# =====================================================
#  Recommendations Mapping
# =====================================================
recommendation_map = {
    "exercise frequency": [
        "Increase your weekly physical activity — aim for at least 150 minutes of moderate exercise.",
        "Incorporate strength training twice a week to regulate hormones.",
    ],
    "cycle regularity": [
        "Track your menstrual cycle regularly to spot early signs of irregularity.",
        "Balance your diet with iron and vitamin B12-rich foods to support cycle health.",
    ],
    "brittle nails": [
        "Include biotin, zinc, and iron in your diet to strengthen nails.",
        "Stay hydrated and avoid excessive chemical nail treatments.",
    ],
    "age": [
        "Ensure yearly health checkups to monitor hormone and thyroid function.",
        "Adopt a balanced diet rich in antioxidants to slow hormonal aging.",
    ],
    "bmi": [
        "Maintain a healthy BMI through balanced diet and portion control.",
        "Combine cardio and yoga for sustained weight management.",
    ],
    "pale skin": [
        "Include iron and vitamin B12-rich foods like spinach, eggs, and fish.",
        "Check for anemia or thyroid issues if fatigue accompanies pale skin.",
    ],
    "weight gain": [
        "Focus on low-GI foods and cut refined sugars.",
        "Stay consistent with daily walking or light cardio.",
    ],
    "unexplained weight changes": [
        "Monitor diet closely and get thyroid levels checked.",
        "Ensure consistent sleep patterns and reduce stress.",
    ],
    "tsh": [
        "Get your thyroid levels checked regularly as TSH plays a key role in metabolic regulation.",
        "Avoid self-medicating for thyroid issues — consult an endocrinologist.",
    ],
    "fsh": [
        "Track FSH levels closely as they are important indicators of fertility and menopause.",
    ],
    "lh": [
        "LH levels can affect ovulation — discuss any concerns with your gynecologist.",
    ],
    "testosterone": [
        "Elevated testosterone can indicate PCOS — work with your doctor on a management plan.",
    ],
}

# =====================================================
#  Personalized Recommendation Generator
# =====================================================
def generate_personalized_recommendations(exercise_val, diet_val, sleep_val, stress_val, condition, factors):
    recs = []

    if exercise_val == "Never":
        recs.append("Try to include light exercise like yoga or brisk walking 3–4 times a week.")
    elif exercise_val in ("1-2 times per week",):
        recs.append("You're exercising moderately — a little more consistency can improve hormonal balance.")
    else:
        recs.append("You're maintaining good physical activity — keep it up! 💪")

    if diet_val in ("Poor", "Fair"):
        recs.append("Focus on high-fiber foods, lean protein, and avoid processed sugar.")
    else:
        recs.append("Your diet looks balanced — great job maintaining nutritional discipline 🥗")

    if sleep_val < 6:
        recs.append("Try to get 7–8 hours of sleep daily for proper hormonal recovery.")

    if stress_val == "High":
        recs.append("Practice relaxation techniques like deep breathing or meditation to lower stress levels.")

    if condition == "PCOS":
        recs.append("Track your cycles regularly and maintain stable weight.")
    elif condition == "THYROID":
        recs.append("Monitor your thyroid hormone levels every 6–12 months.")
    elif condition == "INFERTILITY":
        recs.append("Maintain a healthy BMI and reduce caffeine intake for fertility support.")
    elif condition == "MENOPAUSE":
        recs.append("Stay hydrated and include calcium-rich foods to support bone health.")

    for f in factors:
        key = f.split("(")[0].strip().lower()
        if key in recommendation_map:
            recs.extend(recommendation_map[key])

    return list(dict.fromkeys(recs))

# =====================================================
#  Routes
# =====================================================
@app.route('/')
def home():
    reports = []
    image_reports = []
    if current_user.is_authenticated:
        reports = Report.query.filter_by(user_id=current_user.id).order_by(Report.created_at.desc()).all()
        image_reports = ImageReport.query.filter_by(user_id=current_user.id).order_by(ImageReport.created_at.desc()).all()
    return render_template('home.html', reports=reports, image_reports=image_reports)

# =====================================================
#  Image Analysis Routes
# =====================================================
@app.route('/image-analysis')
@login_required
def image_analysis():
    return render_template('image_analysis.html')

@app.route('/image-predict', methods=['POST'])
@login_required
def image_predict():
    try:
        model_type = request.form.get('model_type', 'pcos')
        file = request.files.get('image')

        if file is None or file.filename == '':
            return render_template('image_result.html',
                                   error='No image file uploaded. Please select an image.')

        # Read uploaded image
        img_bytes = file.read()
        img = PILImage.open(_io.BytesIO(img_bytes)).convert('RGB')

        # Encode original upload as base64 for display
        buf = _io.BytesIO()
        img.save(buf, format='PNG')
        original_b64 = base64.b64encode(buf.getvalue()).decode('utf-8')

        # =====================================================
        #  Image Validation: Check if image looks like an ultrasound
        # =====================================================
        def is_likely_ultrasound(image):
            """
            Strict validation to determine if an uploaded image is a medical
            ultrasound. Uses multiple heuristics to reject selfies, portraits,
            landscapes, and other non-medical images.
            Returns (is_ultrasound, score, details).
            """
            try:
                # Resize for faster analysis
                analysis_img = image.resize((256, 256))
                img_array = np.array(analysis_img, dtype=np.float32)
                
                score = 0
                details = []
                r, g, b = img_array[:,:,0], img_array[:,:,1], img_array[:,:,2]
                gray = np.mean(img_array, axis=2)
                total_pixels = gray.size
                
                # ======================================================
                # CHECK 1: High-Saturation Pixel Detection (HSV-based)
                # Ultrasounds are almost entirely grayscale.
                # Even small amounts of vivid color → NOT an ultrasound.
                # ======================================================
                # Calculate per-pixel saturation: sat = (max - min) / max
                px_max = np.maximum(np.maximum(r, g), b)
                px_min = np.minimum(np.minimum(r, g), b)
                # Avoid division by zero
                safe_max = np.where(px_max > 0, px_max, 1)
                saturation = (px_max - px_min) / safe_max
                
                # Count pixels with significant color (saturation > 0.15)
                colorful_pixels = np.sum(saturation > 0.15) / total_pixels
                # Count very vivid pixels (saturation > 0.35)
                vivid_pixels = np.sum(saturation > 0.35) / total_pixels
                
                if colorful_pixels < 0.05 and vivid_pixels < 0.02:
                    score += 30  # Truly grayscale — strong ultrasound signal
                    details.append(f"grayscale (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
                elif colorful_pixels < 0.15 and vivid_pixels < 0.05:
                    score += 10  # Mostly grayscale, minor color artifacts
                    details.append(f"mostly_gray (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
                else:
                    score -= 20  # PENALTY: significant color — likely not ultrasound
                    details.append(f"HAS_COLOR (colorful={colorful_pixels:.1%}, vivid={vivid_pixels:.1%})")
                
                # ======================================================
                # CHECK 2: Skin Tone Detection
                # If image has significant skin-colored pixels → NOT ultrasound.
                # Skin tones: R > 80, G > 50, B > 30, R > G > B, low saturation
                # ======================================================
                skin_mask = (
                    (r > 80) & (g > 50) & (b > 30) &
                    (r > g) & (g > b) &
                    ((r - g) > 5) &
                    ((r - b) > 15) &
                    (saturation > 0.08) & (saturation < 0.65)
                )
                skin_ratio = np.sum(skin_mask) / total_pixels
                
                if skin_ratio > 0.10:
                    score -= 30  # HEAVY PENALTY: lots of skin → selfie/portrait
                    details.append(f"SKIN_DETECTED ({skin_ratio:.1%})")
                elif skin_ratio > 0.03:
                    score -= 10  # Some skin-like pixels
                    details.append(f"some_skin ({skin_ratio:.1%})")
                else:
                    score += 10  # No skin — good for ultrasound
                    details.append(f"no_skin ({skin_ratio:.1%})")
                
                # ======================================================
                # CHECK 3: Dark Background Ratio
                # Ultrasounds have 25%+ very dark pixels (scan cone background)
                # ======================================================
                dark_pixels = np.sum(gray < 30) / total_pixels
                
                if dark_pixels > 0.30:
                    score += 30  # Strong dark background — typical ultrasound
                    details.append(f"dark_bg ({dark_pixels:.0%})")
                elif dark_pixels > 0.15:
                    score += 15
                    details.append(f"some_dark ({dark_pixels:.0%})")
                else:
                    details.append(f"bright_img ({dark_pixels:.0%})")
                
                # ======================================================
                # CHECK 4: Grayscale Channel Correlation
                # In true grayscale images, R, G, B are nearly identical.
                # Calculate mean absolute difference across all channels.
                # ======================================================
                rg_diff = np.mean(np.abs(r - g))
                rb_diff = np.mean(np.abs(r - b))
                gb_diff = np.mean(np.abs(g - b))
                avg_channel_diff = (rg_diff + rb_diff + gb_diff) / 3.0
                
                if avg_channel_diff < 5:
                    score += 30  # Nearly perfect grayscale
                    details.append(f"perfect_gray (ch_diff={avg_channel_diff:.1f})")
                elif avg_channel_diff < 12:
                    score += 15  # Close to grayscale
                    details.append(f"near_gray (ch_diff={avg_channel_diff:.1f})")
                elif avg_channel_diff < 20:
                    score += 5
                    details.append(f"slight_color (ch_diff={avg_channel_diff:.1f})")
                else:
                    score -= 10  # PENALTY: definitely has color
                    details.append(f"COLORED (ch_diff={avg_channel_diff:.1f})")
                
                # Threshold: need 70+ to pass (max possible = 100)
                is_us = score >= 70
                print(f"[IMG-VALIDATE] Score={score}/100, is_ultrasound={is_us}, details={details}")
                return (is_us, score, details)
                
            except Exception as ex:
                print(f"[IMG-VALIDATE] Validation failed: {ex}")
                return (True, 100, ["validation_skipped"])  # Fail-open: allow if check fails

        # --- Run image validation ---
        is_us, us_score, us_details = is_likely_ultrasound(img)
        if not is_us:
            print(f"[IMG-VALIDATE] REJECTED — not an ultrasound (score={us_score})")
            return render_template('image_result.html',
                                   error=(
                                       'The uploaded image does not appear to be a medical ultrasound. '
                                       'Our AI models are trained specifically on ultrasound images and '
                                       'cannot provide meaningful results on other image types like '
                                       'selfies, photos, or non-medical images. '
                                       'Please upload a valid ovarian or thyroid ultrasound image.'
                                   ),
                                   not_ultrasound=True)

        # =====================================================
        #  Cross-Validation Helpers
        # =====================================================
        def run_pcos_check(image):
            """Run PCOS model on image, return (label, confidence) or None."""
            if pcos_image_model is None:
                return None
            try:
                tensor = pcos_inference_tf(image).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    out = pcos_image_model(tensor)
                    p = torch.softmax(out, dim=1)[0]
                    idx = torch.argmax(p).item()
                    conf = p[idx].item() * 100
                return (PCOS_CLASSES[idx].upper(), round(conf, 1))
            except Exception as ex:
                print(f"[CROSS-VAL] PCOS check failed: {ex}")
                return None

        def run_thyroid_check(image):
            """Run Thyroid YOLO on image, return detection count or None."""
            if thyroid_yolo_model is None:
                return None
            try:
                import tempfile as _tf
                with _tf.NamedTemporaryFile(suffix='.png', delete=False) as _tmp:
                    _tmp_path = _tmp.name
                    image.save(_tmp_path)
                res = thyroid_yolo_model.predict(source=_tmp_path, conf=0.25, save=False, verbose=False)
                os.unlink(_tmp_path)
                return len(res[0].boxes)
            except Exception as ex:
                print(f"[CROSS-VAL] Thyroid check failed: {ex}")
                return None

        if model_type == 'pcos':
            # ---- PCOS Classification ----
            if pcos_image_model is None:
                return render_template('image_result.html',
                                       error='PCOS Image Model is not loaded.')

            input_tensor = pcos_inference_tf(img).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                outputs = pcos_image_model(input_tensor)
                probs = torch.softmax(outputs, dim=1)[0]
                pred_idx = torch.argmax(probs).item()
                confidence = probs[pred_idx].item() * 100

            pred_label = PCOS_CLASSES[pred_idx].upper()

            # --- Cross-validate: also run thyroid model ---
            cross_warning = None
            thyroid_det_count = run_thyroid_check(img)
            if thyroid_det_count is not None and thyroid_det_count > 0:
                cross_warning = (
                    f"🔄 Cross-Validation Alert: Our thyroid model detected "
                    f"{thyroid_det_count} thyroid nodule(s) in this image. "
                    f"This may be a thyroid ultrasound rather than a PCOS/ovarian ultrasound. "
                    f"Please verify you uploaded the correct image type."
                )
                print(f"[CROSS-VAL] PCOS upload flagged — thyroid model found {thyroid_det_count} nodule(s)")
            elif confidence < 60:
                cross_warning = (
                    f"⚠️ Low Confidence Alert: The model confidence is only {round(confidence, 1)}%. "
                    f"This image may not be a clear ovarian/PCOS ultrasound. "
                    f"Please ensure you uploaded the correct image type for accurate results."
                )

            # --- Save to DB if logged in ---
            if current_user.is_authenticated:
                report = ImageReport(
                    user_id=current_user.id,
                    model_type='pcos',
                    prediction=pred_label,
                    confidence=confidence,
                    detections=None,
                    original_image=original_b64,
                    result_image=None
                )
                db.session.add(report)
                db.session.commit()
                report_id = report.id
            else:
                report_id = None
                
            recs = generate_image_recommendations('pcos', pred_label, round(confidence, 1))
            return render_template('image_result.html',
                                   model_type='pcos',
                                   prediction=pred_label,
                                   confidence=round(confidence, 1),
                                   original_image=original_b64,
                                   result_image=None,
                                   cross_warning=cross_warning,
                                   recommendations=recs,
                                   report_id=report_id)

        elif model_type == 'thyroid':
            # ---- Thyroid Detection ----
            if thyroid_yolo_model is None:
                return render_template('image_result.html',
                                       error='Thyroid YOLO Model is not loaded.')

            # Save temp image for YOLO
            import tempfile
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                tmp_path = tmp.name
                img.save(tmp_path)

            results = thyroid_yolo_model.predict(source=tmp_path, conf=0.25, save=False)
            os.unlink(tmp_path)  # cleanup

            result = results[0]
            detections = []
            for box in result.boxes:
                cls_id = int(box.cls[0])
                cls_name = result.names.get(cls_id, f'Class {cls_id}')
                conf = float(box.conf[0]) * 100
                coords = box.xyxy[0].tolist()
                detections.append({
                    'class': cls_name,
                    'confidence': round(conf, 1),
                    'bbox': [round(c, 1) for c in coords]
                })

            # Get annotated image
            annotated = result.plot()  # numpy BGR array
            from PIL import Image as _PILImg
            annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB
            annotated_pil = _PILImg.fromarray(annotated_rgb)
            buf2 = _io.BytesIO()
            annotated_pil.save(buf2, format='PNG')
            result_b64 = base64.b64encode(buf2.getvalue()).decode('utf-8')

            # --- Cross-validate: also run PCOS model ---
            cross_warning = None
            pcos_result = run_pcos_check(img)
            if pcos_result is not None:
                pcos_label, pcos_conf = pcos_result
                if len(detections) == 0 and pcos_label == 'PCOS' and pcos_conf >= 65:
                    cross_warning = (
                        f"🔄 Cross-Validation Alert: No thyroid nodules were detected, "
                        f"but our PCOS model classified this image as PCOS with {pcos_conf}% confidence. "
                        f"This may be a PCOS/ovarian ultrasound rather than a thyroid ultrasound. "
                        f"Please verify you uploaded the correct image type."
                    )
                    print(f"[CROSS-VAL] Thyroid upload flagged — PCOS model says {pcos_label} @ {pcos_conf}%")
                elif len(detections) == 0 and pcos_label == 'NORMAL' and pcos_conf >= 80:
                    cross_warning = (
                        f"ℹ️ Image Validation Note: No thyroid nodules were detected. "
                        f"The PCOS model also classifies this as a normal ultrasound ({pcos_conf}% confidence). "
                        f"This image may not contain thyroid-specific features. "
                        f"Please ensure you uploaded the correct image type."
                    )
                    print(f"[CROSS-VAL] Thyroid upload — PCOS model says NORMAL @ {pcos_conf}%, 0 thyroid detections")

            # --- Save to DB if logged in ---
            if current_user.is_authenticated:
                report = ImageReport(
                    user_id=current_user.id,
                    model_type='thyroid',
                    prediction=None,
                    confidence=None,
                    detections=json.dumps(detections),
                    original_image=original_b64,
                    result_image=result_b64
                )
                db.session.add(report)
                db.session.commit()
                report_id = report.id
            else:
                report_id = None

            recs = generate_image_recommendations('thyroid', detection_count=len(detections))
            return render_template('image_result.html',
                                   model_type='thyroid',
                                   detections=detections,
                                   detection_count=len(detections),
                                   original_image=original_b64,
                                   result_image=result_b64,
                                   cross_warning=cross_warning,
                                   recommendations=recs,
                                   report_id=report_id)
        else:
            return render_template('image_result.html',
                                   error=f'Unknown model type: {model_type}')

    except Exception as e:
        print(f'[ERROR] Image prediction failed: {e}')
        traceback.print_exc()
        return render_template('image_result.html',
                               error=f'Prediction failed: {str(e)}')

@app.route('/start-assessment')
def index():
    return render_template('index.html')

@app.route('/bmi_calculator')
def bmi_calculator():
    return render_template('bmi_calculator.html')

@app.route('/lifestyle', methods=['POST'])
def lifestyle():
    return render_template('lifestyle.html',
                           age=request.form.get('age'),
                           bmi=request.form.get('bmi'),
                           cycle=request.form.get('cycle'),
                           flow=request.form.get('flow'))

@app.route('/lab_reports', methods=['POST'])
def lab_reports():
    return render_template('lab_reports.html', data=request.form)

@app.route('/health_fitness', methods=['POST'])
def health_fitness():
    return render_template('health_fitness.html', data=request.form)

from flask import send_file
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
import io

# =====================================================
#  Download PDF Report Route
# =====================================================
@app.route("/download_report", methods=["POST"])
def download_report():
    data = request.get_json()
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>Personalized Health Risk Report</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    for cond in data["conditions"]:
        story.append(Paragraph(f"⚕️ <b>{cond['name']}</b>", styles["Heading2"]))
        story.append(Paragraph(f"Risk: {cond['risk']}%", styles["Normal"]))
        story.append(Paragraph(f"Status: {cond['status']}", styles["Normal"]))
        story.append(Spacer(1, 8))

        story.append(Paragraph("<b>Key Influencing Factors:</b>", styles["Heading3"]))
        for f in cond["factors"]:
            story.append(Paragraph(f"• {f}", styles["Normal"]))
        story.append(Spacer(1, 8))

        story.append(Paragraph("<b>Recommendations:</b>", styles["Heading3"]))
        for r in cond["recommendations"]:
            story.append(Paragraph(f"- {r}", styles["Normal"]))
        story.append(Spacer(1, 12))

        # If risk status is High, append the specialized Diet & Exercise Plan based on triggers
        if cond.get('status') == 'High' and cond.get('factors') and len(cond.get('factors')) > 0:
            from recommendations import get_trigger_based_plan
            plan = get_trigger_based_plan(cond['name'], cond['factors'])
            
            story.append(Paragraph("<b>🥗 Tailored Diet Plan (Trigger-Based):</b>", styles["Heading3"]))
            for item in plan['diet']:
                story.append(Paragraph(f"• {item}", styles["Normal"]))
            story.append(Spacer(1, 8))
                
            story.append(Paragraph("<b>🏃‍♀️ Tailored Exercise Plan (Trigger-Based):</b>", styles["Heading3"]))
            for item in plan['exercise']:
                story.append(Paragraph(f"• {item}", styles["Normal"]))
            story.append(Spacer(1, 8))
                
            story.append(Paragraph("<b>🚫 Guidelines of What to Avoid:</b>", styles["Heading3"]))
            for item in plan['avoid']:
                story.append(Paragraph(f"• {item}", styles["Normal"]))
            story.append(Spacer(1, 12))

    story.append(Paragraph("<i>Made with 💖 for Women's Health Awareness</i>", styles["Italic"]))
    doc.build(story)

    buffer.seek(0)
    return send_file(buffer, as_attachment=True, download_name="Health_Report.pdf", mimetype="application/pdf")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        form = request.form.to_dict(flat=False)
        print("\n================= [DEBUG START] =================")
        print("[RAW FORM DATA RECEIVED]:")
        for k, v in form.items():
            print(f"{k:25s}: {v}")

        # ---------- Safe data extraction ----------
        def safe_float(field, default=0):
            try:
                return float(form.get(field, [default])[0])
            except (ValueError, TypeError):
                return float(default)

        def safe_str(field, default=''):
            return form.get(field, [default])[0]

        # ---------- Input values ----------
        age          = safe_float('age', 0)
        bmi          = safe_float('bmi', 0)
        cycle        = safe_str('cycle', 'Regular')
        flow         = safe_str('flow', 'Normal')
        exercise     = safe_str('exercise_frequency', 'Never')
        diet         = safe_str('diet_quality', 'Fair')
        stress       = safe_str('stress_level', 'Moderate')
        sleep_hours  = safe_float('sleep_hours', 7)
        water_intake = safe_float('water_intake', 2)

        # ---------- Collect all checked symptom/history values ----------
        checked_values = set()
        for key in ['symptoms', 'thyroid', 'menopause', 'infertility', 'family_history']:
            if key in form:
                for v in form[key]:
                    checked_values.add(v.lower().replace(" ", "_"))
        print(f"\n[Checked Values Found]: {checked_values}")

        # ---------- Helper: is symptom checked? ----------
        def is_checked(col_title_case):
            # Normalise: 'Irregular_or_absent_periods' -> 'irregular_or_absent_periods'
            return 1.0 if col_title_case.lower() in checked_values else 0.0

        # ---------- Family history helper ----------
        def fh_checked(token):
            # token e.g. 'pcos', 'thyroid'
            return 1.0 if any(token in v for v in checked_values) else 0.0

        # ---------- Lab values ----------
        lab_map = {
            'Hemoglobin': safe_float('hemoglobin', 0),
            'Ferritin': safe_float('ferritin', 0),
            'Serum_Iron': safe_float('serum_iron', 0),
            'Vitamin_B12': safe_float('vitamin_b12', 0),
            'TSH': safe_float('tsh', 0),
            'T3': safe_float('t3', 0),
            'T4': safe_float('t4', 0),
            'Testosterone': safe_float('testosterone', 0),
            'LH': safe_float('lh', 0),
            'FSH': safe_float('fsh', 0),
            'Prolactin': safe_float('prolactin', 0),
            'Fasting_Glucose': safe_float('fasting_glucose', 0),
            'HbA1c': safe_float('hba1c', 0),
            'Vitamin_D': safe_float('vitamin_d', 0),
            'Total_Cholesterol': safe_float('total_cholesterol', 0),
        }

        # ---------- Build preprocessor-compatible DataFrame ----------
        row = {
            # Numerical vitals
            'Age': age,
            'BMI': bmi,
            'Sleep_Hours': sleep_hours,
            'Water_Intake': water_intake,
            # Lab values
            **lab_map,
            # Symptom flags
            'Irregular_or_absent_periods': is_checked('irregular_or_absent_periods'),
            'Excessive_hair_growth': is_checked('excessive_hair_growth'),
            'Weight_gain': is_checked('weight_gain'),
            'Acne': is_checked('acne'),
            'Hair_loss_thinning': is_checked('hair_loss_thinning'),
            'Dark_patches_skin': is_checked('dark_patches_skin'),
            'Difficulty_getting_pregnant': is_checked('difficulty_getting_pregnant'),
            'Unexplained_weight_changes': is_checked('unexplained_weight_changes'),
            'Extreme_fatigue': is_checked('extreme_fatigue'),
            'Cold_or_heat_sensitivity': is_checked('cold_or_heat_sensitivity'),
            'Dry_skin_or_sweating': is_checked('dry_skin_or_sweating'),
            'Heart_palpitations': is_checked('heart_palpitations'),
            'Anxiety_depression': is_checked('anxiety_depression'),
            'Constipation_or_frequent_bowel': is_checked('constipation_or_frequent_bowel'),
            'Memory_issues': is_checked('memory_issues'),
            'Pale_skin': is_checked('pale_skin'),
            'Shortness_of_breath': is_checked('shortness_of_breath'),
            'Cold_hands_feet': is_checked('cold_hands_feet'),
            'Brittle_nails': is_checked('brittle_nails'),
            'Unusual_cravings': is_checked('unusual_cravings'),
            'Restless_leg_syndrome': is_checked('restless_leg_syndrome'),
            'Heavy_menstrual_periods': is_checked('heavy_menstrual_periods'),
            'Hot_flashes': is_checked('hot_flashes'),
            'Vaginal_dryness': is_checked('vaginal_dryness'),
            'Joint_pain': is_checked('joint_pain'),
            'Reduced_fertility': is_checked('reduced_fertility'),
            'Bone_loss': is_checked('bone_loss'),
            'Mood_swings': is_checked('mood_swings'),
            'Sleep_problems': is_checked('sleep_problems'),
            'Decreased_libido': is_checked('decreased_libido'),
            'Breast_tenderness': is_checked('breast_tenderness'),
            'Pelvic_pain': is_checked('pelvic_pain'),
            # Family history
            'FH_PCOS': fh_checked('pcos'),
            'FH_Thyroid': fh_checked('thyroid'),
            'FH_Diabetes': fh_checked('diabetes'),
            'FH_Infertility': fh_checked('infertility'),
            'FH_Anemia': fh_checked('anemia'),
            'FH_Early_Menopause': fh_checked('early_menopause'),
            # Categorical
            'Cycle_Regularity': cycle,
            'Menstrual_Flow': flow,
            'Exercise_Frequency': exercise,
            'Diet_Quality': diet,
            'Stress_Level': stress,
        }

        df_input = pd.DataFrame([row])
        print("\n[INPUT DATAFRAME SHAPE]:", df_input.shape)
        print(df_input.to_string())

        # ---------- Model Predictions ----------
        # Build a lookup dict using the exact Title_Case column names the preprocessor expects
        # (needed for the SHAP zero-filtering logic)
        row_title = {col: row.get(col, row.get(col.upper(), 0)) for col in NUMERIC_COLS}

        results = {}
        for key, model in models.items():
            if model is None:
                results[key] = {"risk": None, "factors": ["Model not loaded"]}
                continue

            prep = preprocessors.get(key)
            try:
                if prep is not None:
                    X = prep.transform(df_input)
                else:
                    cols = model_columns.get(key) or []
                    base = {c: 0.0 for c in cols}
                    base.update({c.lower(): v for c, v in row.items()})
                    X = pd.DataFrame([base])[cols].values

                risk_score = model.predict_proba(X)[0][1] * 100
                risk_score = round(float(risk_score), 2)
                factors = explain_with_shap(model, X, row_title)
                results[key] = {"risk": risk_score, "factors": factors}
                print(f"[PREDICT] {key}: {risk_score}%")
            except Exception as e:
                print(f"[ERROR] {key} prediction failed: {e}")
                traceback.print_exc()
                results[key] = {"risk": None, "factors": ["Unable to calculate key factors"]}

        # ---------- Risk level ----------
        def get_level(score):
            if score is None:
                return ("Unknown", "No data available.")
            s = float(score)
            if s < 30:
                return ("Low", "Currently low risk. Maintain healthy lifestyle habits.")
            elif s < 60:
                return ("Moderate", "You have a moderate risk. Keep monitoring your health.")
            else:
                return ("High", "High risk detected. Consult a healthcare professional.")

        # ---------- Final result ----------
        final = {}
        for name, val in results.items():
            level, desc = get_level(val["risk"])
            factors = val["factors"]
            # Generate personalized clinical advice using SHAP factors
            recs = generate_recommendations(name.upper(), level, factors)
            
            final[name.upper()] = {
                "score": val["risk"],
                "level": level,
                "desc": desc,
                "factors": factors,
                "factors_sentence": format_factors_readably(factors),
                "recommendations": recs
            }

        print("\n[FINAL DEBUG SUMMARY]:")
        for name, data in final.items():
            print(f"{name}: {data['score']}% ({data['level']}) — {data['factors_sentence']}")
        print("==========================================================\n")
        
        # --- Save to DB if logged in ---
        if current_user.is_authenticated:
            try:
                report = Report(user_id=current_user.id)
                report.input_data = json.dumps(row)
                # Map results
                if 'PCOS' in final:
                    report.pcos_score = final['PCOS']['score']
                    report.pcos_level = final['PCOS']['level']
                    report.pcos_factors = json.dumps(final['PCOS']['factors'])
                    report.pcos_recommendations = json.dumps(final['PCOS']['recommendations'])
                if 'THYROID' in final:
                    report.thyroid_score = final['THYROID']['score']
                    report.thyroid_level = final['THYROID']['level']
                    report.thyroid_factors = json.dumps(final['THYROID']['factors'])
                    report.thyroid_recommendations = json.dumps(final['THYROID']['recommendations'])
                if 'INFERTILITY' in final:
                    report.infertility_score = final['INFERTILITY']['score']
                    report.infertility_level = final['INFERTILITY']['level']
                    report.infertility_factors = json.dumps(final['INFERTILITY']['factors'])
                    report.infertility_recommendations = json.dumps(final['INFERTILITY']['recommendations'])
                if 'MENOPAUSE' in final:
                    report.menopause_score = final['MENOPAUSE']['score']
                    report.menopause_level = final['MENOPAUSE']['level']
                    report.menopause_factors = json.dumps(final['MENOPAUSE']['factors'])
                    report.menopause_recommendations = json.dumps(final['MENOPAUSE']['recommendations'])
                
                db.session.add(report)
                db.session.commit()
                print("[DB] Report saved successfully.")
            except Exception as e:
                print(f"[ERROR] Failed to save report to DB: {e}")
                db.session.rollback()

        return render_template("result.html", results=final)

    except Exception as e:
        print("[ERROR] in /predict:", e)
        traceback.print_exc()
        return Response(f"<h1>Error</h1><pre>{str(e)}</pre>", status=500, mimetype='text/html')


if __name__ == '__main__':
    app.run(debug=True)
