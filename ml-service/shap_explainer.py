import numpy as np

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

CAT_CATEGORIES = {
    'Cycle_Regularity':   ['Irregular', 'Regular'],
    'Menstrual_Flow':     ['Heavy', 'Light', 'Normal'],
    'Exercise_Frequency': ['1-2/week', '3-4/week', 'Daily', 'Rarely'],
    'Diet_Quality':       ['Excellent', 'Fair', 'Good', 'Poor'],
    'Stress_Level':       ['High', 'Low', 'Moderate'],
}

PROCESSED_FEATURE_NAMES = list(NUMERIC_COLS)
for cat_col, cats in CAT_CATEGORIES.items():
    for c in cats:
        PROCESSED_FEATURE_NAMES.append(f"{cat_col}={c}")

OPTIONAL_LAB_COLS = {
    'Hemoglobin', 'Ferritin', 'Serum_Iron', 'Vitamin_B12', 'TSH', 'T3', 'T4',
    'Testosterone', 'LH', 'FSH', 'Prolactin', 'Fasting_Glucose', 'HbA1c',
    'Vitamin_D', 'Total_Cholesterol'
}

def explain_with_shap(model, X_processed, row_dict):
    """
    Use SHAP Explainer on preprocessed input dataframe/array.
    Returns top-3 factor lists, bypassing unconfigured labs.
    """
    try:
        import shap as _shap
        explainer = _shap.Explainer(model)
        shap_result = explainer(X_processed)

        if hasattr(shap_result, "values"):
            vals = shap_result.values[0]
            if len(vals.shape) > 1:
                sv = np.abs(vals[:, 1])
            else:
                sv = np.abs(vals)
        else:
            shap_values = explainer.shap_values(X_processed)
            if isinstance(shap_values, list):
                sv = np.abs(shap_values[1][0]) if len(shap_values) > 1 else np.abs(shap_values[0][0])
            else:
                sv = np.abs(shap_values[0])

        sv = np.array(sv).flatten()
        pairs = []
        for idx, val in enumerate(sv):
            if idx >= len(PROCESSED_FEATURE_NAMES):
                break
            raw_name = PROCESSED_FEATURE_NAMES[idx]
            base_col = raw_name.split('=')[0]
            
            # Skip optional lab fields left at 0
            if base_col in OPTIONAL_LAB_COLS and row_dict.get(base_col, 0) == 0:
                continue
            
            label = base_col.replace('_', ' ')
            pairs.append((label, val))

        pairs.sort(key=lambda x: x[1], reverse=True)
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
        print(f"[WARN] SHAP Explainer failed: {e}")
        return explain_with_feature_importance(model, row_dict)

def explain_with_feature_importance(model, row_dict):
    """Fallback to global tree feature_importances_ if shap raises exception."""
    try:
        if not hasattr(model, "feature_importances_"):
            return ["Unable to calculate key factors"]
        imp = model.feature_importances_
        pairs = []
        for idx, val in enumerate(imp):
            if idx >= len(PROCESSED_FEATURE_NAMES):
                break
            raw_name = PROCESSED_FEATURE_NAMES[idx]
            base_col = raw_name.split('=')[0]
            if base_col in OPTIONAL_LAB_COLS and row_dict.get(base_col, 0) == 0:
                continue
            label = base_col.replace('_', ' ')
            pairs.append((label, val))

        pairs.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        top = []
        for label, imp_val in pairs:
            if label not in seen:
                seen.add(label)
                top.append(f"{label} ({imp_val:.3f})")
            if len(top) == 3:
                break
        return top if top else ["Unable to calculate key factors"]
    except Exception as e:
        print(f"[WARN] feature_importances_ fallback failed: {e}")
        return ["Unable to calculate key factors"]
