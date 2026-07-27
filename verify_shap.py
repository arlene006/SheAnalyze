import joblib
import numpy as np
import pandas as pd
import shap
import os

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

def explain_with_shap(model, X_processed, feature_names):
    try:
        # KernelExplainer is model-agnostic and more reliable for standalone tests
        # We use a small subset of data for the background (here just the input itself for simplicity in test)
        explainer = shap.KernelExplainer(model.predict_proba, X_processed)
        shap_values = explainer.shap_values(X_processed)

        # Handle binary classification output (list of arrays)
        if isinstance(shap_values, list):
            sv = np.abs(shap_values[1][0])
        else:
            sv = np.abs(shap_values[0])

        sv = np.array(sv).flatten()

        pairs = []
        for idx, importance in enumerate(sv):
            if idx >= len(feature_names):
                break
            raw_name = feature_names[idx]
            base_col = raw_name.split('=')[0]
            label = base_col.replace('_', ' ')
            pairs.append((label, importance))

        pairs.sort(key=lambda x: x[1], reverse=True)
        seen = set()
        top = []
        for label, imp in pairs:
            if label not in seen:
                seen.add(label)
                top.append(f"{label} ({imp:.4f})")
            if len(top) == 3:
                break

        return top
    except Exception as e:
        return [f"SHAP Error: {e}"]

def main():
    MODELS_DIR = 'models'
    model_path = os.path.join(MODELS_DIR, 'PCOS_GB_Bootstrap.pkl')
    
    print(f"Loading model: {model_path}")
    loaded = joblib.load(model_path)
    model = loaded['model']
    preprocessor = loaded['preprocessor']
    
    feature_names = preprocessor.get_feature_names_out()
    print(f"Number of processed features: {len(feature_names)}")

    # Create dummy data with correct Title_Case keys
    dummy_data = {col: 0.0 for col in NUMERIC_COLS}
    for col in CATEGORICAL_COLS:
        # Just pick a random valid value if needed, but 0.0 or '' might work depending on preprocessor
        # Actually preprocessor expects the original categorical values
        if col == 'Cycle_Regularity': dummy_data[col] = 'Regular'
        elif col == 'Menstrual_Flow': dummy_data[col] = 'Normal'
        elif col == 'Exercise_Frequency': dummy_data[col] = 'Daily'
        elif col == 'Diet_Quality': dummy_data[col] = 'Good'
        elif col == 'Stress_Level': dummy_data[col] = 'Low'

    # Set some interesting values
    dummy_data['Age'] = 25
    dummy_data['BMI'] = 28.5
    dummy_data['Testosterone'] = 1.2
    dummy_data['Irregular_or_absent_periods'] = 1.0
    
    df_input = pd.DataFrame([dummy_data])
    X = preprocessor.transform(df_input)
    
    print("\nRunning SHAP explanation...")
    factors = explain_with_shap(model, X, feature_names)
    
    print("\n[SUCCESS] SHAP top factors identified:")
    for f in factors:
        print(f" - {f}")

if __name__ == "__main__":
    main()
