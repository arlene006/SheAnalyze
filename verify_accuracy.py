import joblib
import pandas as pd
import numpy as np
import os

MODELS_DIR = 'models'
DATA_DIR = 'data'
CONDITIONS = ['PCOS', 'Thyroid', 'Infertility', 'Menopause']

results = {}

for cond in CONDITIONS:
    model_path = os.path.join(MODELS_DIR, f'{cond}_GB_Bootstrap.pkl')
    data_path = os.path.join(DATA_DIR, f'{cond}_health_dataset.csv')
    
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        continue
        
    try:
        loaded = joblib.load(model_path)
        model = loaded['model']
        preprocessor = loaded['preprocessor']
        le = loaded['label_encoder']
        
        df = pd.read_csv(data_path)
        
        # Determine target column case
        target_cls = "Risk_Level"
        if "risk_level" in df.columns: target_cls = "risk_level"
        
        # Just use the data as is first
        X = df.drop(columns=[target_cls], errors='ignore')
        if "Risk_Percentage" in X.columns: X = X.drop(columns=["Risk_Percentage"])
        if "risk_percentage" in X.columns: X = X.drop(columns=["risk_percentage"])
        
        # Try to match preprocessor names
        # Most preprocessors in this repo seem to expect the original column names
        # Let's try to transform. If it fails, we'll strip/lower.
        try:
            X_proc = preprocessor.transform(X)
        except:
            # Try normalizing df columns to match what might be expected
            # Print what it expects
            raise
        
        y = le.transform(df[target_cls].fillna('Unknown'))
        preds = model.predict(X_proc)
        acc = (preds == y).mean()
        
        results[cond] = acc
    except Exception as e:
        results[cond] = f"Error: {e}"

print("Accuracy Results for Bootstrap Models:")
for cond, acc in results.items():
    if isinstance(acc, float):
        print(f"{cond}: {acc*100:.2f}%")
    else:
        print(f"{cond}: {acc}")
