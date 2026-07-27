import joblib
import numpy as np
import pandas as pd

MODELS_DIR = 'models'
MODEL_FILES = {
    'pcos': ('PCOS_GB_Bootstrap.pkl', 'PCOS_model_columns.pkl'),
    'thyroid': ('Thyroid_GB_Bootstrap.pkl', 'Thyroid_model_columns.pkl'),
    'infertility': ('Infertility_GB_Bootstrap.pkl', 'Infertility_model_columns.pkl'),
    'menopause': ('Menopause_GB_Bootstrap.pkl', 'Menopause_model_columns.pkl')
}

for key, (model_fn, cols_fn) in MODEL_FILES.items():
    print(f"\n{'='*50}")
    print(f"KEY: {key}")
    try:
        loaded = joblib.load(f'{MODELS_DIR}/{model_fn}')
        if isinstance(loaded, dict):
            print(f"  Loaded dict. Keys: {list(loaded.keys())}")
            model = loaded.get('model')
            print(f"  Model type: {type(model)}")
            if hasattr(model, 'n_features_in_'):
                print(f"  n_features_in_: {model.n_features_in_}")
            if hasattr(model, 'feature_names_in_'):
                print(f"  feature_names_in_: {model.feature_names_in_}")
            else:
                print(f"  feature_names_in_: NOT PRESENT (was trained on arrays, not DataFrames)")
        else:
            print(f"  Loaded direct object: {type(loaded)}")
            if hasattr(loaded, 'n_features_in_'):
                print(f"  n_features_in_: {loaded.n_features_in_}")
            if hasattr(loaded, 'feature_names_in_'):
                print(f"  feature_names_in_: {loaded.feature_names_in_}")
            else:
                print(f"  feature_names_in_: NOT PRESENT")
    except Exception as e:
        print(f"  ERROR loading model: {e}")

    try:
        cols = joblib.load(f'{MODELS_DIR}/{cols_fn}')
        print(f"  Column file type: {type(cols)}")
        print(f"  Columns ({len(cols)}): {cols[:5]}...")
    except Exception as e:
        print(f"  ERROR loading columns: {e}")
