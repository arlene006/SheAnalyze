import os
import joblib
import torch
import torch.nn as nn
from torchvision import models as tv_models
from torchvision import transforms
from ultralytics import YOLO

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models')
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PCOS_IMG_SIZE = 224
PCOS_CLASSES = ['normal', 'pcos']

# Scikit-learn tabular files lookup
MODEL_FILES = {
    'pcos': ('PCOS_GB_Bootstrap.pkl', 'PCOS_model_columns.pkl'),
    'thyroid': ('Thyroid_GB_Bootstrap.pkl', 'Thyroid_model_columns.pkl'),
    'infertility': ('Infertility_GB_Bootstrap.pkl', 'Infertility_model_columns.pkl'),
    'menopause': ('Menopause_GB_Bootstrap.pkl', 'Menopause_model_columns.pkl')
}

tab_models = {}
tab_preprocessors = {}
tab_columns = {}
pcos_image_model = None
thyroid_yolo_model = None

def _patch_preprocessor_imputers(prep):
    """Patch SimpleImputer objects for compatibility between sklearn 1.7 and 1.8+."""
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    import numpy as np

    def _patch_imputer(imp):
        if isinstance(imp, SimpleImputer) and not hasattr(imp, '_fill_dtype'):
            if hasattr(imp, 'statistics_') and imp.statistics_ is not None:
                imp._fill_dtype = np.asarray(imp.statistics_).dtype
            else:
                imp._fill_dtype = np.float64
            print(f"  [PATCH] Added _fill_dtype={imp._fill_dtype} to SimpleImputer")

    def _walk(obj):
        if isinstance(obj, SimpleImputer):
            _patch_imputer(obj)
        elif isinstance(obj, Pipeline):
            for _, step in obj.steps:
                _walk(step)
        elif isinstance(obj, ColumnTransformer):
            for _, trans, _ in obj.transformers_:
                _walk(trans)
            if hasattr(obj, 'remainder') and hasattr(obj, '_remainder'):
                _walk(obj._remainder[1] if isinstance(obj._remainder, tuple) else obj._remainder)

    if prep is not None:
        _walk(prep)

def load_all_models():
    global pcos_image_model, thyroid_yolo_model
    
    # 1. Load Tabular Models
    for key, (model_fn, cols_fn) in MODEL_FILES.items():
        model_path = os.path.join(MODELS_DIR, model_fn)
        cols_path = os.path.join(MODELS_DIR, cols_fn)
        try:
            loaded = joblib.load(model_path)
            if isinstance(loaded, dict):
                tab_models[key] = loaded.get("model")
                tab_preprocessors[key] = loaded.get("preprocessor")
            else:
                tab_models[key] = loaded
                tab_preprocessors[key] = None
            _patch_preprocessor_imputers(tab_preprocessors[key])
            print(f"[LOADED] Tabular {key.upper()} model OK")
        except Exception as e:
            print(f"[LOAD ERROR] Tabular {key}: {e}")
            tab_models[key] = None
            tab_preprocessors[key] = None

        try:
            tab_columns[key] = joblib.load(cols_path)
            print(f"[LOADED] {key.upper()} columns OK")
        except Exception as e:
            print(f"[COLUMNS WARNING] {key} columns: {e}")
            tab_columns[key] = None

    # 2. Load PCOS Image Model (EfficientNet-B0)
    try:
        pcos_ckpt_path = os.path.join(MODELS_DIR, 'PCOS_image_model.pth')
        if os.path.exists(pcos_ckpt_path):
            pcos_ckpt = torch.load(pcos_ckpt_path, map_location=DEVICE, weights_only=False)
            num_classes = pcos_ckpt.get('num_classes', 2)
            pcos_image_model = tv_models.efficientnet_b0(weights=None)
            pcos_image_model.classifier[1] = nn.Linear(
                pcos_image_model.classifier[1].in_features, num_classes
            )
            pcos_image_model.load_state_dict(pcos_ckpt['model_state_dict'])
            pcos_image_model.to(DEVICE).eval()
            print("[LOADED] PCOS Image Model (EfficientNet-B0) OK")
        else:
            print(f"[LOAD ERROR] PCOS checkpoint not found: {pcos_ckpt_path}")
    except Exception as e:
        print(f"[LOAD ERROR] PCOS Image Model: {e}")
        pcos_image_model = None

    # 3. Load Thyroid YOLO Model
    try:
        thyroid_model_path = os.path.join(MODELS_DIR, 'Thyroid_yolo_model.pt')
        if os.path.exists(thyroid_model_path):
            thyroid_yolo_model = YOLO(thyroid_model_path)
            print("[LOADED] Thyroid YOLO Model OK")
        else:
            print(f"[LOAD ERROR] Thyroid YOLO model file not found: {thyroid_model_path}")
    except Exception as e:
        print(f"[LOAD ERROR] Thyroid YOLO Model: {e}")
        thyroid_yolo_model = None

# Preprocessing transforms
pcos_inference_tf = transforms.Compose([
    transforms.Resize((PCOS_IMG_SIZE, PCOS_IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
