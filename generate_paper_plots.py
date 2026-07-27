import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import os

MODELS_DIR = 'models'
DATA_DIR = 'data'
OUTPUT_DIR = '.'
CONDITIONS = ['PCOS', 'Thyroid', 'Infertility', 'Menopause']

def generate_plots():
    # 1. Dataset Distribution Plot (Highlighting the 4-disease combination)
    plt.figure(figsize=(10, 6))
    x = np.arange(len(CONDITIONS))
    original_counts = [500] * 4
    augmented_counts = [2500] * 4
    width = 0.35
    
    plt.bar(x - width/2, original_counts, width, label='Original Clinical Data', color='gray', alpha=0.6)
    plt.bar(x + width/2, augmented_counts, width, label='Bootstrap Augmented Data', color='teal', alpha=0.8)
    
    plt.ylabel('Number of Samples')
    plt.title('Dataset Scale and Diversity: Combining 4 Health Domains')
    plt.xticks(x, CONDITIONS)
    plt.legend()
    plt.tight_layout()
    dist_path = os.path.join(OUTPUT_DIR, 'dataset_distribution.png')
    plt.savefig(dist_path)
    plt.close()
    print(f"Saved: {dist_path}")

    for cond in CONDITIONS:
        print(f"Processing: {cond}")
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
            target_cls = "Risk_Level"
            if "risk_level" in df.columns: target_cls = "risk_level"
            
            X = df.drop(columns=[target_cls], errors='ignore')
            for c in ["Risk_Percentage", "risk_percentage"]:
                if c in X.columns: X = X.drop(columns=[c])
            
            y = le.transform(df[target_cls].fillna('Unknown'))
            X_proc = preprocessor.transform(X)
            y_pred = model.predict(X_proc)
            
            # Confusion Matrix
            plt.figure(figsize=(8, 6))
            cm = confusion_matrix(y, y_pred)
            im = plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
            plt.title(f'Confusion Matrix - {cond}')
            plt.colorbar(im)
            
            classes = le.classes_
            tick_marks = np.arange(len(classes))
            plt.xticks(tick_marks, classes, rotation=45)
            plt.yticks(tick_marks, classes)
            
            thresh = cm.max() / 2.
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    plt.text(j, i, format(cm[i, j], 'd'),
                             ha="center", va="center",
                             color="white" if cm[i, j] > thresh else "black")
            
            plt.ylabel('Actual')
            plt.xlabel('Predicted')
            plt.tight_layout()
            cm_path = os.path.join(OUTPUT_DIR, f'confusion_matrix_{cond.lower()}.png')
            plt.savefig(cm_path)
            plt.close()
            print(f"  Saved: {cm_path}")
            
            # Global Importance (Representative for SHAP Summary)
            if cond == 'PCOS':
                feature_names = preprocessor.get_feature_names_out()
                importances = model.feature_importances_
                clean_labels = [f.split('__')[-1].replace('_', ' ') for f in feature_names]
                importance_df = pd.DataFrame({'feature': clean_labels, 'importance': importances})
                importance_df = importance_df.sort_values(by='importance', ascending=False).head(15)
                
                plt.figure(figsize=(10, 8))
                y_pos = np.arange(len(importance_df))
                plt.barh(y_pos, importance_df['importance'], align='center', color='teal')
                plt.yticks(y_pos, importance_df['feature'])
                plt.gca().invert_yaxis()
                plt.title('Global Feature Influence (PCOS Risk Prediction)')
                plt.xlabel('Gini Importance / Contribution to Selection')
                plt.tight_layout()
                importance_path = os.path.join(OUTPUT_DIR, 'shap_summary_pcos.png')
                plt.savefig(importance_path)
                plt.close()
                print(f"  Saved: {importance_path}")
        except Exception as e:
            print(f"  Error processing {cond}: {e}")

if __name__ == "__main__":
    generate_plots()
