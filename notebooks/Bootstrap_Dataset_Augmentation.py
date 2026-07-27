"""
Bootstrap Dataset Augmentation for WomenCareAI
================================================
This script applies statistical bootstrapping to increase dataset size
from ~500 rows to ~2500 rows per condition for improved model accuracy.

Bootstrapping strategy:
  1. Stratified resampling with replacement (keeps class distribution intact)
  2. Gaussian noise injection on numerical columns (prevents perfect duplicates)
  3. Preserves missing value patterns (NaN structure respected)
  4. Retrain Gradient Boosting models and save as improved .pkl files

Conditions: PCOS, Menopause, Thyroid, Infertility
"""

import pandas as pd
import numpy as np
import pickle
import os
import warnings
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
DATA_DIR   = r"e:\WomensHealthApp\data"
MODEL_DIR  = r"e:\WomensHealthApp\models"
OUTPUT_DIR = r"e:\WomensHealthApp\data"   # augmented CSVs go here

TARGET_ROWS = 2500        # how many rows we want after augmentation
NOISE_STD   = 0.02        # Gaussian noise std dev as fraction of column std
RANDOM_SEED = 42

CONDITIONS = ["PCOS", "Menopause", "Thyroid", "Infertility"]

# ─────────────────────────────────────────────────────────────────────────────
# COLUMN METADATA  (categorical columns that must NOT receive noise)
# ─────────────────────────────────────────────────────────────────────────────
CATEGORICAL_COLS = [
    "Cycle_Regularity", "Menstrual_Flow",
    "Exercise_Frequency", "Diet_Quality",
    "Stress_Level", "Risk_Level"
]

BINARY_COLS = [
    "Irregular_or_absent_periods", "Excessive_hair_growth", "Weight_gain",
    "Acne", "Hair_loss_thinning", "Dark_patches_skin", "Difficulty_getting_pregnant",
    "Unexplained_weight_changes", "Extreme_fatigue", "Cold_or_heat_sensitivity",
    "Dry_skin_or_sweating", "Heart_palpitations", "Anxiety_depression",
    "Constipation_or_frequent_bowel", "Memory_issues", "Pale_skin",
    "Shortness_of_breath", "Cold_hands_feet", "Brittle_nails", "Unusual_cravings",
    "Restless_leg_syndrome", "Heavy_menstrual_periods", "Hot_flashes",
    "Vaginal_dryness", "Joint_pain", "Reduced_fertility", "Bone_loss",
    "Mood_swings", "Sleep_problems", "Decreased_libido", "Breast_tenderness",
    "Pelvic_pain", "FH_PCOS", "FH_Thyroid", "FH_Diabetes", "FH_Infertility",
    "FH_Anemia", "FH_Early_Menopause"
]

# ─────────────────────────────────────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

def identify_column_types(df):
    """Identify numerical vs categorical columns dynamically."""
    num_cols  = []
    cat_cols  = []
    bool_cols = []
    for col in df.columns:
        if col in BINARY_COLS:
            bool_cols.append(col)
        elif col in CATEGORICAL_COLS:
            cat_cols.append(col)
        elif df[col].dtype in [np.float64, np.float32, np.int64, np.int32]:
            num_cols.append(col)
        else:
            cat_cols.append(col)
    return num_cols, cat_cols, bool_cols


def bootstrap_resample(df, target_rows, noise_std=0.02, random_state=42,
                       stratify_col="Risk_Level"):
    """
    Stratified bootstrap: resample each class proportionally, then
    add Gaussian noise to numerical columns to avoid exact duplicates.
    Missing values (NaN) in numerical columns are kept as NaN (no noise added).
    """
    rng = np.random.RandomState(random_state)
    num_cols, cat_cols, bool_cols = identify_column_types(df)

    # How many new rows we need
    n_original = len(df)
    n_extra    = max(0, target_rows - n_original)

    if n_extra == 0:
        print(f"  ✓ Dataset already has {n_original} rows – no augmentation needed.")
        return df.copy()

    # ── Stratified bootstrap ──────────────────────────────────────────────────
    augmented_parts = [df.copy()]   # start with original data

    if stratify_col in df.columns:
        class_counts = df[stratify_col].value_counts(normalize=True)
        sampled_list = []
        for cls, prop in class_counts.items():
            n_cls      = max(1, int(round(n_extra * prop)))
            cls_df     = df[df[stratify_col] == cls]
            n_to_sample = min(n_cls + 50, n_cls * 5)   # over-sample then trim
            sampled     = cls_df.sample(
                n=n_to_sample, replace=True, random_state=rng.randint(0, 10000)
            )
            sampled_list.append(sampled)
        extra_df = pd.concat(sampled_list, ignore_index=True)
        # Trim to exactly n_extra rows
        extra_df = extra_df.sample(n=n_extra, replace=False,
                                   random_state=random_state).reset_index(drop=True)
    else:
        extra_df = df.sample(n=n_extra, replace=True,
                             random_state=random_state).reset_index(drop=True)

    # ── Gaussian noise on numerical columns ───────────────────────────────────
    for col in num_cols:
        col_std     = df[col].std(skipna=True)
        noise_scale = noise_std * col_std if col_std > 0 else 0
        if noise_scale > 0:
            # Only add noise where the value is NOT NaN
            mask   = extra_df[col].notna()
            noise  = rng.normal(0, noise_scale, mask.sum())
            extra_df.loc[mask, col] = extra_df.loc[mask, col] + noise

            # Clip to original data range to prevent unrealistic extremes
            col_min = df[col].min(skipna=True)
            col_max = df[col].max(skipna=True)
            extra_df[col] = extra_df[col].clip(col_min, col_max)

    # ── Round binary columns back to 0/1 ─────────────────────────────────────
    for col in bool_cols:
        if col in extra_df.columns:
            extra_df[col] = extra_df[col].round().clip(0, 1)

    # ── Combine original + augmented ─────────────────────────────────────────
    augmented_parts.append(extra_df)
    result = pd.concat(augmented_parts, ignore_index=True)
    result = result.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return result


def build_preprocessor(df, feature_cols):
    """Build a ColumnTransformer for preprocessing features."""
    num_cols, cat_cols, bool_cols = identify_column_types(df[feature_cols])
    # bool cols treated as numeric
    true_num_cols = num_cols + bool_cols
    true_cat_cols = [c for c in cat_cols if c in feature_cols]
    true_num_cols = [c for c in true_num_cols if c in feature_cols]

    transformers = []
    if true_num_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler",  StandardScaler())
            ]),
            true_num_cols
        ))
    if true_cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe",     OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]),
            true_cat_cols
        ))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor


def train_and_evaluate(condition, df_aug, df_original):
    """
    Train Gradient Boosting models (classifier for Risk_Level,
    regressor for Risk_Percentage) on augmented data and report metrics.
    """
    print(f"\n{'─'*60}")
    print(f"  Training models for: {condition}")
    print(f"  Original rows: {len(df_original):,}  │  Augmented rows: {len(df_aug):,}")
    print(f"{'─'*60}")

    # Feature columns (exclude targets)
    target_cls  = "Risk_Level"
    target_reg  = "Risk_Percentage"
    drop_cols   = [target_cls, target_reg]
    feature_cols = [c for c in df_aug.columns if c not in drop_cols]

    # ── Classifier (Risk_Level) ───────────────────────────────────────────────
    if target_cls in df_aug.columns:
        le     = LabelEncoder()
        y_cls  = le.fit_transform(df_aug[target_cls].fillna("Unknown"))
        X      = df_aug[feature_cols]

        preprocessor = build_preprocessor(df_aug, feature_cols)
        X_proc = preprocessor.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_proc, y_cls, test_size=0.2, random_state=RANDOM_SEED, stratify=y_cls
        )

        clf = GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED,
            min_samples_split=5
        )
        clf.fit(X_train, y_train)

        y_pred   = clf.predict(X_test)
        acc      = accuracy_score(y_test, y_pred)
        cv_score = cross_val_score(clf, X_proc, y_cls, cv=5, scoring="accuracy").mean()

        print(f"\n  [Risk_Level Classifier]")
        print(f"  Test Accuracy : {acc*100:.2f}%")
        print(f"  CV Accuracy   : {cv_score*100:.2f}%")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred,
                                    target_names=le.classes_,
                                    zero_division=0))

        # Save model
        model_path = os.path.join(MODEL_DIR, f"{condition}_GB_Bootstrap.pkl")
        with open(model_path, "wb") as f:
            pickle.dump({"model": clf, "preprocessor": preprocessor, "label_encoder": le}, f)
        print(f"  ✓ Saved classifier → {os.path.basename(model_path)}")

    # ── Regressor (Risk_Percentage) ───────────────────────────────────────────
    if target_reg in df_aug.columns and df_aug[target_reg].notna().sum() > 10:
        y_reg   = df_aug[target_reg].fillna(df_aug[target_reg].median())
        X_proc2  = preprocessor.transform(df_aug[feature_cols])

        X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
            X_proc2, y_reg, test_size=0.2, random_state=RANDOM_SEED
        )

        reg = GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            subsample=0.8,
            random_state=RANDOM_SEED
        )
        reg.fit(X_train_r, y_train_r)

        y_pred_r = reg.predict(X_test_r)
        mae      = mean_absolute_error(y_test_r, y_pred_r)
        r2       = r2_score(y_test_r, y_pred_r)

        print(f"\n  [Risk_Percentage Regressor]")
        print(f"  MAE : {mae:.2f}%")
        print(f"  R²  : {r2:.4f}")

        model_path_r = os.path.join(MODEL_DIR, f"{condition}_GB_Bootstrap_Regressor.pkl")
        with open(model_path_r, "wb") as f:
            pickle.dump({"model": reg, "preprocessor": preprocessor}, f)
        print(f"  ✓ Saved regressor  → {os.path.basename(model_path_r)}")

    return acc if target_cls in df_aug.columns else None


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  WomenCareAI – Bootstrap Dataset Augmentation")
    print("=" * 60)

    results = {}

    for condition in CONDITIONS:
        csv_path = os.path.join(DATA_DIR, f"{condition}_health_dataset.csv")
        if not os.path.exists(csv_path):
            print(f"\n⚠ File not found: {csv_path}  Skipping {condition}.")
            continue

        print(f"\n{'═'*60}")
        print(f"  Processing: {condition}")
        print(f"{'═'*60}")

        # Load original data
        df_original = pd.read_csv(csv_path)
        print(f"  Original shape : {df_original.shape}")

        # ── Bootstrap augmentation ────────────────────────────────────────────
        print(f"  Bootstrapping to {TARGET_ROWS} rows (stratified on Risk_Level)…")
        df_aug = bootstrap_resample(
            df_original,
            target_rows=TARGET_ROWS,
            noise_std=NOISE_STD,
            random_state=RANDOM_SEED,
            stratify_col="Risk_Level"
        )
        print(f"  Augmented shape: {df_aug.shape}")

        # Check class distribution before vs after
        if "Risk_Level" in df_original.columns:
            print("\n  Class distribution (Risk_Level):")
            orig_dist = df_original["Risk_Level"].value_counts(normalize=True).round(3)
            aug_dist  = df_aug["Risk_Level"].value_counts(normalize=True).round(3)
            for cls in orig_dist.index:
                print(f"    {cls:<12} Original: {orig_dist.get(cls,0):.1%}  │  "
                      f"Augmented: {aug_dist.get(cls,0):.1%}")

        # ── Save augmented dataset ────────────────────────────────────────────
        aug_csv_path = os.path.join(OUTPUT_DIR, f"{condition}_health_dataset_bootstrapped.csv")
        df_aug.to_csv(aug_csv_path, index=False)
        print(f"\n  ✓ Saved augmented dataset → {os.path.basename(aug_csv_path)}")

        # ── Train & evaluate models ───────────────────────────────────────────
        acc = train_and_evaluate(condition, df_aug, df_original)
        results[condition] = acc

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'═'*60}")
    print("  SUMMARY – Bootstrap Augmentation Results")
    print(f"{'═'*60}")
    print(f"  {'Condition':<15} {'Test Accuracy':>15}")
    print(f"  {'─'*30}")
    for cond, acc in results.items():
        acc_str = f"{acc*100:.2f}%" if acc is not None else "N/A"
        print(f"  {cond:<15} {acc_str:>15}")
    print(f"\n  All augmented datasets saved to: {OUTPUT_DIR}")
    print(f"  All bootstrap models saved to  : {MODEL_DIR}")
    print("=" * 60)
    print("  Done! ✓")
    print("=" * 60)


if __name__ == "__main__":
    main()
