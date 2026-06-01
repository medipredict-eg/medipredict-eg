# -*- coding: utf-8 -*-
"""
train_models.py
---------------
Trains 3 disease prediction models and saves them as .pkl files.

IMPORTANT: Place the following CSV files in the SAME directory as this script:
  - kidney_disease.csv
  - diabetes_cleaned.csv
  - heart_cleaned.csv

Run: python train_models.py
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

# Force UTF-8 output on Windows to avoid charmap codec errors
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
DATA_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(DATA_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)
print(f"[INFO] Models will be saved to: {MODELS_DIR}\n")


# ════════════════════════════════════════════════════════════════
# 1. KIDNEY DISEASE — Logistic Regression
# ════════════════════════════════════════════════════════════════
try:
    print("=" * 60)
    print("Training KIDNEY DISEASE model (Logistic Regression)...")
    print("=" * 60)

    kidney_path = os.path.join(DATA_DIR, "kidney_disease.csv")
    df_kidney = pd.read_csv(kidney_path)
    print(f"  Loaded kidney_disease.csv: {df_kidney.shape}")

    # Step 1: Strip whitespace from all string values
    df_kidney = df_kidney.apply(
        lambda col: col.map(lambda x: x.strip() if isinstance(x, str) else x)
    )

    # Step 2: Replace '?' variants with NaN
    df_kidney.replace(["?", " ?", "? ", "\t?"], np.nan, inplace=True)

    # Step 3: Convert pcv, wc, rc to numeric (stored as strings in this dataset)
    for col in ["pcv", "wc", "rc"]:
        df_kidney[col] = pd.to_numeric(df_kidney[col], errors="coerce")

    # Step 4: Drop 'id' column
    if "id" in df_kidney.columns:
        df_kidney.drop(columns=["id"], inplace=True)

    # Step 5: Map target column  ckd -> 1 / notckd -> 0
    df_kidney["classification"] = (
        df_kidney["classification"].str.strip().map({"ckd": 1, "notckd": 0})
    )
    df_kidney.dropna(subset=["classification"], inplace=True)
    df_kidney["classification"] = df_kidney["classification"].astype(int)

    cat_cols_kidney = ["rbc", "pc", "pcc", "ba", "htn", "dm", "cad", "appet", "pe", "ane"]
    num_cols_kidney = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc",
                       "sod", "pot", "hemo", "pcv", "wc", "rc"]

    # Step 6: Split X / y
    X_kidney = df_kidney.drop(columns=["classification"])
    y_kidney = df_kidney["classification"]

    # Step 7: Train/test split
    X_train_k, X_test_k, y_train_k, y_test_k = train_test_split(
        X_kidney, y_kidney, test_size=0.2, random_state=42
    )

    # Step 8: Fill NaN — categorical -> mode, numeric -> median (fit on train only)
    for col in cat_cols_kidney:
        if col in X_train_k.columns:
            mode_val = X_train_k[col].mode()
            fill_val = mode_val.iloc[0] if not mode_val.empty else "normal"
            # pandas 2.x: avoid chained-assignment; use direct column assignment
            X_train_k = X_train_k.copy()
            X_test_k  = X_test_k.copy()
            X_train_k[col] = X_train_k[col].fillna(fill_val)
            X_test_k[col]  = X_test_k[col].fillna(fill_val)

    for col in num_cols_kidney:
        if col in X_train_k.columns:
            median_val = X_train_k[col].median()
            X_train_k[col] = X_train_k[col].fillna(median_val)
            X_test_k[col]  = X_test_k[col].fillna(median_val)

    # Step 9: LabelEncode categorical columns (fit on train only)
    label_encoders_kidney = {}
    for col in cat_cols_kidney:
        if col in X_train_k.columns:
            X_train_k[col] = X_train_k[col].astype(str).str.strip()
            X_test_k[col]  = X_test_k[col].astype(str).str.strip()

            le = LabelEncoder()
            le.fit(X_train_k[col])
            X_train_k[col] = le.transform(X_train_k[col])
            X_test_k[col]  = X_test_k[col].apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )
            label_encoders_kidney[col] = le

    # Step 10: Drop highly correlated features (threshold > 0.8, computed on X_train only)
    corr_matrix = X_train_k.corr().abs()
    upper_tri = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    cols_to_drop_corr = [c for c in upper_tri.columns if any(upper_tri[c] > 0.8)]
    print(f"  Dropping highly correlated columns: {cols_to_drop_corr}")
    X_train_k = X_train_k.drop(columns=cols_to_drop_corr)
    X_test_k  = X_test_k.drop(columns=cols_to_drop_corr)

    kidney_features = list(X_train_k.columns)
    print(f"  Final features ({len(kidney_features)}): {kidney_features}")

    # Step 11: StandardScaler (fit on train only)
    scaler_kidney = StandardScaler()
    X_train_k_scaled = scaler_kidney.fit_transform(X_train_k)
    X_test_k_scaled  = scaler_kidney.transform(X_test_k)

    # Step 12: Train Logistic Regression
    log_reg_kidney = LogisticRegression(max_iter=5)
    log_reg_kidney.fit(X_train_k_scaled, y_train_k)

    print(f"  Training Accuracy : {log_reg_kidney.score(X_train_k_scaled, y_train_k) * 100:.2f}%")
    print(f"  Testing Accuracy  : {log_reg_kidney.score(X_test_k_scaled,  y_test_k)  * 100:.2f}%")

    # Save artefacts
    with open(os.path.join(MODELS_DIR, "log_reg_kidney.pkl"), "wb") as f:
        pickle.dump(log_reg_kidney, f)
    with open(os.path.join(MODELS_DIR, "scaler_kidney.pkl"), "wb") as f:
        pickle.dump(scaler_kidney, f)
    with open(os.path.join(MODELS_DIR, "kidney_features.pkl"), "wb") as f:
        pickle.dump(kidney_features, f)
    with open(os.path.join(MODELS_DIR, "kidney_label_encoders.pkl"), "wb") as f:
        pickle.dump(label_encoders_kidney, f)

    print("  [OK] Kidney model saved successfully!\n")

except Exception as e:
    print(f"  [ERR] ERROR training Kidney model: {e}\n")


# ════════════════════════════════════════════════════════════════
# 2. DIABETES — KNN (n_neighbors=7)
# ════════════════════════════════════════════════════════════════
try:
    print("=" * 60)
    print("Training DIABETES model (KNN n_neighbors=7)...")
    print("=" * 60)

    diabetes_path = os.path.join(DATA_DIR, "diabetes_cleaned.csv")
    df_diabetes = pd.read_csv(diabetes_path)
    print(f"  Loaded diabetes_cleaned.csv: {df_diabetes.shape}")

    diabetes_features = [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ]

    X_diab = df_diabetes[diabetes_features].copy()
    y_diab = df_diabetes["Outcome"].copy()

    # Step 1: Remove outliers via Z-score (threshold=2.5)
    combined  = pd.concat([X_diab, y_diab], axis=1)
    z_scores  = np.abs(stats.zscore(combined[diabetes_features].fillna(0)))
    mask      = (z_scores < 2.5).all(axis=1)
    combined  = combined[mask]
    X_diab    = combined[diabetes_features]
    y_diab    = combined["Outcome"]
    print(f"  After outlier removal: {X_diab.shape[0]} rows")

    # Step 2: Train/test split
    X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(
        X_diab, y_diab, test_size=0.2, random_state=42
    )

    # Step 3: Fill NaN -> median (fit on train only)
    for col in diabetes_features:
        median_val = X_train_d[col].median()
        X_train_d[col] = X_train_d[col].fillna(median_val)
        X_test_d[col]  = X_test_d[col].fillna(median_val)

    # Step 4: StandardScaler
    scaler_diabetes  = StandardScaler()
    X_train_d_scaled = scaler_diabetes.fit_transform(X_train_d)
    X_test_d_scaled  = scaler_diabetes.transform(X_test_d)

    # Step 5: Train KNN
    knn_diabetes = KNeighborsClassifier(n_neighbors=7)
    knn_diabetes.fit(X_train_d_scaled, y_train_d)

    print(f"  Training Accuracy : {knn_diabetes.score(X_train_d_scaled, y_train_d) * 100:.2f}%")
    print(f"  Testing Accuracy  : {knn_diabetes.score(X_test_d_scaled,  y_test_d)  * 100:.2f}%")

    with open(os.path.join(MODELS_DIR, "knn_diabetes.pkl"), "wb") as f:
        pickle.dump(knn_diabetes, f)
    with open(os.path.join(MODELS_DIR, "scaler_diabetes.pkl"), "wb") as f:
        pickle.dump(scaler_diabetes, f)

    print("  [OK] Diabetes model saved successfully!\n")

except Exception as e:
    print(f"  [ERR] ERROR training Diabetes model: {e}\n")


# ════════════════════════════════════════════════════════════════
# 3. HEART DISEASE — KNN (n_neighbors=7)
# ════════════════════════════════════════════════════════════════
try:
    print("=" * 60)
    print("Training HEART DISEASE model (KNN n_neighbors=7)...")
    print("=" * 60)

    heart_path = os.path.join(DATA_DIR, "heart_cleaned.csv")
    df_heart   = pd.read_csv(heart_path)
    print(f"  Loaded heart_cleaned.csv: {df_heart.shape}")

    heart_raw_features = [
        "age", "sex", "cp", "trestbps", "chol", "fbs",
        "restecg", "thalach", "exang", "oldpeak", "slope", "ca", "thal"
    ]

    X_heart = df_heart[heart_raw_features].copy()
    y_heart = df_heart["target"].copy()

    # Step 1: One-hot encode with drop_first=True
    ohe_cols_heart = ["cp", "restecg", "slope", "thal", "ca"]
    X_heart = pd.get_dummies(X_heart, columns=ohe_cols_heart, drop_first=True)
    print(f"  After get_dummies shape: {X_heart.shape}")

    heart_features = list(X_heart.columns)
    print(f"  Final features ({len(heart_features)}): {heart_features}")

    # Step 2: Train/test split
    X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
        X_heart, y_heart, test_size=0.2, random_state=42
    )

    # Step 3: Fill NaN -> median (fit on train only)
    for col in X_train_h.columns:
        median_val = X_train_h[col].median()
        X_train_h[col] = X_train_h[col].fillna(median_val)
        X_test_h[col]  = X_test_h[col].fillna(median_val)

    # Step 4: StandardScaler
    scaler_heart     = StandardScaler()
    X_train_h_scaled = scaler_heart.fit_transform(X_train_h)
    X_test_h_scaled  = scaler_heart.transform(X_test_h)

    # Step 5: Train KNN
    knn_heart = KNeighborsClassifier(n_neighbors=7)
    knn_heart.fit(X_train_h_scaled, y_train_h)

    print(f"  Training Accuracy : {knn_heart.score(X_train_h_scaled, y_train_h) * 100:.2f}%")
    print(f"  Testing Accuracy  : {knn_heart.score(X_test_h_scaled,  y_test_h)  * 100:.2f}%")

    with open(os.path.join(MODELS_DIR, "knn_heart.pkl"), "wb") as f:
        pickle.dump(knn_heart, f)
    with open(os.path.join(MODELS_DIR, "scaler_heart.pkl"), "wb") as f:
        pickle.dump(scaler_heart, f)
    with open(os.path.join(MODELS_DIR, "heart_features.pkl"), "wb") as f:
        pickle.dump(heart_features, f)

    print("  [OK] Heart model saved successfully!\n")

except Exception as e:
    print(f"  [ERR] ERROR training Heart model: {e}\n")


# ─────────────────────────────────────────────
print("=" * 60)
print("All models trained and saved successfully!")
print("=" * 60)
