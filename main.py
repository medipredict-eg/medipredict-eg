# -*- coding: utf-8 -*-
"""
main.py
-------
FastAPI backend for the Medical Disease Prediction web app.

Start the server:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

Make sure models have been trained first:
    python train_models.py
"""

import os
import pickle
import logging

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# ─────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# App
# ─────────────────────────────────────────────
app = FastAPI(
    title="Medical Disease Prediction API",
    description="Predicts Kidney Disease, Diabetes, and Heart Disease using ML models.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")


# ─────────────────────────────────────────────
# Model loader helper
# ─────────────────────────────────────────────
def _load(filename: str):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing model file: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


# ─────────────────────────────────────────────
# Load all models at module level
# ─────────────────────────────────────────────
models: dict = {}

for key, fname in [
    ("kidney_model",    "log_reg_kidney.pkl"),
    ("kidney_scaler",   "scaler_kidney.pkl"),
    ("kidney_features", "kidney_features.pkl"),
    ("diabetes_model",  "knn_diabetes.pkl"),
    ("diabetes_scaler", "scaler_diabetes.pkl"),
    ("heart_model",     "knn_heart.pkl"),
    ("heart_scaler",    "scaler_heart.pkl"),
    ("heart_features",  "heart_features.pkl"),
]:
    try:
        models[key] = _load(fname)
        logger.info(f"[OK] Loaded {fname}")
    except FileNotFoundError as e:
        models[key] = None
        logger.warning(f"[WARN] {e} — run train_models.py to generate it.")


# ─────────────────────────────────────────────
# Guard helper
# ─────────────────────────────────────────────
def _require(key: str):
    obj = models.get(key)
    if obj is None:
        raise HTTPException(
            status_code=500,
            detail=(
                f"Model '{key}' is not loaded. "
                "النموذج غير موجود — يرجى تشغيل train_models.py أولاً."
            ),
        )
    return obj


# ─────────────────────────────────────────────
# Risk-level helper
# ─────────────────────────────────────────────
def _risk_level(confidence: float) -> str:
    if confidence >= 75:
        return "High"
    if confidence >= 50:
        return "Medium"
    return "Low"


# ════════════════════════════════════════════════════════════════
# Pydantic Input Models
# ════════════════════════════════════════════════════════════════

class KidneyInput(BaseModel):
    age:   float = Field(..., description="Age in years")
    bp:    float = Field(..., description="Blood pressure (mm Hg)")
    sg:    float = Field(..., description="Specific gravity")
    al:    float = Field(..., description="Albumin (0–5)")
    su:    float = Field(..., description="Sugar (0–5)")
    rbc:   str   = Field(..., description="normal | abnormal")
    pc:    str   = Field(..., description="normal | abnormal")
    pcc:   str   = Field(..., description="present | notpresent")
    ba:    str   = Field(..., description="present | notpresent")
    bgr:   float = Field(..., description="Blood glucose random (mg/dl)")
    bu:    float = Field(..., description="Blood urea (mg/dl)")
    sc:    float = Field(..., description="Serum creatinine (mg/dl)")
    sod:   float = Field(..., description="Sodium (mEq/L)")
    pot:   float = Field(..., description="Potassium (mEq/L)")
    hemo:  float = Field(..., description="Hemoglobin (gms)")
    pcv:   float = Field(..., description="Packed cell volume")
    wc:    float = Field(..., description="White blood cell count")
    rc:    float = Field(..., description="Red blood cell count")
    htn:   str   = Field(..., description="Hypertension: yes | no")
    dm:    str   = Field(..., description="Diabetes mellitus: yes | no")
    cad:   str   = Field(..., description="Coronary artery disease: yes | no")
    appet: str   = Field(..., description="Appetite: good | poor")
    pe:    str   = Field(..., description="Pedal edema: yes | no")
    ane:   str   = Field(..., description="Anemia: yes | no")


class DiabetesInput(BaseModel):
    Pregnancies:              float = Field(..., ge=0)
    Glucose:                  float = Field(..., ge=0)
    BloodPressure:            float = Field(..., ge=0)
    SkinThickness:            float = Field(..., ge=0)
    Insulin:                  float = Field(..., ge=0)
    BMI:                      float = Field(..., ge=0)
    DiabetesPedigreeFunction: float = Field(..., ge=0)
    Age:                      float = Field(..., ge=0)


class HeartInput(BaseModel):
    age:      float = Field(..., description="Age in years")
    sex:      int   = Field(..., ge=0, le=1)
    cp:       int   = Field(..., ge=0, le=3, description="Chest pain type 0-3")
    trestbps: float = Field(..., description="Resting blood pressure (mm Hg)")
    chol:     float = Field(..., description="Serum cholesterol (mg/dl)")
    fbs:      int   = Field(..., ge=0, le=1)
    restecg:  int   = Field(..., ge=0, le=2)
    thalach:  float = Field(..., description="Max heart rate achieved")
    exang:    int   = Field(..., ge=0, le=1)
    oldpeak:  float = Field(..., description="ST depression induced by exercise")
    slope:    int   = Field(..., ge=0, le=2)
    ca:       int   = Field(..., ge=0, le=4)
    thal:     int   = Field(..., ge=0, le=3)


# ════════════════════════════════════════════════════════════════
# Hardcoded LabelEncoder mappings for Kidney inference
#
# NOTE: sklearn's LabelEncoder uses alphabetical order, so:
#   appet → good=0, poor=1  (g < p)
#   all yes/no  → no=0, yes=1
#   normal/abnormal → abnormal=0, normal=1
#   present/notpresent → notpresent=0, present=1
# ════════════════════════════════════════════════════════════════
KIDNEY_LABEL_MAPS: dict[str, dict] = {
    "rbc":   {"normal": 1, "abnormal": 0},
    "pc":    {"normal": 1, "abnormal": 0},
    "pcc":   {"present": 1, "notpresent": 0},
    "ba":    {"present": 1, "notpresent": 0},
    "htn":   {"yes": 1, "no": 0},
    "dm":    {"yes": 1, "no": 0},
    "cad":   {"yes": 1, "no": 0},
    "appet": {"good": 0, "poor": 1},   # alphabetical: good < poor
    "pe":    {"yes": 1, "no": 0},
    "ane":   {"yes": 1, "no": 0},
}


# ════════════════════════════════════════════════════════════════
# Risk-factor helpers
# ════════════════════════════════════════════════════════════════

def _kidney_risks(inp: KidneyInput) -> list[str]:
    factors = []
    if inp.al > 0:
        factors.append("High albumin in urine")
    if inp.rbc.strip().lower() == "abnormal":
        factors.append("Abnormal red blood cells")
    if inp.sc > 1.3:
        factors.append("High creatinine")
    if inp.bu > 40:
        factors.append("High blood urea")
    if inp.hemo < 12:
        factors.append("Low hemoglobin")
    if inp.htn.strip().lower() == "yes":
        factors.append("Hypertension")
    return factors


def _diabetes_risks(inp: DiabetesInput) -> list[str]:
    factors = []
    if inp.BMI >= 30:
        factors.append("Obesity (BMI \u2265 30)")
    if inp.Glucose >= 126:
        factors.append("High blood glucose")
    if inp.BloodPressure > 130:
        factors.append("High blood pressure")
    if inp.Age > 45:
        factors.append("Age over 45")
    if inp.Insulin > 25:
        factors.append("High insulin resistance")
    if inp.Pregnancies > 5:
        factors.append("Multiple pregnancies")
    return factors


def _heart_risks(inp: HeartInput) -> list[str]:
    factors = []
    if inp.cp >= 2:
        factors.append("High chest pain type")
    if inp.thalach < 140:
        factors.append("Low max heart rate")
    if inp.exang == 1:
        factors.append("Exercise-induced angina")
    if inp.oldpeak > 2:
        factors.append("High ST depression")
    if inp.ca >= 3:
        factors.append("Multiple blocked vessels")
    if inp.chol > 240:
        factors.append("High cholesterol")
    if inp.trestbps > 140:
        factors.append("High blood pressure")
    return factors


# ════════════════════════════════════════════════════════════════
# Routes
# ════════════════════════════════════════════════════════════════

@app.get("/", tags=["Health"])
def root():
    return {"status": "ok", "message": "Disease Prediction API is running"}


# ── Kidney ──────────────────────────────────────────────────────
@app.post("/predict/kidney", tags=["Predictions"])
def predict_kidney(inp: KidneyInput):
    model    = _require("kidney_model")
    scaler   = _require("kidney_scaler")
    features = _require("kidney_features")   # list of columns after correlation drop

    try:
        # 1. Input → dict → DataFrame
        raw = inp.model_dump()
        df  = pd.DataFrame([raw])

        # 2. Apply hardcoded LabelEncoder mappings
        for col, mapping in KIDNEY_LABEL_MAPS.items():
            df[col] = df[col].str.strip().str.lower().map(mapping).fillna(0)

        # 3. Select only the features that survived correlation drop; fill missing with 0
        df = df.reindex(columns=features, fill_value=0)

        # 4. Scale
        X_scaled = scaler.transform(df)

        # 5. Predict
        pred  = int(model.predict(X_scaled)[0])
        proba = model.predict_proba(X_scaled)[0]   # [P(healthy), P(sick)]

        prob_healthy = round(float(proba[0]) * 100, 1)
        prob_sick    = round(float(proba[1]) * 100, 1)
        confidence   = round(max(prob_healthy, prob_sick), 1)

        return {
            "prediction":    pred,
            "label":         "مريض بالفشل الكلوي" if pred == 1 else "سليم",
            "label_en":      "Chronic Kidney Disease" if pred == 1 else "Healthy",
            "confidence":    confidence,
            "probabilities": {"healthy": prob_healthy, "sick": prob_sick},
            "risk_level":    _risk_level(confidence),
            "risk_factors":  _kidney_risks(inp),
        }

    except Exception as e:
        logger.error(f"Kidney prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


# ── Diabetes ─────────────────────────────────────────────────────
@app.post("/predict/diabetes", tags=["Predictions"])
def predict_diabetes(inp: DiabetesInput):
    model  = _require("diabetes_model")
    scaler = _require("diabetes_scaler")

    try:
        feature_order = [
            "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
            "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
        ]
        df = pd.DataFrame([inp.model_dump()])[feature_order]

        X_scaled = scaler.transform(df)

        pred  = int(model.predict(X_scaled)[0])
        proba = model.predict_proba(X_scaled)[0]

        prob_healthy = round(float(proba[0]) * 100, 1)
        prob_sick    = round(float(proba[1]) * 100, 1)
        confidence   = round(max(prob_healthy, prob_sick), 1)

        # Glucose-based status (raw input value)
        g = inp.Glucose
        if g < 100:
            glucose_status = "طبيعي (Normal)"
        elif g <= 125:
            glucose_status = "ما قبل السكري (Prediabetes)"
        else:
            glucose_status = "مصاب بالسكري (Diabetic)"

        return {
            "prediction":    pred,
            "label":         "مصاب بالسكري" if pred == 1 else "سليم",
            "label_en":      "Diabetic" if pred == 1 else "Not Diabetic",
            "confidence":    confidence,
            "probabilities": {"healthy": prob_healthy, "sick": prob_sick},
            "glucose_status": glucose_status,
            "risk_level":    _risk_level(confidence),
            "risk_factors":  _diabetes_risks(inp),
        }

    except Exception as e:
        logger.error(f"Diabetes prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


# ── Heart ────────────────────────────────────────────────────────
@app.post("/predict/heart", tags=["Predictions"])
def predict_heart(inp: HeartInput):
    model    = _require("heart_model")
    scaler   = _require("heart_scaler")
    features = _require("heart_features")   # list of columns after get_dummies

    try:
        # 1. Input → DataFrame
        df = pd.DataFrame([inp.model_dump()])

        # 2. One-hot encode (same columns & drop_first as training)
        ohe_cols = ["cp", "restecg", "slope", "thal", "ca"]
        df = pd.get_dummies(df, columns=ohe_cols, drop_first=True)

        # 3. Reindex to match training columns exactly; fill missing dummies with 0
        df = df.reindex(columns=features, fill_value=0).fillna(0)

        # 4. Scale
        X_scaled = scaler.transform(df)

        # 5. Predict
        pred  = int(model.predict(X_scaled)[0])
        proba = model.predict_proba(X_scaled)[0]

        prob_healthy = round(float(proba[0]) * 100, 1)
        prob_sick    = round(float(proba[1]) * 100, 1)
        confidence   = round(max(prob_healthy, prob_sick), 1)

        return {
            "prediction":    pred,
            "label":         "خطر أمراض القلب" if pred == 1 else "سليم",
            "label_en":      "Heart Disease Risk" if pred == 1 else "Healthy",
            "confidence":    confidence,
            "probabilities": {"healthy": prob_healthy, "sick": prob_sick},
            "risk_level":    _risk_level(confidence),
            "risk_factors":  _heart_risks(inp),
        }

    except Exception as e:
        logger.error(f"Heart prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
