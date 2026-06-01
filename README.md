# 🏥 Medical Disease Prediction — FastAPI Backend

A Python FastAPI backend that serves ML predictions for **Kidney Disease**, **Diabetes**, and **Heart Disease**.

---

## 📁 Folder Structure

```
backend/
├── main.py              ← FastAPI server (run this)
├── train_models.py      ← Training script (run once to generate .pkl files)
├── requirements.txt     ← Python dependencies
├── README.md
└── models/              ← Auto-created by train_models.py
    ├── log_reg_kidney.pkl
    ├── scaler_kidney.pkl
    ├── kidney_features.pkl
    ├── kidney_label_encoders.pkl
    ├── knn_diabetes.pkl
    ├── scaler_diabetes.pkl
    ├── knn_heart.pkl
    ├── scaler_heart.pkl
    └── heart_features.pkl
```

---

## ⚙️ Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Place your CSV files

Copy the following CSV files **into the `backend/` folder** (same directory as `train_models.py`):

| File | Disease |
|------|---------|
| `kidney_disease.csv` | Kidney Disease |
| `diabetes_cleaned.csv` | Diabetes |
| `heart_cleaned.csv` | Heart Disease |

### 3. Train the models

```bash
cd backend
python train_models.py
```

This will create all `.pkl` files inside `backend/models/`.

### 4. Start the API server

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at: **http://localhost:8000**

Interactive docs: **http://localhost:8000/docs**

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/` | Health check |
| `POST` | `/predict/kidney` | Kidney disease prediction |
| `POST` | `/predict/diabetes` | Diabetes prediction |
| `POST` | `/predict/heart` | Heart disease prediction |

---

## 📊 Example Requests

### Kidney Disease
```bash
curl -X POST http://localhost:8000/predict/kidney \
  -H "Content-Type: application/json" \
  -d '{
    "age": 45, "bp": 100, "sg": 1.015, "al": 0, "su": 0,
    "rbc": "normal", "pc": "normal", "pcc": "notpresent", "ba": "notpresent",
    "bgr": 120, "bu": 25, "sc": 1.0, "sod": 140, "pot": 4.5,
    "hemo": 14, "pcv": 44, "wc": 8000, "rc": 5.0,
    "htn": "no", "dm": "no", "cad": "no",
    "appet": "good", "pe": "no", "ane": "no"
  }'
```

### Diabetes
```bash
curl -X POST http://localhost:8000/predict/diabetes \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
    "SkinThickness": 25, "Insulin": 80, "BMI": 25.0,
    "DiabetesPedigreeFunction": 0.5, "Age": 35
  }'
```

### Heart Disease
```bash
curl -X POST http://localhost:8000/predict/heart \
  -H "Content-Type: application/json" \
  -d '{
    "age": 55, "sex": 1, "cp": 0, "trestbps": 130,
    "chol": 200, "fbs": 0, "restecg": 0, "thalach": 160,
    "exang": 0, "oldpeak": 1.0, "slope": 1, "ca": 0, "thal": 2
  }'
```

---

## 📤 Response Format

All endpoints return a consistent JSON structure:

```json
{
  "prediction": 1,
  "label": "Arabic label",
  "label_en": "English label",
  "confidence": 87.3,
  "probabilities": {
    "healthy": 12.7,
    "sick": 87.3
  },
  "risk_level": "High",
  "risk_factors": ["Factor 1", "Factor 2"]
}
```

> `glucose_status` is additionally returned by `/predict/diabetes`.

---

## 🌐 CORS

CORS is enabled for **all origins** (`*`) so the frontend can connect directly without a proxy.
