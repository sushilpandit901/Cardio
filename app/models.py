import joblib
from pathlib import Path

BASED_DIR = Path(__file__).resolve().parent.parent

LOGISTIC_MODEL_PATH = BASED_DIR / "models" / "logistic" / "logistic_model.pkl"
LOGISTIC_SCALER_PATH = BASED_DIR / "models" / "logistic" / "logistic_scaler.pkl"

SVM_MODEL_PATH = BASED_DIR / "models" / "svm" / "svm_model.pkl"
SVM_SCALER_PATH = BASED_DIR / "models" / "svm" / "svm_scaler.pkl"

def logistic():
    model = joblib.load(LOGISTIC_MODEL_PATH)
    scaler = joblib.load(LOGISTIC_SCALER_PATH)
    return model, scaler

def svm():
    model = joblib.load(SVM_MODEL_PATH)
    scaler = joblib.load(SVM_SCALER_PATH)
    return model, scaler
