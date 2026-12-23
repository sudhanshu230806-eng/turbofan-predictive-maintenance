"""Paths, constants, column names and hyperparameters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR, MODEL_DIR = ROOT / "data", ROOT / "models"
TRAIN_FILE = DATA_DIR / "train_FD001.txt"
TEST_FILE = DATA_DIR / "test_FD001.txt"
RUL_FILE = DATA_DIR / "RUL_FD001.txt"

PREPROCESSOR_PATH = MODEL_DIR / "preprocessor.joblib"
XGB_PATH = MODEL_DIR / "xgboost.json"
LSTM_PATH = MODEL_DIR / "lstm.keras"
AE_PATH = MODEL_DIR / "autoencoder.keras"
THRESHOLD_PATH = MODEL_DIR / "anomaly_threshold.joblib"

SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + SENSORS

SEED = 42
RUL_CAP = 125
WINDOW = 30
N_VAL, N_HOLDOUT = 15, 15   # engines, taken from the 100 training engines
CONSTANT_STD = 1e-8

XGB_PARAMS = dict(n_estimators=1000, learning_rate=0.02, max_depth=4,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
                  early_stopping_rounds=50, random_state=SEED)
LSTM_EPOCHS, LSTM_BATCH, LSTM_LR, LSTM_PATIENCE = 60, 256, 1e-3, 8

HEALTHY_FRACTION = 0.30
AE_EPOCHS, AE_BATCH = 100, 64
THRESHOLD_QUANTILE = 0.99
PERSISTENCE = 5             # consecutive exceedances needed to raise an alarm

WARNING_RUL, CRITICAL_RUL = 60, 30
