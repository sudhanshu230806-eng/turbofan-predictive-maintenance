"""XGBoost baseline. Run: python -m src.train_baseline"""
import numpy as np
from xgboost import XGBRegressor

from . import config as C
from . import preprocessing as P


def main():
    df = P.add_rul(P.load_raw(C.TRAIN_FILE))
    fit, val, _ = P.split_units(df)
    prep = P.fit_preprocessor(df[df["unit"].isin(fit)])
    X_fit, y_fit = P.training_windows(df, fit, prep)
    X_val, y_val = P.training_windows(df, val, prep)

    model = XGBRegressor(**C.XGB_PARAMS)
    model.fit(P.window_features(X_fit), y_fit,
              eval_set=[(P.window_features(X_val), y_val)], verbose=False)
    model.save_model(C.XGB_PATH)

    X_test, y_test = P.test_windows(prep)
    pred = np.clip(model.predict(P.window_features(X_test)), 0, C.RUL_CAP)
    P.evaluate("XGBoost", y_test, pred)


if __name__ == "__main__":
    main()
