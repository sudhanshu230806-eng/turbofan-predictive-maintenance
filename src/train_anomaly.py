"""Autoencoder trained on early-life cycles. Run: python -m src.train_anomaly"""
import joblib
import numpy as np
import pandas as pd
from tensorflow import keras

from . import config as C
from . import preprocessing as P


def build(n):
    model = keras.Sequential([
        keras.layers.Input((n,)),
        keras.layers.Dense(10, activation="relu"),
        keras.layers.Dense(4, activation="relu"),
        keras.layers.Dense(10, activation="relu"),
        keras.layers.Dense(n),
    ])
    model.compile(optimizer="adam", loss="mse")
    return model


def errors(model, X):
    """Squared reconstruction error per cycle and per sensor."""
    return (X - model.predict(X, verbose=0)) ** 2


def alarms(score, threshold):
    over = pd.Series(score > threshold).astype(int)
    return (over.rolling(C.PERSISTENCE).sum() >= C.PERSISTENCE).to_numpy()


def healthy(df):
    return df[df["cycle"] <= C.HEALTHY_FRACTION * df["life"]]


def main():
    keras.utils.set_random_seed(C.SEED)
    df = P.add_rul(P.load_raw(C.TRAIN_FILE))
    fit, val, holdout = P.split_units(df)
    prep = P.fit_preprocessor(df[df["unit"].isin(fit)])
    X_fit = P.transform(healthy(df[df["unit"].isin(fit)]), prep)
    X_val = P.transform(healthy(df[df["unit"].isin(val)]), prep)

    model = build(X_fit.shape[1])
    model.fit(X_fit, X_fit, validation_data=(X_val, X_val),
              epochs=C.AE_EPOCHS, batch_size=C.AE_BATCH, verbose=2,
              callbacks=[keras.callbacks.EarlyStopping(patience=10,
                                                       restore_best_weights=True)])
    model.save(C.AE_PATH)
    threshold = float(np.quantile(errors(model, X_val).mean(1), C.THRESHOLD_QUANTILE))
    joblib.dump(threshold, C.THRESHOLD_PATH)

    # Evaluate on engines used for neither fitting nor thresholding.
    leads, early = [], 0
    for unit in holdout:
        g = df[df["unit"] == unit]
        flag = alarms(errors(model, P.transform(g, prep)).mean(1), threshold)
        if flag.any():
            first = int(np.argmax(flag))
            leads.append(int(g["life"].iloc[0] - g["cycle"].iloc[first]))
            early += g["cycle"].iloc[first] <= C.HEALTHY_FRACTION * g["life"].iloc[0]
    print(f"Threshold={threshold:.4f}")
    print(f"Holdout engines alarmed: {len(leads)}/{len(holdout)}")
    print(f"Alarms inside assumed-healthy period: {early}")
    if leads:
        print(f"Cycles before failure at first alarm: median={np.median(leads):.0f}, "
              f"min={min(leads)}, max={max(leads)}")


if __name__ == "__main__":
    main()
