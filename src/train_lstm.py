"""LSTM on 30-cycle windows. Run: python -m src.train_lstm"""
import numpy as np
from tensorflow import keras

from . import config as C
from . import preprocessing as P


def build(n_features):
    model = keras.Sequential([
        keras.layers.Input((C.WINDOW, n_features)),
        keras.layers.LSTM(64, return_sequences=True),
        keras.layers.Dropout(0.2),
        keras.layers.LSTM(32),
        keras.layers.Dropout(0.2),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(optimizer=keras.optimizers.Adam(C.LSTM_LR, clipnorm=1.0),
                  loss="mse")
    return model


def main():
    keras.utils.set_random_seed(C.SEED)
    df = P.add_rul(P.load_raw(C.TRAIN_FILE))
    fit, val, _ = P.split_units(df)
    prep = P.fit_preprocessor(df[df["unit"].isin(fit)])
    X_fit, y_fit = P.training_windows(df, fit, prep)
    X_val, y_val = P.training_windows(df, val, prep)

    model = build(X_fit.shape[2])
    stop = keras.callbacks.EarlyStopping(patience=C.LSTM_PATIENCE,
                                         restore_best_weights=True)
    # Targets are scaled to 0-1 for stable training.
    model.fit(X_fit, y_fit / C.RUL_CAP,
              validation_data=(X_val, y_val / C.RUL_CAP),
              epochs=C.LSTM_EPOCHS, batch_size=C.LSTM_BATCH,
              callbacks=[stop], verbose=2)
    model.save(C.LSTM_PATH)

    X_test, y_test = P.test_windows(prep)
    pred = np.clip(model.predict(X_test, verbose=0).ravel() * C.RUL_CAP, 0, C.RUL_CAP)
    P.evaluate("LSTM", y_test, pred)


if __name__ == "__main__":
    main()
