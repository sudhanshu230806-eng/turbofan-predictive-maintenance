"""FD001 loading, RUL labels, sensor selection, scaling, windows and metrics."""
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from . import config as C


def load_raw(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. See README, section Data.")
    return pd.read_csv(path, sep=r"\s+", header=None, names=C.COLUMNS)


def add_rul(df):
    """Piecewise-linear RUL for run-to-failure trajectories."""
    last = df.groupby("unit")["cycle"].transform("max")
    return df.assign(life=last, RUL=(last - df["cycle"]).clip(upper=C.RUL_CAP))


def split_units(df):
    """Split by engine, never by row, so no trajectory leaks across sets."""
    units = np.random.default_rng(C.SEED).permutation(df["unit"].unique())
    n = C.N_VAL + C.N_HOLDOUT
    return units[n:], units[:C.N_VAL], units[C.N_VAL:n]


def fit_preprocessor(fit_df):
    """Choose non-constant sensors and fit the scaler on fit engines only.
    Operating settings are excluded: FD001 has a single operating condition."""
    features = [s for s in C.SENSORS if fit_df[s].std() > C.CONSTANT_STD]
    scaler = StandardScaler().fit(fit_df[features])
    C.MODEL_DIR.mkdir(exist_ok=True)
    prep = {"features": features, "scaler": scaler}
    joblib.dump(prep, C.PREPROCESSOR_PATH)
    return prep


def transform(df, prep):
    return prep["scaler"].transform(df[prep["features"]]).astype("float32")


def windows(values):
    """One window ending at every cycle; early cycles are padded with row 0."""
    pad = np.repeat(values[:1], C.WINDOW - 1, axis=0)
    full = np.vstack([pad, values])
    view = np.lib.stride_tricks.sliding_window_view(full, C.WINDOW, axis=0)
    return view.transpose(0, 2, 1).copy()


def training_windows(df, units, prep):
    X, y = [], []
    for unit in units:
        g = df[df["unit"] == unit]
        X.append(windows(transform(g, prep))[C.WINDOW - 1:])
        y.append(g["RUL"].to_numpy()[C.WINDOW - 1:])
    return np.concatenate(X), np.concatenate(y).astype("float32")


def test_windows(prep):
    """Last window of each test engine and its true (uncapped) RUL."""
    test = load_raw(C.TEST_FILE)
    X = np.stack([windows(transform(g, prep))[-1] for _, g in test.groupby("unit")])
    y = pd.read_csv(C.RUL_FILE, sep=r"\s+", header=None).iloc[:, 0].to_numpy()
    return X, y


def window_features(X):
    """Tabular summary of each window: last, mean, std and linear slope."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = np.einsum("t,ntf->nf", t, X) / (t ** 2).sum()
    return np.hstack([X[:, -1], X.mean(1), X.std(1), slope])


def nasa_score(y, pred):
    """Asymmetric PHM08 score: late predictions cost more. Lower is better."""
    d = pred - y
    return float(np.sum(np.where(d < 0, np.expm1(-d / 13), np.expm1(d / 10))))


def evaluate(name, y, pred):
    out = {}
    for label, target in (("capped", np.minimum(y, C.RUL_CAP)), ("raw", y)):
        out[label] = dict(RMSE=float(np.sqrt(mean_squared_error(target, pred))),
                          MAE=float(mean_absolute_error(target, pred)),
                          R2=float(r2_score(target, pred)),
                          NASA=nasa_score(target, pred))
        print(f"{name} test ({label} RUL): " +
              "  ".join(f"{k}={v:.3f}" for k, v in out[label].items()))
    return out
