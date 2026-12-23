# Turbofan predictive maintenance (NASA C-MAPSS FD001)

RUL estimation and degradation anomaly detection, framed for condition-based maintenance.

## Data
Download the "Turbofan Engine Degradation Simulation" set from the NASA Prognostics
Center of Excellence data repository and place these in `data/`:
`train_FD001.txt`, `test_FD001.txt`, `RUL_FD001.txt`.

## Run
Use a Python version your TensorFlow release supports.

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    python -m src.train_baseline
    python -m src.train_lstm
    python -m src.train_anomaly
    streamlit run app.py

## Method
- RUL target is piecewise linear, capped at 125 cycles.
- 100 training engines split by engine: 70 fit, 15 validation, 15 holdout.
- Constant sensors removed and scaler fitted on fit engines only.
- XGBoost (window last/mean/std/slope) and LSTM see the same 30-cycle windows.
- Autoencoder learns the first 30% of each life; threshold is the 99th percentile of
  healthy validation error; 5 consecutive exceedances raise an alarm.
- Test metrics are reported against both capped and raw RUL, with the PHM08 score.

## Results
| Model (test set)  | RMSE  | MAE   | R2    | NASA score |
|-------------------|-------|-------|-------|------------|
| XGBoost, capped   | 12.14 | 9.39  | 0.908 | 227        |
| XGBoost, raw RUL  | 13.38 | 10.46 | 0.896 | 257        |
| LSTM, capped      | 15.52 | 11.97 | 0.850 | 489        |
| LSTM, raw RUL     | 16.86 | 13.04 | 0.835 | 532        |

Anomaly detection (15 holdout engines): all 15 raised an alarm, none in the first
30% of life. Median warning was 30 cycles before failure (range 8 to 66).

## Limitations
- C-MAPSS is simulated. FD001 has one operating condition and one fault mode (HPC degradation).
- There are no anomaly or sensor-fault labels, so detection precision cannot be measured.
  Alarms show departure from early-life behaviour, not a diagnosed fault or sensor drift.
- RUL status limits (60 and 30 cycles) are illustrative, not maintenance rules.
- No uncertainty intervals. Not suitable for airworthiness decisions.
## Dashboard
RUL predictions for a holdout engine:
![RUL prediction](screenshots/rul.png)

Anomaly score against the alarm threshold:

![Anomaly alarm](screenshots/alarm.png)

## Key findings
- XGBoost beat the LSTM on every metric, with about 22% lower RMSE against capped RUL (12.14 vs 15.52).
- All 15 holdout engines raised an alarm, but warning time varied from 8 to 66 cycles, so some warnings may be too late to act on.