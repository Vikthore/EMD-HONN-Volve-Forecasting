import numpy as np
from sklearn.ensemble import RandomForestRegressor

def forecast_arima(series, horizon=14):
    # Try pmdarima; fallback to naive
    try:
        import pmdarima as pm
        model = pm.auto_arima(series, seasonal=False, suppress_warnings=True, error_action='ignore')
        fc = model.predict(n_periods=horizon)
        return np.asarray(fc, dtype=float)
    except Exception:
        # naive last-value forecast
        return np.full((horizon,), float(series[-1]))

def fit_random_forest(X_train, y_train):
    rf = RandomForestRegressor(
        n_estimators=500, max_depth=12,
        random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    return rf
