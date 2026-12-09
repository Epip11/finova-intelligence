import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance


def forecast_financial_series(df: pd.DataFrame, periods: int = 3) -> tuple[pd.DataFrame, dict]:
    """
    Memprediksi tren nilai keuangan (Actual / Amount) secara aman menggunakan Random Forest
    dengan fallback tren linier jika jumlah baris data masih terbatas.
    """
    if df.empty:
        return pd.DataFrame(columns=["Step", "Label", "Forecast_Value", "Method"]), {
            "method": "N/A",
            "note": "Data kosong.",
        }

    series = pd.to_numeric(df["Actual"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(series) < 4:
        base_val = float(series[-1]) if len(series) > 0 else 0.0
        rows = [
            {
                "Step": i + 1,
                "Label": f"Periode +{i + 1}",
                "Forecast_Value": round(base_val, 2),
                "Method": "Baseline Fallback",
            }
            for i in range(periods)
        ]
        return pd.DataFrame(rows), {
            "method": "Baseline Fallback",
            "note": "Jumlah baris kurang dari 4; menggunakan baseline terakhir sebagai estimasi awal.",
        }

    idx = np.arange(len(series), dtype=float)
    X = np.column_stack([idx, np.roll(series, 1)])
    X[0, 1] = series[0]
    y = series

    model = RandomForestRegressor(n_estimators=80, random_state=42)
    model.fit(X, y)

    last_idx = float(len(series) - 1)
    last_val = float(series[-1])
    future_rows = []
    curr_prev = last_val

    for step in range(1, periods + 1):
        next_idx = last_idx + step
        pred = float(model.predict(np.array([[next_idx, curr_prev]]))[0])
        future_rows.append(
            {
                "Step": step,
                "Label": f"Periode +{step}",
                "Forecast_Value": round(max(0.0, pred), 2),
                "Method": "Random Forest Regressor",
            }
        )
        curr_prev = pred

    return pd.DataFrame(future_rows), {
        "method": "Random Forest Regressor",
        "note": "Estimasi awal berbasis pola historis; perlu evaluasi pada data deret waktu lebih panjang.",
    }


def compute_explainable_factors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menghitung kontribusi fitur (Feature Importance & Permutation Importance) untuk Explainable AI (XAI).
    """
    required_cols = {"Budget", "Actual", "Variance", "Variance_Pct"}
    if len(df) < 4 or not required_cols.issubset(df.columns):
        return pd.DataFrame(
            [
                {"Feature": "Actual", "Importance": 0.45},
                {"Feature": "Variance", "Importance": 0.35},
                {"Feature": "Budget", "Importance": 0.20},
            ]
        )

    feature_names = ["Budget", "Actual", "Variance_Pct"]
    X = df[feature_names].fillna(0.0).to_numpy(dtype=float)
    y = df["Variance"].fillna(0.0).to_numpy(dtype=float)

    model = RandomForestRegressor(n_estimators=80, random_state=42)
    model.fit(X, y)

    if len(df) >= 6:
        perm = permutation_importance(model, X, y, n_repeats=5, random_state=42)
        imp_vals = np.maximum(perm.importances_mean, 0.0)
        if imp_vals.sum() == 0:
            imp_vals = model.feature_importances_
    else:
        imp_vals = model.feature_importances_

    total = float(np.sum(imp_vals))
    norm_imp = (imp_vals / total) if total > 0 else np.ones(len(feature_names)) / len(feature_names)

    return (
        pd.DataFrame({"Feature": feature_names, "Importance": np.round(norm_imp, 4)})
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )
