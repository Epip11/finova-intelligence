import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler


def detect_budget_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.15,
    algorithm: str = "Isolation Forest",
) -> pd.DataFrame:
    """
    Deteksi anomali menggunakan Isolation Forest, Local Outlier Factor (LOF), atau DBSCAN.
    Hasil merupakan sinyal pemeriksaan awal, bukan bukti kecurangan.
    """
    result = df.copy()
    if len(result) < 4:
        result["Anomaly_Flag"] = "Normal"
        result["Anomaly_Score"] = 0.0
        result["Detector"] = algorithm
        return result

    raw_features = np.column_stack(
        [
            result["Budget"].to_numpy(dtype=float),
            result["Actual"].to_numpy(dtype=float),
            result["Variance"].to_numpy(dtype=float),
            result["Variance_Pct"].to_numpy(dtype=float),
        ]
    )
    scaled_features = StandardScaler().fit_transform(raw_features)

    algo_clean = algorithm.strip()
    if algo_clean == "Local Outlier Factor (LOF)":
        n_neighbors = min(10, max(2, len(result) - 1))
        lof = LocalOutlierFactor(n_neighbors=n_neighbors, contamination=contamination)
        preds = lof.fit_predict(scaled_features)
        scores = lof.negative_outlier_factor_
    elif algo_clean == "DBSCAN":
        db = DBSCAN(eps=1.35, min_samples=2)
        labels = db.fit_predict(scaled_features)
        preds = np.where(labels == -1, -1, 1)
        scores = np.where(labels == -1, -1.0, 0.5)
    else:
        iso = IsolationForest(contamination=contamination, random_state=42)
        preds = iso.fit_predict(raw_features)
        scores = iso.decision_function(raw_features)

    result["Anomaly_Flag"] = np.where(preds == -1, "Anomaly Signal", "Normal")
    result["Anomaly_Score"] = np.round(scores, 4)
    result["Detector"] = algo_clean
    return result


def evaluate_financial_risk(summary: dict, anomaly_df: pd.DataFrame) -> dict:
    score = 10
    reasons = []

    absorption = float(summary.get("absorption_rate", 0.0))
    over_count = len(summary.get("over_df", []))
    total_rows = max(len(anomaly_df), 1)
    anomaly_count = int((anomaly_df["Anomaly_Flag"] == "Anomaly Signal").sum()) if "Anomaly_Flag" in anomaly_df.columns else 0
    anomaly_rate = anomaly_count / total_rows

    if absorption > 100.0:
        score += 40
        reasons.append(f"Total realisasi melebihi anggaran (rasio serapan {absorption:.1f}%).")
    elif absorption >= 90.0:
        score += 20
        reasons.append(f"Rasio serapan anggaran mendekati batas atas ({absorption:.1f}%).")
    else:
        reasons.append(f"Rasio serapan anggaran masih terkendali ({absorption:.1f}%).")

    if over_count > 0:
        score += min(25, over_count * 8)
        reasons.append(f"Terdapat {over_count} kategori dalam status Over Budget.")

    if anomaly_rate > 0:
        score += 20
        reasons.append(f"Detektor anomali menemukan {anomaly_count} sinyal pemeriksaan ({anomaly_rate:.1%} dari akun).")

    score = min(100, score)
    level = "Tinggi" if score >= 65 else ("Sedang" if score >= 35 else "Rendah")
    return {
        "score": score,
        "level": level,
        "anomaly_count": anomaly_count,
        "reasons": reasons,
    }
