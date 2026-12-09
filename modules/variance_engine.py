import pandas as pd


def load_uploaded_dataset(uploaded_file, sheet_name: str | None = None) -> tuple[pd.DataFrame, str]:
    name = uploaded_file.name.lower()
    if name.endswith(".xlsx"):
        df = pd.read_excel(uploaded_file, sheet_name=sheet_name)
        return df, f"{uploaded_file.name} • {sheet_name}"
    df = pd.read_csv(uploaded_file)
    return df, uploaded_file.name


def compute_variance_df(
    raw_df: pd.DataFrame,
    cat_col: str,
    budget_col: str,
    actual_col: str,
    threshold_pct: float,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "Category": raw_df[cat_col].astype(str).str.strip(),
            "Budget": pd.to_numeric(raw_df[budget_col], errors="coerce").fillna(0.0),
            "Actual": pd.to_numeric(raw_df[actual_col], errors="coerce").fillna(0.0),
        }
    )
    df = df[df["Category"] != ""].reset_index(drop=True)
    if df.empty:
        return df

    df["Variance"] = df["Actual"] - df["Budget"]
    df["Variance_Pct"] = df.apply(
        lambda r: ((r["Actual"] - r["Budget"]) / r["Budget"] * 100.0) if r["Budget"] != 0 else 0.0,
        axis=1,
    )
    df["Status"] = df["Variance"].apply(
        lambda v: "Over Budget" if v > 0 else ("Under Budget" if v < 0 else "On Budget")
    )
    df["Alert"] = df["Variance_Pct"].abs().apply(
        lambda pct: f"⚠️ > {threshold_pct:.0f}%" if pct > threshold_pct else "Normal"
    )
    return df


def filter_variance_df(
    df: pd.DataFrame,
    statuses: list[str],
    search_query: str,
) -> pd.DataFrame:
    out = df[df["Status"].isin(statuses)].copy() if statuses else df.iloc[0:0].copy()
    if search_query:
        out = out[out["Category"].str.lower().str.contains(search_query.strip().lower(), na=False)]
    return out


def calculate_summary(filtered_df: pd.DataFrame) -> dict:
    total_budget = float(filtered_df["Budget"].sum())
    total_actual = float(filtered_df["Actual"].sum())
    total_variance = total_actual - total_budget
    total_var_pct = (total_variance / total_budget * 100.0) if total_budget != 0 else 0.0
    absorption_rate = (total_actual / total_budget * 100.0) if total_budget != 0 else 0.0

    over_df = filtered_df[filtered_df["Status"] == "Over Budget"].sort_values("Variance", ascending=False)
    under_df = filtered_df[filtered_df["Status"] == "Under Budget"].sort_values("Variance", ascending=True)
    on_budget_count = int((filtered_df["Status"] == "On Budget").sum())
    alert_count = int((filtered_df["Alert"] != "Normal").sum())

    return {
        "total_budget": total_budget,
        "total_actual": total_actual,
        "total_variance": total_variance,
        "total_var_pct": total_var_pct,
        "absorption_rate": absorption_rate,
        "over_df": over_df,
        "under_df": under_df,
        "on_budget_count": on_budget_count,
        "alert_count": alert_count,
    }
