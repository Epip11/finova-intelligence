import numpy as np
import pandas as pd


def run_budget_simulation(df: pd.DataFrame, budget_adj_pct: float, actual_adj_pct: float) -> tuple[pd.DataFrame, dict]:
    sim_df = df[["Category", "Budget", "Actual"]].copy()
    sim_df["Sim_Budget"] = sim_df["Budget"] * (1.0 + budget_adj_pct / 100.0)
    sim_df["Sim_Actual"] = sim_df["Actual"] * (1.0 + actual_adj_pct / 100.0)
    sim_df["Sim_Variance"] = sim_df["Sim_Actual"] - sim_df["Sim_Budget"]
    sim_df["Sim_Variance_Pct"] = np.where(
        sim_df["Sim_Budget"] != 0,
        (sim_df["Sim_Variance"] / sim_df["Sim_Budget"]) * 100.0,
        0.0,
    )
    sim_df["Sim_Status"] = np.where(
        sim_df["Sim_Variance"] > 0,
        "Over Budget",
        np.where(sim_df["Sim_Variance"] < 0, "Under Budget", "On Budget"),
    )

    sim_budget_total = float(sim_df["Sim_Budget"].sum())
    sim_actual_total = float(sim_df["Sim_Actual"].sum())
    sim_var_total = sim_actual_total - sim_budget_total

    metrics = {
        "sim_budget": sim_budget_total,
        "sim_actual": sim_actual_total,
        "sim_variance": sim_var_total,
        "sim_over_count": int((sim_df["Sim_Status"] == "Over Budget").sum()),
    }
    return sim_df, metrics
