import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

GRID_COLOR = "#E2E8F0"
TEXT_MUTED = "#475569"


def make_absorption_donut(absorption_rate: float) -> go.Figure:
    capped = min(max(absorption_rate, 0.0), 100.0)
    fig = go.Figure(
        go.Pie(
            values=[capped, max(100.0 - capped, 0.0)],
            labels=["Terserap", "Sisa / Selisih"],
            hole=0.72,
            marker=dict(colors=["#134E4A", "#E2E8F0"]),
            textinfo="none",
        )
    )
    fig.add_annotation(
        text=f"<b>{absorption_rate:.1f}%</b>",
        x=0.5,
        y=0.5,
        font=dict(size=18, color="#0F172A"),
        showarrow=False,
    )
    fig.update_layout(
        height=195,
        margin=dict(l=5, r=5, t=5, b=5),
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def make_budget_vs_actual_bar(df: pd.DataFrame) -> go.Figure:
    melted = df.melt(id_vars="Category", value_vars=["Budget", "Actual"], var_name="Tipe", value_name="Nilai")
    fig = px.bar(
        melted,
        x="Category",
        y="Nilai",
        color="Tipe",
        barmode="group",
        color_discrete_map={"Budget": "#94A3B8", "Actual": "#134E4A"},
    )
    fig.update_layout(
        height=195,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MUTED, size=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, title=""),
        xaxis=dict(title="", showgrid=False),
        yaxis=dict(title="", gridcolor=GRID_COLOR),
    )
    return fig


def make_variance_delta_bar(df: pd.DataFrame) -> go.Figure:
    sorted_df = df.sort_values("Variance", ascending=True)
    fig = go.Figure(
        go.Bar(
            x=sorted_df["Variance"],
            y=sorted_df["Category"],
            orientation="h",
            marker=dict(color=["#E11D48" if v > 0 else "#10B981" for v in sorted_df["Variance"]]),
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=8, r=8, t=8, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MUTED, size=10),
        xaxis=dict(gridcolor=GRID_COLOR),
        yaxis=dict(showgrid=False),
    )
    return fig


def make_variance_pct_line(df: pd.DataFrame, threshold_pct: float) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df["Category"],
            y=df["Variance_Pct"],
            mode="lines+markers+text",
            text=[f"{v:+.1f}%" for v in df["Variance_Pct"]],
            textposition="top center",
            line=dict(color="#0D9488", width=3),
            marker=dict(
                size=9,
                color=["#E11D48" if abs(v) > threshold_pct else "#134E4A" for v in df["Variance_Pct"]],
            ),
        )
    )
    fig.add_hline(y=threshold_pct, line_dash="dash", line_color="#F59E0B", annotation_text=f"+{threshold_pct:.0f}%")
    fig.add_hline(y=-threshold_pct, line_dash="dash", line_color="#F59E0B", annotation_text=f"-{threshold_pct:.0f}%")
    fig.add_hline(y=0, line_color="#CBD5E1", line_width=1)
    fig.update_layout(
        height=230,
        margin=dict(l=8, r=8, t=18, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=TEXT_MUTED, size=10),
        xaxis=dict(showgrid=False),
        yaxis=dict(gridcolor=GRID_COLOR, ticksuffix="%"),
    )
    return fig
