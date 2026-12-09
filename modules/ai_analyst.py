import os
import pandas as pd
from groq import Groq


def get_available_groq_models(api_key: str) -> list[str]:
    client = Groq(api_key=api_key)
    models_resp = client.models.list()
    excluded_keywords = ("whisper", "tts", "guard", "safeguard", "embed")
    available = [
        m.id
        for m in models_resp.data
        if not any(kw in m.id.lower() for kw in excluded_keywords)
    ]

    preferred_order = [
        "llama-3.1-8b-instant",
        "meta-llama/llama-4-scout-17b-16e-instruct",
        "qwen/qwen3-32b",
        "openai/gpt-oss-20b",
        "openai/gpt-oss-120b",
    ]
    ordered = [m for m in preferred_order if m in available]
    remaining = sorted(m for m in available if m not in ordered)
    return ordered + remaining


def _dataframe_to_prompt_text(df: pd.DataFrame, max_rows: int = 35) -> str:
    subset = df.head(max_rows)
    try:
        return subset.to_markdown(index=False)
    except Exception:
        return subset.to_string(index=False)


def generate_executive_commentary(
    api_key: str,
    model_name: str,
    language: str,
    source_label: str,
    summary: dict,
    filtered_df: pd.DataFrame,
    threshold_pct: float,
    extra_context: str = "",
    watermark: str = "Aiko Adonia Pardika & Rika Afriant",
) -> str:
    client = Groq(api_key=api_key)

    cols_wanted = [c for c in ["Category", "Budget", "Actual", "Variance", "Variance_Pct", "Status", "Alert"] if c in filtered_df.columns]
    table_text = _dataframe_to_prompt_text(filtered_df[cols_wanted] if cols_wanted else filtered_df)

    prompt = (
        f"Kamu adalah AI Finance Copilot untuk FINOVA INTELLIGENCE (watermark: {watermark}). "
        f"Susun analisis eksekutif varians anggaran dalam bahasa: {language}. "
        f"Gunakan hanya angka dari ringkasan di bawah ini tanpa mengarang nominal baru.\n\n"
        f"Sumber Data: {source_label}\n"
        f"Ambang Varians: ±{threshold_pct:.0f}%\n"
        f"Total Budget: {summary.get('total_budget', 0.0):,.2f}\n"
        f"Total Actual: {summary.get('total_actual', 0.0):,.2f}\n"
        f"Total Variance: {summary.get('total_variance', 0.0):+,.2f} ({summary.get('total_var_pct', 0.0):+.2f}%)\n"
        f"Rasio Serapan: {summary.get('absorption_rate', 0.0):.1f}%\n"
        f"Konteks Tambahan: {extra_context or '-'}\n\n"
        f"Rincian Data:\n{table_text}"
    )

    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.25,
    )
    return completion.choices[0].message.content
