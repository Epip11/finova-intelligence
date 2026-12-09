from io import BytesIO
import re
import markdown
import pandas as pd


def build_excel_report(
    filtered_df: pd.DataFrame,
    anomaly_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    xai_df: pd.DataFrame,
    sim_df: pd.DataFrame,
    watermark: str,
) -> bytes:
    output = BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        filtered_df.to_excel(writer, sheet_name="Variance_Analysis", index=False)
        if not anomaly_df.empty:
            anomaly_df.to_excel(writer, sheet_name="Anomaly_Detection", index=False)
        if not forecast_df.empty:
            forecast_df.to_excel(writer, sheet_name="Financial_Forecast", index=False)
        if not xai_df.empty:
            xai_df.to_excel(writer, sheet_name="Explainable_AI", index=False)
        if not sim_df.empty:
            sim_df.to_excel(writer, sheet_name="Scenario_Simulation", index=False)

        meta_df = pd.DataFrame(
            [
                {"Field": "Platform", "Value": "FINOVA INTELLIGENCE"},
                {"Field": "Watermark", "Value": watermark},
                {"Field": "Total Rows Analyzed", "Value": len(filtered_df)},
            ]
        )
        meta_df.to_excel(writer, sheet_name="Metadata", index=False)

    return output.getvalue()


def _normalize_ai_markdown(text: str) -> str:
    s = text.replace("\u00a0", " ").replace("\u202f", " ")
    s = s.replace("\\pm", "+/-").replace("±", "+/-")
    # Hilangkan sisa tanda $ dari format math/LaTeX
    s = s.replace("$", "")
    # Rapikan tanda kutip sebelum/sesudah spasi yang berantakan
    s = re.sub(r'\s+"', ' "', s)
    s = re.sub(r'"\s+', '" ', s)
    s = re.sub(r"<br\s*/?>", " | ", s, flags=re.IGNORECASE)
    return s.strip()


def build_ai_pdf_report(commentary_text: str, source_label: str, watermark: str) -> bytes:
    from xhtml2pdf import pisa

    cleaned_md = _normalize_ai_markdown(commentary_text)
    body_html = markdown.markdown(
        cleaned_md,
        extensions=["tables", "fenced_code"],
    )

    html_doc = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8" />
        <style>
            @page {{
                size: A4;
                margin: 22mm 16mm 20mm 16mm;
                @frame header_frame {{
                    -pdf-frame-content: header_content;
                    top: 8mm;
                    left: 16mm;
                    right: 16mm;
                    height: 10mm;
                }}
                @frame footer_frame {{
                    -pdf-frame-content: footer_content;
                    bottom: 8mm;
                    left: 16mm;
                    right: 16mm;
                    height: 10mm;
                }}
            }}
            body {{
                font-family: Helvetica, Arial, sans-serif;
                font-size: 10pt;
                line-height: 1.45;
                color: #0F172A;
            }}
            #header_content {{
                font-size: 8.5pt;
                color: #0F766E;
                border-bottom: 1px solid #CBD5E1;
                padding-bottom: 3px;
            }}
            #footer_content {{
                font-size: 8pt;
                color: #64748B;
                border-top: 1px solid #E2E8F0;
                padding-top: 3px;
                text-align: center;
            }}
            .banner {{
                background-color: #0F766E;
                color: #FFFFFF;
                padding: 12px 14px;
                border-radius: 6px;
                margin-bottom: 14px;
            }}
            .banner-title {{
                font-size: 14pt;
                font-weight: bold;
                margin: 0 0 4px 0;
            }}
            .banner-meta {{
                font-size: 8.5pt;
                margin: 0;
            }}
            h1, h2, h3 {{
                color: #0F172A;
                margin-top: 14px;
                margin-bottom: 6px;
                page-break-after: avoid;
            }}
            h2 {{
                font-size: 12pt;
                color: #0F766E;
                border-bottom: 1px solid #E2E8F0;
                padding-bottom: 3px;
            }}
            h3 {{
                font-size: 10.5pt;
            }}
            p {{
                margin-top: 0;
                margin-bottom: 7px;
            }}
            ul, ol {{
                margin-top: 2px;
                margin-bottom: 8px;
                padding-left: 18px;
            }}
            li {{
                margin-bottom: 3px;
            }}
            table {{
                width: 100%;
                border-collapse: collapse;
                margin-top: 8px;
                margin-bottom: 12px;
                font-size: 8.8pt;
            }}
            th {{
                background-color: #F0FDFA;
                color: #0F172A;
                font-weight: bold;
                text-align: left;
                padding: 6px 8px;
                border: 1px solid #CBD5E1;
            }}
            td {{
                padding: 5px 8px;
                border: 1px solid #E2E8F0;
                vertical-align: top;
            }}
            tr:nth-child(even) td {{
                background-color: #F8FAFC;
            }}
        </style>
    </head>
    <body>
        <div id="header_content">
            FINOVA INTELLIGENCE — Ai Finova Executive Report &nbsp;|&nbsp; {watermark}
        </div>
        <div id="footer_content">
            Sumber Data: {source_label} &nbsp;|&nbsp; {watermark} &nbsp;|&nbsp; Hal. <pdf:pagenumber/> dari <pdf:pagecount/>
        </div>

        <div class="banner">
            <div class="banner-title">FINOVA INTELLIGENCE — AI FINOVA REPORT</div>
            <div class="banner-meta">Sumber Data: {source_label} &nbsp;•&nbsp; Watermark: {watermark}</div>
        </div>

        {body_html}
    </body>
    </html>
    """

    pdf_buffer = BytesIO()
    status = pisa.CreatePDF(src=html_doc, dest=pdf_buffer, encoding="utf-8")
    if status.err:
        raise RuntimeError("Gagal merender PDF dengan xhtml2pdf.")
    return pdf_buffer.getvalue()
