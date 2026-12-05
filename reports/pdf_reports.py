

from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    PageBreak
)


def create_pdf_report(
    portfolio_name,
    investment,
    holdings_records,
    risk_metrics,
    stress_results
):
    """Generate a professional PDF portfolio risk report."""

    output = BytesIO()

    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=0.55 * inch,
        leftMargin=0.55 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Title"],
        fontSize=20,
        leading=25,
        textColor=colors.HexColor("#163A5F"),
        spaceAfter=10
    )

    section_style = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        textColor=colors.HexColor("#163A5F"),
        spaceBefore=14,
        spaceAfter=8
    )

    story = []

    story.append(
        Paragraph(
            "Portfolio Risk Management Report",
            title_style
        )
    )

    story.append(
        Paragraph(
            f"Portfolio: {portfolio_name}",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            f"Report Date: {datetime.now().strftime('%d %B %Y')}",
            styles["Normal"]
        )
    )

    story.append(Spacer(1, 12))

    story.append(
        Paragraph("Portfolio Summary", section_style)
    )

    summary_data = [
        ["Metric", "Value"],
        ["Initial Investment", f"PKR {investment:,.2f}"],
        ["Market", "Pakistan Stock Exchange"],
        ["Currency", "PKR"]
    ]

    summary_table = Table(
        summary_data,
        colWidths=[2.6 * inch, 3.5 * inch]
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")
    ]))

    story.append(summary_table)

    story.append(
        Paragraph("Portfolio Holdings", section_style)
    )

    if holdings_records:
        headers = list(holdings_records[0].keys())

        holding_data = [headers]

        for record in holdings_records:
            holding_data.append([
                str(record.get(header, ""))
                for header in headers
            ])

        holding_table = Table(
            holding_data,
            repeatRows=1
        )

        holding_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6)
        ]))

        story.append(holding_table)
    else:
        story.append(
            Paragraph("No holdings available.", styles["Normal"])
        )

    story.append(
        Paragraph("Risk Analysis", section_style)
    )

    risk_data = [["Risk Metric", "Value"]]

    for metric, value in risk_metrics.items():
        risk_data.append([str(metric), str(value)])

    risk_table = Table(
        risk_data,
        colWidths=[3.0 * inch, 3.1 * inch]
    )

    risk_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 6)
    ]))

    story.append(risk_table)

    story.append(
        Paragraph("Stress Testing", section_style)
    )

    if stress_results:
        stress_headers = list(stress_results[0].keys())
        stress_data = [stress_headers]

        for record in stress_results:
            stress_data.append([
                str(record.get(header, ""))
                for header in stress_headers
            ])

        stress_table = Table(
            stress_data,
            repeatRows=1
        )

        stress_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#163A5F")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("PADDING", (0, 0), (-1, -1), 6)
        ]))

        story.append(stress_table)
    else:
        story.append(
            Paragraph("No stress test results available.", styles["Normal"])
        )

    story.append(Spacer(1, 18))

    story.append(
        Paragraph(
            "Disclaimer: This report is for educational and "
            "research purposes only. It is not financial advice "
            "or an instruction to buy or sell securities. "
            "Historical data and simulations do not guarantee "
            "future performance.",
            styles["Italic"]
        )
    )

    document.build(story)

    output.seek(0)

    return output.getvalue()
