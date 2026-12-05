

from io import BytesIO
import pandas as pd


def create_excel_report(
    summary_records,
    holdings_records,
    risk_metrics,
    stress_results
):
    """Create a multi-sheet Excel portfolio risk report."""

    output = BytesIO()

    summary_df = pd.DataFrame(summary_records)
    holdings_df = pd.DataFrame(holdings_records)
    risk_df = pd.DataFrame(
        list(risk_metrics.items()),
        columns=["Risk Metric", "Value"]
    )
    stress_df = pd.DataFrame(stress_results)

    with pd.ExcelWriter(
        output,
        engine="openpyxl"
    ) as writer:

        summary_df.to_excel(
            writer,
            sheet_name="Portfolio Summary",
            index=False
        )

        holdings_df.to_excel(
            writer,
            sheet_name="Holdings",
            index=False
        )

        risk_df.to_excel(
            writer,
            sheet_name="Risk Analysis",
            index=False
        )

        stress_df.to_excel(
            writer,
            sheet_name="Stress Testing",
            index=False
        )

        for worksheet in writer.book.worksheets:
            worksheet.freeze_panes = "A2"
            worksheet.auto_filter.ref = (
                worksheet.dimensions
            )

            for column_cells in worksheet.columns:
                max_length = max(
                    len(str(cell.value or ""))
                    for cell in column_cells
                )

                column_letter = column_cells[0].column_letter

                worksheet.column_dimensions[
                    column_letter
                ].width = min(max_length + 3, 35)

    output.seek(0)

    return output.getvalue()
