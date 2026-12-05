

import streamlit as st
import pandas as pd
import plotly.express as px

from portfolio.portfolio_builder import (
    get_user_portfolios,
    get_portfolio_holdings
)


def show_overview(user):
    st.title("Portfolio Overview")
    st.caption("Your investment portfolio summary")

    portfolios = get_user_portfolios(user["user_id"])

    if portfolios.empty:
        st.info("You have not created any portfolio yet.")
        st.write("Go to My Portfolio to create your first portfolio.")
        return

    all_holdings = []

    for _, portfolio in portfolios.iterrows():
        holdings = get_portfolio_holdings(
            portfolio["portfolio_id"]
        )

        if not holdings.empty:
            holdings = holdings.copy()
            holdings["Portfolio_Name"] = portfolio["portfolio_name"]
            all_holdings.append(holdings)

    if not all_holdings:
        st.info("Your portfolios do not contain any stocks yet.")
        return

    holdings_df = pd.concat(all_holdings, ignore_index=True)

    total_investment = float(
        holdings_df["investment_amount"].sum()
    )

    total_portfolios = len(portfolios)
    total_stocks = holdings_df["stock_symbol"].nunique()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Investment",
        f"PKR {total_investment:,.2f}"
    )

    col2.metric(
        "Total Portfolios",
        total_portfolios
    )

    col3.metric(
        "Unique Stocks",
        total_stocks
    )

    st.divider()

    st.subheader("Investment Distribution")

    distribution = (
        holdings_df.groupby("stock_symbol")["investment_amount"]
        .sum()
        .reset_index()
    )

    distribution.columns = ["Stock", "Investment"]

    fig = px.pie(
        distribution,
        names="Stock",
        values="Investment",
        hole=0.45,
        title="Portfolio Allocation"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Portfolio Holdings")

    display_df = holdings_df[
        [
            "Portfolio_Name",
            "stock_symbol",
            "investment_amount"
        ]
    ].copy()

    display_df.columns = [
        "Portfolio",
        "Stock",
        "Investment (PKR)"
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Your Portfolios")

    portfolio_display = portfolios[
        ["portfolio_id", "portfolio_name", "created_at"]
    ].copy()

    portfolio_display.columns = [
        "Portfolio ID",
        "Portfolio Name",
        "Created At"
    ]

    st.dataframe(
        portfolio_display,
        use_container_width=True,
        hide_index=True
    )
