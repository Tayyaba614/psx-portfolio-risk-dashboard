
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from mathematics.returns import (
    calculate_daily_returns,
    calculate_cumulative_returns,
    calculate_annualized_volatility
)

from mathematics.covariance import (
    calculate_correlation_matrix
)


def show_analytics(stock_data):
    st.title("Market Analytics")
    st.caption(
        "Historical analysis of selected Pakistan Stock Exchange stocks"
    )

    if not stock_data:
        st.warning("No stock data available.")
        return

    valid_data = {
        symbol: data
        for symbol, data in stock_data.items()
        if isinstance(data, pd.DataFrame)
        and not data.empty
        and "Close" in data.columns
    }

    if not valid_data:
        st.warning("No valid stock price data found.")
        return

    prices = pd.DataFrame()

    for symbol, data in valid_data.items():
        series = data.copy()

        if "Date" in series.columns:
            series["Date"] = pd.to_datetime(
                series["Date"], errors="coerce"
            )
            series = series.dropna(subset=["Date"])
            series = series.set_index("Date")

        series["Close"] = pd.to_numeric(
            series["Close"], errors="coerce"
        )

        prices[symbol] = series["Close"]

    prices = prices.sort_index().dropna(how="all")

    if prices.empty:
        st.warning("Could not create a price comparison.")
        return

    st.subheader("Stock Price Comparison")

    selected_stocks = st.multiselect(
        "Select stocks",
        options=list(prices.columns),
        default=list(prices.columns)
    )

    if not selected_stocks:
        st.info("Select at least one stock.")
        return

    selected_prices = prices[selected_stocks].dropna(how="all")

    normalized = (
        selected_prices / selected_prices.iloc[0]
    ) * 100

    normalized = normalized.dropna(how="all")

    fig = px.line(
        normalized,
        title="Normalized Stock Performance (Base = 100)",
        labels={
            "value": "Indexed Price",
            "index": "Date",
            "variable": "Stock"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Daily Returns")

    returns = calculate_daily_returns(
        selected_prices
    )

    if isinstance(returns, pd.Series):
        returns = returns.to_frame()

    returns = returns.dropna(how="all")

    if not returns.empty:
        fig = px.line(
            returns,
            title="Daily Stock Returns",
            labels={
                "value": "Daily Return",
                "index": "Date",
                "variable": "Stock"
            }
        )

        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Correlation Analysis")

    if len(selected_stocks) >= 2:
        correlation = calculate_correlation_matrix(
            returns.dropna()
        )

        fig = px.imshow(
            correlation,
            text_auto=".2f",
            aspect="auto",
            color_continuous_scale="RdBu",
            zmin=-1,
            zmax=1,
            title="Stock Return Correlation Matrix"
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Select at least two stocks for correlation analysis.")

    st.divider()

    st.subheader("Annualized Volatility")

    volatility_values = {}

    for symbol in returns.columns:
        volatility_values[symbol] = (
            calculate_annualized_volatility(
                returns[symbol]
            )
        )

    volatility_df = pd.DataFrame({
        "Stock": list(volatility_values.keys()),
        "Annualized Volatility": list(
            volatility_values.values()
        )
    })

    fig = px.bar(
        volatility_df,
        x="Stock",
        y="Annualized Volatility",
        title="Annualized Historical Volatility",
        text_auto=".2%"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    st.subheader("Historical Price Data")

    st.dataframe(
        selected_prices.tail(20),
        use_container_width=True
    )


