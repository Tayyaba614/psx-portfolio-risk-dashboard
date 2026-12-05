import glob
import os
import sqlite3
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st

from mathematics.returns import (
    calculate_daily_returns,
    calculate_cumulative_returns,
    calculate_annualized_return,
    calculate_annualized_volatility,
    calculate_maximum_drawdown,
)
from mathematics.monte_carlo import simulate_portfolio_values
from mathematics.garch_model import (
    fit_garch_model,
    forecast_garch_volatility,
)
from risk.var import (
    historical_var,
    parametric_var,
    monte_carlo_var,
)
from risk.expected_shortfall import (
    historical_expected_shortfall,
    monte_carlo_expected_shortfall,
)
from risk.stress_testing import (
    DEFAULT_SCENARIOS,
    run_stress_test,
)
from risk.backtesting import backtest_var
from reports.pdf_reports import create_pdf_report
from reports.excel_reports import create_excel_report

try:
    from optimization import (
        optimize_portfolio,
        optimize_risk_parity,
        generate_efficient_frontier,
    )
except Exception:
    optimize_portfolio = None
    optimize_risk_parity = None
    generate_efficient_frontier = None


DB_PATH = "portfolio_risk.db"
DATA_DIR = "data"


def apply_professional_theme():
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #0b132b;
                color: #e2e8f0;
            }
            [data-testid="stSidebar"] {
                background-color: #070d1f;
                border-right: 1px solid #1e293b;
            }
            [data-testid="stSidebar"] * {
                color: #e2e8f0;
            }
            .block-container {
                padding-top: 1.6rem;
                padding-bottom: 2.2rem;
                max-width: 1320px;
            }
            .prm-header {
                background: linear-gradient(135deg, #111c44 0%, #1c2541 100%);
                color: #f8fafc;
                padding: 1.15rem 1.5rem;
                border-radius: 10px;
                border-left: 4px solid #38bdf8;
                border-top: 1px solid #24345c;
                border-right: 1px solid #24345c;
                border-bottom: 1px solid #24345c;
                margin-bottom: 1.1rem;
            }
            .prm-header h1 {
                font-size: 1.55rem;
                margin: 0 0 0.25rem 0;
                color: #f8fafc;
                font-weight: 700;
            }
            .prm-header p {
                margin: 0;
                color: #cbd5e1;
                font-size: 0.9rem;
            }
            [data-testid="stVerticalBlockBorderWrapper"] {
                background-color: #111c44;
                border-color: #24345c !important;
                border-radius: 10px;
            }
            [data-testid="stMetricValue"] {
                font-size: 1.35rem;
                font-weight: 700;
                color: #f8fafc;
            }
            [data-testid="stMetricLabel"] {
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #94a3b8;
            }
            h1, h2, h3, label, .stMarkdown p {
                color: #f1f5f9;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_banner(title, subtitle):
    st.markdown(
        f"""
        <div class="prm-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def init_db(db_path=DB_PATH):
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS portfolios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            initial_investment REAL NOT NULL,
            created_at TEXT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS simulation_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            portfolio_name TEXT,
            confidence_level REAL,
            horizon_days INTEGER,
            simulations INTEGER,
            hist_var REAL,
            mc_var REAL,
            hist_es REAL,
            mc_es REAL,
            created_at TEXT
        )
    """)
    conn.commit()
    conn.close()


@st.cache_data
def load_psx_data(data_dir=DATA_DIR):
    """Load PSX *_historical.csv files into a close-price DataFrame."""
    search_patterns = [
        os.path.join(data_dir, "*_historical.csv"),
        "*_historical.csv",
    ]
    files = []
    for pat in search_patterns:
        files.extend(glob.glob(pat))
    files = sorted(set(files))

    series_map = {}
    for path in files:
        ticker = os.path.basename(path).replace("_historical.csv", "").upper()
        df = pd.read_csv(path)
        date_col = next(
            (c for c in df.columns if c.lower() in ["date", "time", "timestamp"]),
            None,
        )
        price_col = next(
            (c for c in df.columns if c.lower() in ["close", "adj close", "price", "last"]),
            None,
        )
        if date_col and price_col:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.dropna(subset=[date_col]).sort_values(date_col)
            s = pd.to_numeric(df[price_col], errors="coerce")
            s.index = df[date_col]
            s = s[~s.index.duplicated(keep="last")].dropna()
            if not s.empty:
                series_map[ticker] = s

    if not series_map:
        return pd.DataFrame()

    prices_df = pd.DataFrame(series_map).sort_index().ffill().dropna(how="all")
    return prices_df


def run_portfolio_analysis(
    prices_df,
    weights_dict,
    portfolio_value,
    confidence_level=0.95,
    horizon_days=21,
    simulations=5000,
    random_seed=42,
):
    selected_cols = [c for c in weights_dict.keys() if c in prices_df.columns]
    sub_prices = prices_df[selected_cols].dropna(how="all").ffill().dropna()

    raw_w = np.array([weights_dict[c] for c in selected_cols], dtype=float)
    if raw_w.sum() <= 0:
        raw_w = np.repeat(1.0 / len(selected_cols), len(selected_cols))
    weights = raw_w / raw_w.sum()

    asset_returns = calculate_daily_returns(sub_prices).dropna()
    port_returns = (asset_returns @ weights).dropna()

    mean_daily = asset_returns.mean().to_numpy(dtype=float)
    cov_daily = asset_returns.cov().to_numpy(dtype=float)
    latest_prices = sub_prices.iloc[-1].to_numpy(dtype=float)

    sim_values = simulate_portfolio_values(
        initial_value=portfolio_value,
        mean_returns=mean_daily,
        covariance_matrix=cov_daily,
        weights=weights,
        simulations=simulations,
        horizon_days=horizon_days,
        random_seed=random_seed,
    )

    h_var = historical_var(port_returns, confidence_level, portfolio_value)
    p_var = parametric_var(port_returns, confidence_level, portfolio_value)
    mc_var = monte_carlo_var(sim_values, confidence_level, initial_value=portfolio_value)
    h_es = historical_expected_shortfall(port_returns, confidence_level, portfolio_value)
    mc_es = monte_carlo_expected_shortfall(sim_values, confidence_level, initial_value=portfolio_value)

    ann_ret = calculate_annualized_return(port_returns)
    ann_vol = calculate_annualized_volatility(port_returns)
    max_dd = calculate_maximum_drawdown(port_returns)

    stress_df = run_stress_test(portfolio_value, DEFAULT_SCENARIOS)

    rolling_win = min(252, max(30, len(port_returns) // 2)) if len(port_returns) > 35 else None
    backtest_res = (
        backtest_var(port_returns, confidence_level=confidence_level, rolling_window=rolling_win)
        if rolling_win
        else None
    )

    garch_summary = None
    try:
        garch_fit = fit_garch_model(port_returns, p=1, q=1)
        garch_summary = forecast_garch_volatility(garch_fit, horizon=horizon_days)
    except Exception:
        garch_summary = None

    return {
        "tickers": selected_cols,
        "weights": weights,
        "prices": sub_prices,
        "latest_prices": latest_prices,
        "asset_returns": asset_returns,
        "port_returns": port_returns,
        "mean_daily": mean_daily,
        "cov_daily": cov_daily,
        "sim_values": sim_values,
        "hist_var": h_var,
        "param_var": p_var,
        "mc_var": mc_var,
        "hist_es": h_es,
        "mc_es": mc_es,
        "ann_return": ann_ret,
        "ann_volatility": ann_vol,
        "max_drawdown": max_dd,
        "stress_df": stress_df,
        "backtest": backtest_res,
        "garch": garch_summary,
    }


def main():
    st.set_page_config(page_title="PSX Portfolio Risk & VaR Simulator", layout="wide")
    apply_professional_theme()
    init_db()

    if "analysis" not in st.session_state:
        st.session_state.analysis = None
    if "portfolio_name" not in st.session_state:
        st.session_state.portfolio_name = "PSX Core Equity Portfolio"
    if "portfolio_value" not in st.session_state:
        st.session_state.portfolio_value = 1_000_000.0

    prices_df = load_psx_data()

    st.sidebar.title("PSX Risk Desk")
    st.sidebar.caption("Stochastic Risk, VaR & Optimization")
    page = st.sidebar.radio(
        "Navigation",
        [
            "Overview",
            "My Portfolio",
            "Market Analytics",
            "Risk & VaR Simulator",
            "Optimization & Reports",
        ],
    )

    if prices_df.empty:
        st.warning(
            "Koi `*_historical.csv` file nahi mili. Apni PSX stocks ki CSV files `data/` folder mein rakhein."
        )
        return

    available_stocks = list(prices_df.columns)
    default_stocks = available_stocks[: min(10, len(available_stocks))]

    st.sidebar.markdown("---")
    st.sidebar.subheader("Simulation Parameters")
    conf_level = st.sidebar.slider("Confidence Level", 0.90, 0.99, 0.95, 0.01)
    horizon_days = st.sidebar.slider("Horizon (Trading Days)", 1, 126, 21)
    num_sims = st.sidebar.select_slider("Monte Carlo Paths", [2000, 5000, 10000], value=5000)

    if page == "Overview":
        render_banner(
            "Portfolio Risk & Value-at-Risk Simulator",
            "Correlated Brownian motion, Monte Carlo paths, GARCH volatility, VaR, Expected Shortfall, and stress testing for PSX equities.",
        )
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            with st.container(border=True):
                st.metric("Loaded PSX Stocks", len(available_stocks))
        with c2:
            with st.container(border=True):
                st.metric("Trading Days Covered", len(prices_df))
        with c3:
            with st.container(border=True):
                st.metric("Portfolio Value (PKR)", f"{st.session_state.portfolio_value:,.0f}")
        with c4:
            with st.container(border=True):
                st.metric("Engine Status", "Active" if st.session_state.analysis else "Ready")

        st.subheader("Historical Close Prices")
        st.line_chart(prices_df[default_stocks])

    elif page == "My Portfolio":
        render_banner(
            "Portfolio Construction & Weights",
            "Configure capital allocation across selected PSX equities and compute baseline risk metrics.",
        )
        with st.container(border=True):
            st.session_state.portfolio_name = st.text_input("Portfolio Name", st.session_state.portfolio_name)
            st.session_state.portfolio_value = st.number_input(
                "Initial Investment (PKR)",
                min_value=10000.0,
                value=float(st.session_state.portfolio_value),
                step=50000.0,
            )
            chosen = st.multiselect("Select PSX Stocks", available_stocks, default=default_stocks)
            if not chosen:
                st.error("Kam az kam aik stock select karein.")
                return

            equal_w = 1.0 / len(chosen)
            weights_dict = {}
            cols = st.columns(2)
            for idx, ticker in enumerate(chosen):
                with cols[idx % 2]:
                    weights_dict[ticker] = st.number_input(
                        f"{ticker} Weight", min_value=0.0, max_value=1.0, value=round(equal_w, 4), step=0.01
                    )

            if st.button("Run & Save Risk Analysis", type="primary"):
                res = run_portfolio_analysis(
                    prices_df=prices_df,
                    weights_dict=weights_dict,
                    portfolio_value=st.session_state.portfolio_value,
                    confidence_level=conf_level,
                    horizon_days=horizon_days,
                    simulations=num_sims,
                )
                st.session_state.analysis = res
                conn = sqlite3.connect(DB_PATH)
                conn.execute(
                    """INSERT INTO simulation_history
                       (portfolio_name, confidence_level, horizon_days, simulations, hist_var, mc_var, hist_es, mc_es, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        st.session_state.portfolio_name,
                        conf_level,
                        horizon_days,
                        num_sims,
                        res["hist_var"],
                        res["mc_var"],
                        res["hist_es"],
                        res["mc_es"],
                        datetime.now().isoformat(),
                    ),
                )
                conn.commit()
                conn.close()
                st.success("Analysis complete aur session mein save ho gaya hai. Ab kisi bhi tab par jayein.")

    elif page == "Market Analytics":
        render_banner(
            "PSX Market & Single-Stock Analytics",
            "Inspect multi-asset returns and correlation alongside single-equity performance and GARCH volatility.",
        )
        view_mode = st.radio(
            "Analysis Scope",
            ["Single Stock Deep-Dive", "Multi-Stock Comparison"],
            horizontal=True,
        )

        if view_mode == "Single Stock Deep-Dive":
            selected_stock = st.selectbox("Select PSX Stock", available_stocks)
            s_prices = prices_df[selected_stock].dropna()
            s_returns = calculate_daily_returns(s_prices).dropna()
            s_cum = calculate_cumulative_returns(s_returns)
            s_ann_ret = calculate_annualized_return(s_returns)
            s_ann_vol = calculate_annualized_volatility(s_returns)
            s_mdd = calculate_maximum_drawdown(s_returns)

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                with st.container(border=True):
                    st.metric("Latest Close (PKR)", f"{s_prices.iloc[-1]:,.2f}")
            with k2:
                with st.container(border=True):
                    st.metric("Annualized Return", f"{s_ann_ret:.2%}")
            with k3:
                with st.container(border=True):
                    st.metric("Annualized Volatility", f"{s_ann_vol:.2%}")
            with k4:
                with st.container(border=True):
                    st.metric("Max Drawdown", f"{s_mdd:.2%}")

            c_left, c_right = st.columns(2)
            with c_left:
                st.subheader(f"{selected_stock} Close Price")
                st.line_chart(s_prices)
            with c_right:
                st.subheader(f"{selected_stock} Cumulative Return")
                st.line_chart(s_cum)

            rolling_vol = (s_returns.rolling(21).std() * np.sqrt(252)).dropna()
            st.subheader(f"{selected_stock} Rolling 21-Day Annualized Volatility")
            st.line_chart(rolling_vol)

            try:
                g_fit = fit_garch_model(s_returns, p=1, q=1)
                g_fc = forecast_garch_volatility(g_fit, horizon=horizon_days)
                st.info(
                    f"**GARCH(1,1) {horizon_days}-Day Forecast ({selected_stock}):** "
                    f"Mean Annualized Volatility = **{g_fc['mean_annualized_volatility']:.2%}**"
                )
            except Exception:
                pass
        else:
            returns_df = calculate_daily_returns(prices_df[default_stocks]).dropna()
            cum_df = calculate_cumulative_returns(returns_df)
            st.subheader("Cumulative Returns")
            st.line_chart(cum_df)
            st.subheader("Correlation Matrix")
            st.dataframe(returns_df.corr().round(3), use_container_width=True)

    elif page == "Risk & VaR Simulator":
        render_banner(
            "Risk, VaR & Expected Shortfall Simulator",
            "Compare Historical, Parametric, and Monte Carlo VaR alongside Expected Shortfall, stress scenarios, and backtesting.",
        )
        analysis = st.session_state.analysis
        if analysis is None:
            analysis = run_portfolio_analysis(
                prices_df=prices_df,
                weights_dict={s: 1.0 / len(default_stocks) for s in default_stocks},
                portfolio_value=st.session_state.portfolio_value,
                confidence_level=conf_level,
                horizon_days=horizon_days,
                simulations=num_sims,
            )
            st.session_state.analysis = analysis

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            with st.container(border=True):
                st.metric("Historical VaR (PKR)", f"{analysis['hist_var']:,.2f}")
        with m2:
            with st.container(border=True):
                st.metric("Parametric VaR (PKR)", f"{analysis['param_var']:,.2f}")
        with m3:
            with st.container(border=True):
                st.metric("Monte Carlo VaR (PKR)", f"{analysis['mc_var']:,.2f}")
        with m4:
            with st.container(border=True):
                st.metric("Expected Shortfall ES (PKR)", f"{analysis['mc_es']:,.2f}")

        st.subheader("Simulated Terminal Portfolio Values")
        st.line_chart(pd.Series(analysis["sim_values"][:200], name="Simulated Value (PKR)"))

        st.subheader("Market Stress Testing")
        st.dataframe(analysis["stress_df"], use_container_width=True)

        if analysis["backtest"] is not None:
            st.subheader("Rolling VaR Backtesting")
            bt = analysis["backtest"]
            st.write(
                f"Exceptions: **{bt['exception_count']} / {bt['total_observations']}** "
                f"(Actual: {bt['exception_rate']:.2%}, Expected: {bt['expected_exception_rate']:.2%})"
            )
            st.line_chart(bt["results"][["VaR", "Actual_Loss"]])

    elif page == "Optimization & Reports":
        render_banner(
            "Portfolio Optimization & Executive Reports",
            "Compute Mean-Variance or Risk Parity weights and export PDF and Excel risk reports.",
        )
        analysis = st.session_state.analysis
        if analysis is None:
            st.info("Pehle 'My Portfolio' tab se analysis run karein.")
            return

        mean_s = pd.Series(analysis["mean_daily"], index=analysis["tickers"])
        cov_df = pd.DataFrame(analysis["cov_daily"], index=analysis["tickers"], columns=analysis["tickers"])

        if optimize_portfolio is not None:
            method = st.selectbox("Optimization Strategy", ["max_sharpe", "min_variance", "risk_parity"])
            rf_rate = st.number_input("Annual Risk-Free Rate", min_value=0.0, max_value=0.5, value=0.12, step=0.01)
            if method in ["max_sharpe", "min_variance"]:
                opt_res = optimize_portfolio(mean_s, cov_df, method=method, risk_free_rate=rf_rate)
                st.write(
                    f"Expected Return: **{opt_res['expected_return']:.2%}** | "
                    f"Volatility: **{opt_res['volatility']:.2%}** | "
                    f"Sharpe: **{opt_res['sharpe_ratio']:.2f}**"
                )
                st.dataframe(opt_res["weights"].rename("Optimal Weight"), use_container_width=True)
            elif optimize_risk_parity is not None:
                rp_res = optimize_risk_parity(cov_df)
                st.dataframe(rp_res["weights"].rename("Risk Parity Weight"), use_container_width=True)

        holdings_records = [
            {"Ticker": t, "Weight": round(float(w), 4), "Latest_Price_PKR": round(float(p), 2)}
            for t, w, p in zip(analysis["tickers"], analysis["weights"], analysis["latest_prices"])
        ]
        risk_metrics = {
            "Historical VaR (PKR)": f"{analysis['hist_var']:,.2f}",
            "Parametric VaR (PKR)": f"{analysis['param_var']:,.2f}",
            "Monte Carlo VaR (PKR)": f"{analysis['mc_var']:,.2f}",
            "Historical ES (PKR)": f"{analysis['hist_es']:,.2f}",
            "Monte Carlo ES (PKR)": f"{analysis['mc_es']:,.2f}",
            "Annualized Return": f"{analysis['ann_return']:.2%}",
            "Annualized Volatility": f"{analysis['ann_volatility']:.2%}",
            "Max Drawdown": f"{analysis['max_drawdown']:.2%}",
        }
        stress_records = analysis["stress_df"].to_dict(orient="records")
        summary_records = [
            {"Metric": "Portfolio Name", "Value": st.session_state.portfolio_name},
            {"Metric": "Initial Investment (PKR)", "Value": st.session_state.portfolio_value},
            {"Metric": "Confidence Level", "Value": conf_level},
            {"Metric": "Horizon Days", "Value": horizon_days},
        ]

        col_pdf, col_xl = st.columns(2)
        with col_pdf:
            pdf_bytes = create_pdf_report(
                portfolio_name=st.session_state.portfolio_name,
                investment=st.session_state.portfolio_value,
                holdings_records=holdings_records,
                risk_metrics=risk_metrics,
                stress_results=stress_records,
            )
            st.download_button("Download PDF Report", data=pdf_bytes, file_name="psx_risk_report.pdf", mime="application/pdf")

        with col_xl:
            xl_bytes = create_excel_report(
                summary_records=summary_records,
                holdings_records=holdings_records,
                risk_metrics=risk_metrics,
                stress_results=stress_records,
            )
            st.download_button(
                "Download Excel Report",
                data=xl_bytes,
                file_name="psx_risk_report.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )


if __name__ == "__main__":
    main()