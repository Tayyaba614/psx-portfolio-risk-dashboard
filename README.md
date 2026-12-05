
# Portfolio Risk Management and VaR Simulator

A Python and Streamlit based financial risk analysis application for
Pakistan Stock Exchange (PSX) historical stock data.

## Main Features

- User registration and login
- Portfolio creation and stock holdings
- Historical PSX stock price collection
- Five PSX sectors and thirty listed symbols
- Daily and annualized returns
- Historical and Parametric Value at Risk
- Expected Shortfall (CVaR)
- Monte Carlo portfolio simulation
- Brownian Motion and Geometric Brownian Motion
- GARCH volatility forecasting module
- Market stress testing
- VaR backtesting
- Portfolio optimization
- Risk parity allocation
- Correlation analysis
- Excel and PDF reports

## Technologies

- Python
- Streamlit
- Pandas and NumPy
- SciPy
- Plotly
- Yahoo Finance
- SQLite
- ARCH
- ReportLab
- OpenPyXL

## Installation

Open PowerShell in the project directory.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Application

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal.

## Run Tests

```powershell
python -m pytest tests -v
```

## Important Limitations

- Stock prices are obtained from Yahoo Finance when available.
- Historical data availability varies by PSX company.
- The application does not execute actual stock trades.
- Portfolio current values are estimates based on downloaded historical
  prices and the first available price in the selected data period.
- Simulations and optimization results are model estimates, not
  guaranteed future outcomes.
- The application is intended for educational and analytical purposes.
