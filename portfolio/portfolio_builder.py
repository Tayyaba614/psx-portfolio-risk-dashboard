
import pandas as pd

from database.db_connection import get_connection
from config import ALL_STOCKS
from data.data_collection import get_stock_data


def create_portfolio(user_id, portfolio_name):
    """Create a portfolio for a registered user."""

    portfolio_name = str(portfolio_name).strip()

    if not portfolio_name:
        return False, "Portfolio name is required."

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            INSERT INTO portfolios (user_id, portfolio_name)
            VALUES (?, ?)
            """,
            (user_id, portfolio_name)
        )
        connection.commit()
        return True, cursor.lastrowid

    except Exception as error:
        connection.rollback()
        return False, str(error)

    finally:
        connection.close()


def get_user_portfolios(user_id):
    """Return all portfolios belonging to a user."""

    connection = get_connection()

    try:
        return pd.read_sql_query(
            """
            SELECT portfolio_id, user_id, portfolio_name, created_at
            FROM portfolios
            WHERE user_id = ?
            ORDER BY portfolio_id DESC
            """,
            connection,
            params=(user_id,)
        )

    finally:
        connection.close()


def get_portfolio_holdings(portfolio_id):
    """Return all holdings in a portfolio."""

    connection = get_connection()

    try:
        return pd.read_sql_query(
            """
            SELECT
                holding_id,
                portfolio_id,
                stock_symbol,
                investment_amount,
                quantity,
                purchase_price
            FROM portfolio_holdings
            WHERE portfolio_id = ?
            ORDER BY stock_symbol
            """,
            connection,
            params=(portfolio_id,)
        )

    finally:
        connection.close()


def add_holding(portfolio_id, stock_symbol, investment_amount):
    """Add a PSX stock using its latest available historical price."""

    if not isinstance(stock_symbol, str):
        return False, "Invalid stock symbol."

    stock_symbol = stock_symbol.strip().upper()

    if stock_symbol not in ALL_STOCKS:
        return False, "This stock is not in the supported PSX list."

    try:
        investment_amount = float(investment_amount)
    except (TypeError, ValueError):
        return False, "Enter a valid investment amount."

    if pd.isna(investment_amount) or investment_amount <= 0:
        return False, "Investment must be greater than zero."

    connection = get_connection()

    try:
        stock_data = get_stock_data(stock_symbol)

        if stock_data is None or stock_data.empty:
            raise ValueError("No stock price data is available.")

        purchase_price = float(stock_data["Close"].iloc[-1])

        if pd.isna(purchase_price) or purchase_price <= 0:
            raise ValueError("Invalid stock purchase price.")

        quantity = investment_amount / purchase_price

        existing = connection.execute(
            """
            SELECT holding_id, investment_amount, quantity
            FROM portfolio_holdings
            WHERE portfolio_id = ? AND stock_symbol = ?
            """,
            (portfolio_id, stock_symbol)
        ).fetchone()

        if existing:
            new_investment = (
                float(existing["investment_amount"]) + investment_amount
            )
            new_quantity = float(existing["quantity"]) + quantity
            average_price = new_investment / new_quantity

            connection.execute(
                """
                UPDATE portfolio_holdings
                SET investment_amount = ?,
                    quantity = ?,
                    purchase_price = ?
                WHERE holding_id = ?
                """,
                (
                    new_investment,
                    new_quantity,
                    average_price,
                    existing["holding_id"]
                )
            )

        else:
            connection.execute(
                """
                INSERT INTO portfolio_holdings (
                    portfolio_id,
                    stock_symbol,
                    investment_amount,
                    quantity,
                    purchase_price
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    portfolio_id,
                    stock_symbol,
                    investment_amount,
                    quantity,
                    purchase_price
                )
            )

        connection.commit()
        return True, "Stock added to portfolio successfully."

    except Exception as error:
        connection.rollback()
        return False, str(error)

    finally:
        connection.close()


def delete_holding(holding_id, portfolio_id):
    """Delete a holding from the selected portfolio."""

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            DELETE FROM portfolio_holdings
            WHERE holding_id = ? AND portfolio_id = ?
            """,
            (holding_id, portfolio_id)
        )
        connection.commit()

        if cursor.rowcount == 0:
            return False, "Holding was not found."

        return True, "Holding removed successfully."

    except Exception as error:
        connection.rollback()
        return False, str(error)

    finally:
        connection.close()


def delete_portfolio(portfolio_id, user_id):
    """Delete a portfolio owned by the specified user."""

    connection = get_connection()

    try:
        cursor = connection.execute(
            """
            DELETE FROM portfolios
            WHERE portfolio_id = ? AND user_id = ?
            """,
            (portfolio_id, user_id)
        )
        connection.commit()

        if cursor.rowcount == 0:
            return False, "Portfolio was not found."

        return True, "Portfolio deleted successfully."

    except Exception as error:
        connection.rollback()
        return False, str(error)

    finally:
        connection.close()

