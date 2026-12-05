
from database.db_connection import get_connection


def create_tables():
    """Create all application database tables."""

    connection = get_connection()

    try:
        connection.executescript("""

        CREATE TABLE IF NOT EXISTS users (

            user_id INTEGER PRIMARY KEY AUTOINCREMENT,

            full_name TEXT NOT NULL,

            email TEXT NOT NULL UNIQUE COLLATE NOCASE,

            password_hash TEXT NOT NULL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP

        );


        CREATE TABLE IF NOT EXISTS portfolios (

            portfolio_id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            portfolio_name TEXT NOT NULL,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(user_id)
            REFERENCES users(user_id)
            ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS portfolio_holdings (

            holding_id INTEGER PRIMARY KEY AUTOINCREMENT,

            portfolio_id INTEGER NOT NULL,

            stock_symbol TEXT NOT NULL,

            investment_amount REAL NOT NULL
            CHECK(investment_amount > 0),

            quantity REAL NOT NULL
            CHECK(quantity > 0),

            purchase_price REAL NOT NULL
            CHECK(purchase_price > 0),

            UNIQUE(portfolio_id, stock_symbol),

            FOREIGN KEY(portfolio_id)
            REFERENCES portfolios(portfolio_id)
            ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS simulation_history (

            simulation_id INTEGER PRIMARY KEY AUTOINCREMENT,

            portfolio_id INTEGER NOT NULL,

            confidence_level REAL NOT NULL,

            var_value REAL NOT NULL,

            expected_shortfall REAL NOT NULL,

            simulation_count INTEGER NOT NULL,

            horizon_days INTEGER DEFAULT 1,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            FOREIGN KEY(portfolio_id)
            REFERENCES portfolios(portfolio_id)
            ON DELETE CASCADE

        );


        CREATE TABLE IF NOT EXISTS password_reset_tokens (

            token_id INTEGER PRIMARY KEY AUTOINCREMENT,

            user_id INTEGER NOT NULL,

            token_hash TEXT NOT NULL,

            expires_at TIMESTAMP NOT NULL,

            used INTEGER DEFAULT 0,

            FOREIGN KEY(user_id)
            REFERENCES users(user_id)
            ON DELETE CASCADE

        );

        """)

        connection.commit()

    finally:
        connection.close()


def initialize_all():
    """Initialize database and create tables."""

    create_tables()
