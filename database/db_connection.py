
import sqlite3
from config import DB_PATH


def get_connection():
    """Create a safe SQLite database connection."""

    connection = sqlite3.connect(
        str(DB_PATH),
        timeout=30,
        check_same_thread=False
    )

    connection.row_factory = sqlite3.Row

    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA busy_timeout = 30000")

    return connection


def initialize_database():
    """Create database directory and verify connection."""

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    connection = get_connection()

    try:
        connection.execute("SELECT 1")
        connection.commit()
    finally:
        connection.close()
