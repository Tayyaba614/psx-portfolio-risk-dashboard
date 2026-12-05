
import sqlite3
import bcrypt
from pathlib import Path
from getpass import getpass

DB_PATH = Path(__file__).parent / "database" / "portfolio_risk.db"

print("Database:", DB_PATH)
print("Database exists:", DB_PATH.exists())

email = input("Enter your registered email: ").strip().lower()
password = getpass("Enter your existing password: ")

connection = sqlite3.connect(DB_PATH)
connection.row_factory = sqlite3.Row

user = connection.execute(
    "SELECT email, password_hash FROM users WHERE LOWER(email) = ?",
    (email,)
).fetchone()

connection.close()

if user is None:
    print("RESULT: Account not found in this database.")
else:
    stored_hash = user["password_hash"]

    if isinstance(stored_hash, str):
        stored_hash = stored_hash.encode("utf-8")

    try:
        if bcrypt.checkpw(password.encode("utf-8"), stored_hash):
            print("RESULT: Password is correct.")
        else:
            print("RESULT: Password does not match.")
    except Exception as error:
        print("HASH ERROR:", error)
