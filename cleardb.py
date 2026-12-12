import sqlite3
conn = sqlite3.connect("credit_history.db", check_same_thread=False)
cur = conn.cursor()

# "assessments" is the app's current table; "history" is the one it used before.
for table in ("assessments", "history"):
    exists = cur.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    if exists:
        cur.execute(f"DELETE FROM {table}")
conn.commit()
print('cleared')
