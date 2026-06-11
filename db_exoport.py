import sqlite3
import pandas as pd
db_path = "realitica.db"

conn = sqlite3.connect(db_path)

properties = pd.read_sql_query("SELECT * FROM properties;", conn)
properties.to_csv("properties.csv", index=False, encoding="utf-8-sig")

property_images = pd.read_sql_query(
    "SELECT * FROM property_images ORDER BY listing_id, position;",
    conn
)
property_images.to_csv("property_images.csv", index=False, encoding="utf-8-sig")

conn.close()

print("Export završen:")
print("- properties.csv")
print("- property_images.csv")