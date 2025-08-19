import pandas as pd
import psycopg2
import os

DB_CONFIG = {
    "host": os.get_env("host"),
    "port": os.get_env("port"),
    "database": os.get_env("database"),
    "user": os.get_env("user"),
    "password":os.get_env("password")
}

CSV_FILE = "cosmetic.csv"

def connect_db():
    return psycopg2.connect(
        host=DB_CONFIG["host"],
        port=DB_CONFIG["port"],
        dbname=DB_CONFIG["database"],
        user=DB_CONFIG["user"],
        password=DB_CONFIG["password"]
    )

def insert_data(conn, df):
    with conn.cursor() as cur:
        for _, row in df.iterrows():
            cur.execute("""
                INSERT INTO sephora_products (
                    label, brand, name, price, rank,
                    ingredients, is_combination, is_dry, is_normal, is_oily, is_sensitive
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """, (
                row['Label'],
                row['brand'],
                row['name'],
                row['price'],
                row['rank'],
                row['ingredients'],
                bool(row['Combination']),
                bool(row['Dry']),
                bool(row['Normal']),
                bool(row['Oily']),
                bool(row['Sensitive']),
            ))
        conn.commit()

def main():
    df = pd.read_csv(CSV_FILE)
    print(f"Loaded {len(df)} rows from CSV.")

    conn = connect_db()
    insert_data(conn, df)
    conn.close()
    print("Data inserted into existing table successfully.")

if __name__ == "__main__":
    main()
