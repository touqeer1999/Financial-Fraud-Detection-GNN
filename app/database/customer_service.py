import pandas as pd
from sqlalchemy import text

from app.database.db import engine


def get_customer(customer_id):

    query = text("""
        SELECT *
        FROM customers
        WHERE customer_id = :customer_id
    """)

    with engine.connect() as conn:

        df = pd.read_sql(
            query,
            conn,
            params={
                "customer_id": customer_id
            }
        )

    if df.empty:
        return None

    return df.iloc[0].to_dict()


def get_customer_index(customer_id):

    query = text("""
        SELECT customer_id
        FROM customers
        ORDER BY customer_id
    """)

    with engine.connect() as conn:

        df = pd.read_sql(query, conn)

    matches = df.index[df["customer_id"] == customer_id]

    if len(matches) == 0:
        return None

    return int(matches[0])