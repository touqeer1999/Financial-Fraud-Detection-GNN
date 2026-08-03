import pandas as pd
from sqlalchemy import text

from app.database.db import engine


def get_transactions(customer_id):

    query = text("""
        SELECT
            transaction_id,
            sender,
            receiver,
            merchant_name,
            category,
            amount,
            device,
            country,
            transaction_time,
            fraud
        FROM transactions
        WHERE sender = :customer_id
           OR receiver = :customer_id
        ORDER BY transaction_time DESC
    """)

    with engine.connect() as conn:

        df = pd.read_sql(
            query,
            conn,
            params={
                "customer_id": customer_id
            }
        )

    return df.to_dict(
        orient="records"
    )