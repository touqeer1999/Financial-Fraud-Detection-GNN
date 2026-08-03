import pandas as pd
from sqlalchemy import create_engine

# -------------------------------------
# PostgreSQL Connection
# -------------------------------------

engine = create_engine(
    "postgresql://touqeer@localhost/fraud_detection"
)

# -------------------------------------
# Import Customers
# -------------------------------------

customers = pd.read_csv("data/customers.csv")

customers.columns = [
    "customer_id",
    "name",
    "age",
    "country",
    "account_age",
    "balance",
    "risk_score"
]

customers.to_sql(
    "customers",
    engine,
    if_exists="append",
    index=False
)

print("✅ Customers Imported")

# -------------------------------------
# Import Merchants
# -------------------------------------

merchants = pd.read_csv("data/merchants.csv")

merchants.columns = [
    "merchant_id",
    "merchant_name",
    "category",
    "country"
]

merchants.to_sql(
    "merchants",
    engine,
    if_exists="append",
    index=False
)

print("✅ Merchants Imported")

# -------------------------------------
# Import Transactions
# -------------------------------------

transactions = pd.read_csv("data/transactions.csv")

transactions.columns = [
    "transaction_id",
    "sender",
    "receiver",
    "merchant_id",
    "merchant_name",
    "category",
    "amount",
    "device",
    "country",
    "transaction_time",
    "fraud"
]

# Convert transaction_time to datetime
transactions["transaction_time"] = pd.to_datetime(
    transactions["transaction_time"]
)

# Convert fraud column from 0/1 to False/True
transactions["fraud"] = transactions["fraud"].map({
    0: False,
    1: True
})

transactions.to_sql(
    "transactions",
    engine,
    if_exists="append",
    index=False,
    chunksize=500,
    method="multi"
)

print("✅ Transactions Imported")

print("\n🎉 Database Import Completed Successfully!")