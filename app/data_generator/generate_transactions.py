import random
from datetime import datetime, timedelta

import pandas as pd

# ----------------------------
# Load Data
# ----------------------------

customers = pd.read_csv("data/customers.csv")
merchants = pd.read_csv("data/merchants.csv")

# ----------------------------
# Configuration
# ----------------------------

NUM_TRANSACTIONS = 10000

devices = [
    "Mobile",
    "Laptop",
    "Tablet",
    "ATM",
    "VPN"
]

countries = [
    "USA",
    "Canada",
    "India",
    "UK",
    "Germany",
    "Australia",
    "France",
    "Japan"
]

transactions = []

# ----------------------------
# Generate Transactions
# ----------------------------

for i in range(1, NUM_TRANSACTIONS + 1):

    transaction_id = f"T{i:06d}"

    # Random sender
    sender = customers.sample(1).iloc[0]

    # Random receiver
    receiver = customers.sample(1).iloc[0]

    while sender["CustomerID"] == receiver["CustomerID"]:
        receiver = customers.sample(1).iloc[0]

    # Random merchant
    merchant = merchants.sample(1).iloc[0]

    # Transaction amount
    amount = random.randint(10, 20000)

    # Device
    device = random.choice(devices)

    # Transaction country
    transaction_country = random.choice(countries)

    # Random transaction time (last 30 days)
    transaction_time = (
        datetime.now()
        - timedelta(
            minutes=random.randint(0, 60 * 24 * 30)
        )
    )

    hour = transaction_time.hour

    # -----------------------------------
    # Fraud Rules
    # -----------------------------------

    fraud_score = 0

    # Rule 1
    if amount > 9000:
        fraud_score += 2

    # Rule 2
    if hour >= 0 and hour <= 5:
        fraud_score += 1

    # Rule 3
    if merchant["Category"] == "Cryptocurrency":
        fraud_score += 2

    # Rule 4
    if sender["RiskScore"] == "High":
        fraud_score += 2

    elif sender["RiskScore"] == "Medium":
        fraud_score += 1

    # Rule 5
    if amount > sender["Balance"] * 0.80:
        fraud_score += 2

    # Rule 6
    if transaction_country != sender["Country"]:
        fraud_score += 1

    # Rule 7
    if device == "VPN":
        fraud_score += 2

    # Final Label
    fraud = 1 if fraud_score >= 5 else 0

    # ----------------------------
    # Save Transaction
    # ----------------------------

    transactions.append({

        "TransactionID": transaction_id,

        "Sender": sender["CustomerID"],

        "Receiver": receiver["CustomerID"],

        "MerchantID": merchant["MerchantID"],

        "MerchantName": merchant["MerchantName"],

        "Category": merchant["Category"],

        "Amount": amount,

        "Device": device,

        "Country": transaction_country,

        "TransactionTime": transaction_time.strftime(
            "%Y-%m-%d %H:%M:%S"
        ),

        "Fraud": fraud

    })

# ----------------------------
# Save CSV
# ----------------------------

df = pd.DataFrame(transactions)

df.to_csv(
    "data/transactions.csv",
    index=False
)

print(df.head())

print()

print(f"Total Transactions : {len(df)}")

print(f"Fraud Transactions : {df['Fraud'].sum()}")

print(f"Normal Transactions : {len(df)-df['Fraud'].sum()}")

print("\ntransactions.csv Generated Successfully!")