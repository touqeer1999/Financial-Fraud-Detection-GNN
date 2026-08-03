import pandas as pd

from app.neo4j.neo4j_connection import driver

# -----------------------------
# Load Data
# -----------------------------

customers = pd.read_csv("data/customers.csv")

transactions = pd.read_csv("data/transactions.csv")

# -----------------------------
# Import Customers
# -----------------------------

with driver.session() as session:

    print("Importing Customers...")

    for _, row in customers.iterrows():

        session.run(
            """
            MERGE (c:Customer {
                customer_id:$id
            })

            SET
                c.name=$name,
                c.age=$age,
                c.country=$country,
                c.balance=$balance,
                c.risk_score=$risk
            """,

            id=row["CustomerID"],
            name=row["Name"],
            age=int(row["Age"]),
            country=row["Country"],
            balance=float(row["Balance"]),
            risk=row["RiskScore"]
        )

print("Customers Imported!")

# -----------------------------
# Import Transactions
# -----------------------------

with driver.session() as session:

    print("Importing Transactions...")

    for _, row in transactions.iterrows():

        session.run(
            """
            MATCH (a:Customer {
                customer_id:$sender
            })

            MATCH (b:Customer {
                customer_id:$receiver
            })

            MERGE (a)-[t:SENT {
                transaction_id:$tid
            }]->(b)

            SET
                t.amount=$amount,
                t.device=$device,
                t.country=$country,
                t.fraud=$fraud,
                t.category=$category,
                t.merchant=$merchant
            """,

            sender=row["Sender"],
            receiver=row["Receiver"],
            tid=row["TransactionID"],
            amount=float(row["Amount"]),
            device=row["Device"],
            country=row["Country"],
            fraud=bool(row["Fraud"]),
            category=row["Category"],
            merchant=row["MerchantName"]
        )

print("Transactions Imported!")

driver.close()

print("\nNeo4j Import Completed Successfully!")