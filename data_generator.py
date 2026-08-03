import random
import pandas as pd

random.seed(42)

customers=[]
for i in range(1,101):
    customers.append({
        "customer_id":i,
        "name":f"Customer_{i}",
        "account_balance":random.randint(1000,50000)
    })

pd.DataFrame(customers).to_csv("data/customers.csv",index=False)

transactions=[]
for i in range(1,501):
    sender=random.randint(1,100)
    receiver=random.randint(1,100)
    while receiver==sender:
        receiver=random.randint(1,100)
    amount=random.randint(10,10000)
    fraud=1 if amount>9000 else 0
    transactions.append({
        "transaction_id":i,
        "sender":sender,
        "receiver":receiver,
        "amount":amount,
        "fraud":fraud
    })

pd.DataFrame(transactions).to_csv("data/transactions.csv",index=False)

print("Generated customers.csv and transactions.csv")
