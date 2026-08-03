import random
import pandas as pd

from faker import Faker

fake = Faker()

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

risk_levels = [
    "Low",
    "Medium",
    "High"
]

customers = []

for i in range(1, 1001):

    customer_id = f"C{i:04d}"

    name = fake.name()

    age = random.randint(18, 80)

    country = random.choice(countries)

    account_age = random.randint(1, 20)

    balance = random.randint(500, 100000)

    risk = random.choices(
        risk_levels,
        weights=[70, 20, 10],
        k=1
    )[0]

    customers.append({

        "CustomerID": customer_id,

        "Name": name,

        "Age": age,

        "Country": country,

        "AccountAge": account_age,

        "Balance": balance,

        "RiskScore": risk

    })

df = pd.DataFrame(customers)

df.to_csv(
    "data/customers.csv",
    index=False
)

print(df.head())

print("\n1000 Customers Generated Successfully!")