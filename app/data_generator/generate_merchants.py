import random
import pandas as pd

merchant_names = [
    ("Amazon", "Shopping"),
    ("Walmart", "Retail"),
    ("Apple", "Electronics"),
    ("Starbucks", "Food"),
    ("McDonald's", "Food"),
    ("Target", "Retail"),
    ("Costco", "Retail"),
    ("Best Buy", "Electronics"),
    ("Uber", "Transportation"),
    ("Netflix", "Entertainment"),
    ("Spotify", "Entertainment"),
    ("Airbnb", "Travel"),
    ("Expedia", "Travel"),
    ("Shell", "Fuel"),
    ("Chevron", "Fuel"),
    ("Binance", "Cryptocurrency"),
    ("Coinbase", "Cryptocurrency"),
    ("PayPal", "Financial"),
    ("Stripe", "Financial"),
    ("eBay", "Shopping")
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

merchants = []

for i in range(1, 101):

    name, category = random.choice(merchant_names)

    merchants.append({

        "MerchantID": f"M{i:04d}",

        "MerchantName": name,

        "Category": category,

        "Country": random.choice(countries)

    })

df = pd.DataFrame(merchants)

df.to_csv(
    "data/merchants.csv",
    index=False
)

print(df.head())

print("\n100 Merchants Generated Successfully!")