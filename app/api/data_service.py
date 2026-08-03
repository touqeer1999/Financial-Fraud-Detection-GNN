import pandas as pd

customers = pd.read_csv("data/customers.csv")


def get_customer(customer_id):

    customer = customers[
        customers["CustomerID"] == customer_id
    ]

    if customer.empty:
        return None

    return customer.iloc[0]