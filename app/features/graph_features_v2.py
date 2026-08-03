import pickle
import pandas as pd

# ------------------------------------
# Load Graph
# ------------------------------------

with open("app/graph/transaction_graph_v2.pkl", "rb") as f:
    G = pickle.load(f)

# ------------------------------------
# Load Customers
# ------------------------------------

customers = pd.read_csv("data/customers.csv")

# ------------------------------------
# Feature List
# ------------------------------------

features = []

# ------------------------------------
# Calculate Features
# ------------------------------------

for _, customer in customers.iterrows():

    customer_id = customer["CustomerID"]

    outgoing_edges = list(G.out_edges(customer_id, data=True))
    incoming_edges = list(G.in_edges(customer_id, data=True))

    total_sent = sum(edge[2]["Amount"] for edge in outgoing_edges)

    total_received = sum(edge[2]["Amount"] for edge in incoming_edges)

    transaction_count = len(outgoing_edges) + len(incoming_edges)

    fraud_count = sum(
        edge[2]["Fraud"] for edge in outgoing_edges
    )

    avg_amount = (
        total_sent / len(outgoing_edges)
        if len(outgoing_edges) > 0
        else 0
    )

    max_amount = max(
        [edge[2]["Amount"] for edge in outgoing_edges],
        default=0
    )

    min_amount = min(
        [edge[2]["Amount"] for edge in outgoing_edges],
        default=0
    )

    vpn_transactions = sum(
        1
        for edge in outgoing_edges
        if edge[2]["Device"] == "VPN"
    )

    crypto_transactions = sum(
        1
        for edge in outgoing_edges
        if edge[2]["Category"] == "Cryptocurrency"
    )

    night_transactions = sum(
        1
        for edge in outgoing_edges
        if int(edge[2]["Time"][11:13]) <= 5
    )

    international_transactions = sum(
        1
        for edge in outgoing_edges
        if edge[2]["Country"] != customer["Country"]
    )

    in_degree = G.in_degree(customer_id)

    out_degree = G.out_degree(customer_id)

    degree = G.degree(customer_id)

    features.append({

        "CustomerID": customer_id,

        "Age": customer["Age"],

        "Balance": customer["Balance"],

        "AccountAge": customer["AccountAge"],

        "RiskScore":
            2 if customer["RiskScore"] == "High"
            else 1 if customer["RiskScore"] == "Medium"
            else 0,

        "TotalSent": total_sent,

        "TotalReceived": total_received,

        "TransactionCount": transaction_count,

        "FraudTransactions": fraud_count,

        "AverageAmount": avg_amount,

        "MaximumAmount": max_amount,

        "MinimumAmount": min_amount,

        "VPNTransactions": vpn_transactions,

        "CryptoTransactions": crypto_transactions,

        "NightTransactions": night_transactions,

        "InternationalTransactions": international_transactions,

        "InDegree": in_degree,

        "OutDegree": out_degree,

        "Degree": degree

    })

# ------------------------------------
# Save Features
# ------------------------------------

feature_df = pd.DataFrame(features)

feature_df.to_csv(
    "data/customer_features.csv",
    index=False
)

print(feature_df.head())

print()

print("Customer Features Generated Successfully!")