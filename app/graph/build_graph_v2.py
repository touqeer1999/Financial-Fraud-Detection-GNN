import pickle

import pandas as pd
import networkx as nx

# ----------------------------------
# Load CSV Files
# ----------------------------------

customers = pd.read_csv("data/customers.csv")

transactions = pd.read_csv("data/transactions.csv")

# ----------------------------------
# Create Directed Graph
# ----------------------------------

G = nx.DiGraph()

# ----------------------------------
# Add Customer Nodes
# ----------------------------------

for _, customer in customers.iterrows():

    G.add_node(

        customer["CustomerID"],

        Name=customer["Name"],

        Age=customer["Age"],

        Country=customer["Country"],

        AccountAge=customer["AccountAge"],

        Balance=customer["Balance"],

        RiskScore=customer["RiskScore"]

    )

# ----------------------------------
# Add Transaction Edges
# ----------------------------------

for _, tx in transactions.iterrows():

    G.add_edge(

        tx["Sender"],

        tx["Receiver"],

        TransactionID=tx["TransactionID"],

        Merchant=tx["MerchantName"],

        Category=tx["Category"],

        Amount=tx["Amount"],

        Device=tx["Device"],

        Country=tx["Country"],

        Time=tx["TransactionTime"],

        Fraud=tx["Fraud"]

    )

# ----------------------------------
# Save Graph
# ----------------------------------

with open(
    "app/graph/transaction_graph_v2.pkl",
    "wb"
) as f:

    pickle.dump(G, f)

# ----------------------------------
# Statistics
# ----------------------------------

print()

print("========== GRAPH INFORMATION ==========")

print()

print("Nodes :", G.number_of_nodes())

print("Edges :", G.number_of_edges())

print()

print("Average Degree :", round(

    sum(dict(G.degree()).values())

    /

    G.number_of_nodes(),

    2

))

print()

print("Density :", round(

    nx.density(G),

    4

))

print()

fraud_edges = sum(

    1

    for _, _, edge in G.edges(data=True)

    if edge["Fraud"] == 1

)

print("Fraud Transactions :", fraud_edges)

print()

print("Graph Saved Successfully!")