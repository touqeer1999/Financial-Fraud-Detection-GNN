import pandas as pd
import networkx as nx
import pickle

df = pd.read_csv("data/transactions.csv")

G = nx.DiGraph()

for _, row in df.iterrows():
    G.add_node(row["sender"], customer_id=row["sender"])
    G.add_node(row["receiver"], customer_id=row["receiver"])
    G.add_edge(
        row["sender"],
        row["receiver"],
        amount=row["amount"],
        fraud=row["fraud"]
    )

print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())

with open("transaction_graph.pkl", "wb") as f:
    pickle.dump(G,f)

print("Graph saved.")
