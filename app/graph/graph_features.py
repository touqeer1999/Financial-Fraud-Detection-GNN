import pickle
import networkx as nx

with open("transaction_graph.pkl", "rb") as f:
    G = pickle.load(f)

print("===== Graph Statistics =====")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Density:", nx.density(G))

deg = dict(G.degree())
print("\nTop 10 Nodes by Degree")
for node, degree in sorted(deg.items(), key=lambda x:x[1], reverse=True)[:10]:
    print(node, degree)

centrality = nx.degree_centrality(G)
print("\nTop 5 Central Customers")
for node, score in sorted(centrality.items(), key=lambda x:x[1], reverse=True)[:5]:
    print(node, round(score,3))
