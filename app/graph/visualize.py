import pickle
import matplotlib.pyplot as plt
import networkx as nx

with open("graph/transaction_graph.pkl","rb") as f:
    G=pickle.load(f)

plt.figure(figsize=(10,8))
pos = nx.spring_layout(G, seed=42)
nx.draw_networkx_nodes(G,pos,node_size=400)
nx.draw_networkx_edges(G,pos,arrows=True,alpha=0.5)
nx.draw_networkx_labels(G,pos,font_size=8)
plt.title("Customer Transaction Network")
plt.axis("off")
plt.show()
