import pickle
import torch
from torch_geometric.data import Data

with open("transaction_graph.pkl", "rb") as f:
    G=pickle.load(f)

mapping={n:i for i,n in enumerate(G.nodes())}

edges=[]
for u,v in G.edges():
    edges.append([mapping[u],mapping[v]])

edge_index=torch.tensor(edges,dtype=torch.long).t().contiguous()

features=[]
labels=[]

for node in G.nodes():
    features.append([
        G.in_degree(node),
        G.out_degree(node),
        G.degree(node)
    ])

    fraud=0
    for _,_,d in G.edges(node,data=True):
        if d["fraud"]==1:
            fraud=1
            break
    labels.append(fraud)

x=torch.tensor(features,dtype=torch.float)
y=torch.tensor(labels,dtype=torch.long)

data=Data(x=x,edge_index=edge_index,y=y)

print(data)
print("Node Features Shape:",x.shape)
print("Edge Index Shape:",edge_index.shape)
print("Labels Shape:",y.shape)
