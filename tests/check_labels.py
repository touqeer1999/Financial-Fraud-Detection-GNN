from app.graph.pyg_dataset_v2 import load_graph_data

data = load_graph_data()

fraud = int(data.y.sum())

normal = len(data.y) - fraud

print()

print("Normal Customers :", normal)

print("Fraud Customers :", fraud)