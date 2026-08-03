from app.graph.pyg_dataset_v2 import load_graph_data

data = load_graph_data()

print("\n========== DATASET ==========\n")

print(data)

print("\nNumber of Nodes :", data.num_nodes)

print("Number of Edges :", data.num_edges)

print("Number of Features :", data.num_node_features)

print("Number of Classes :", len(data.y.unique()))