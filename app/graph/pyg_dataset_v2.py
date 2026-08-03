import pickle
import torch
import pandas as pd
from sklearn.preprocessing import StandardScaler

from torch_geometric.data import Data


def load_graph_data():

    # ----------------------------
    # Load Graph
    # ----------------------------
    with open("app/graph/transaction_graph_v2.pkl", "rb") as f:
        G = pickle.load(f)

    # ----------------------------
    # Load Features
    # ----------------------------
    features_df = pd.read_csv("data/customer_features.csv")

    # ----------------------------
    # Create Node Mapping
    # ----------------------------
    node_mapping = {
        node: idx
        for idx, node in enumerate(G.nodes())
    }

    # ----------------------------
    # Build Feature Matrix (x)
    # ----------------------------
    feature_columns = [
        "Age",
        "Balance",
        "AccountAge",
        "RiskScore",
        "TotalSent",
        "TotalReceived",
        "TransactionCount",
        "FraudTransactions",
        "AverageAmount",
        "MaximumAmount",
        "MinimumAmount",
        "VPNTransactions",
        "CryptoTransactions",
        "NightTransactions",
        "InternationalTransactions",
        "InDegree",
        "OutDegree",
        "Degree"
    ]

    # ----------------------------
    # Normalize Features
    # ----------------------------

    scaler = StandardScaler()

    x = scaler.fit_transform(
        features_df[feature_columns]
    )

    x = torch.tensor(
        x,
        dtype=torch.float
    )

    # ----------------------------
    # Labels (y)
    # ----------------------------
    # ---------------------------------
    # Better Fraud Labels
    # ---------------------------------

    y = torch.tensor(

        (
                features_df["FraudTransactions"] >= 3
        ).astype(int).values,

        dtype=torch.long

    )
    # ----------------------------
    # Build Edge Index
    # ----------------------------
    edge_list = []

    for source, target in G.edges():

        edge_list.append([
            node_mapping[source],
            node_mapping[target]
        ])

    edge_index = torch.tensor(
        edge_list,
        dtype=torch.long
    ).t().contiguous()

    # ----------------------------
    # Train/Test Split
    # ----------------------------
    num_nodes = len(features_df)

    train_size = int(0.8 * num_nodes)
    val_size = int(0.1 * num_nodes)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[:train_size] = True

    val_mask[
        train_size:
        train_size + val_size
    ] = True

    test_mask[
        train_size + val_size:
    ] = True

    # ----------------------------
    # Create PyG Data Object
    # ----------------------------
    data = Data(

        x=x,

        edge_index=edge_index,

        y=y,

        train_mask=train_mask,

        val_mask=val_mask,

        test_mask=test_mask

    )

    return data