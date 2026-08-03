import pickle
import random

import torch
from torch_geometric.data import Data

from app.model.config import (
    TRAIN_RATIO,
    VALIDATION_RATIO,
    RANDOM_SEED
)


def load_graph_data():

    with open("app/graph/graph/transaction_graph.pkl", "rb") as f:
        G = pickle.load(f)

    # -----------------------------
    # Create node mapping
    # -----------------------------
    mapping = {node: i for i, node in enumerate(G.nodes())}

    # -----------------------------
    # Create edge index
    # -----------------------------
    edges = []

    for u, v in G.edges():
        edges.append([mapping[u], mapping[v]])

    edge_index = (
        torch.tensor(edges, dtype=torch.long)
        .t()
        .contiguous()
    )

    # -----------------------------
    # Node Features & Labels
    # -----------------------------
    features = []
    labels = []

    for node in G.nodes():

        features = []
        labels = []

        for node in G.nodes():

            sent_amount = 0
            received_amount = 0

            max_transaction = 0
            min_transaction = float("inf")

            total_transactions = 0

            fraud_transactions = 0

            # Outgoing Transactions
            for _, v, edge in G.out_edges(node, data=True):

                amount = edge["amount"]

                sent_amount += amount

                max_transaction = max(max_transaction, amount)

                min_transaction = min(min_transaction, amount)

                total_transactions += 1

                if edge["fraud"] == 1:
                    fraud_transactions += 1

            # Incoming Transactions
            for u, _, edge in G.in_edges(node, data=True):

                amount = edge["amount"]

                received_amount += amount

                max_transaction = max(max_transaction, amount)

                min_transaction = min(min_transaction, amount)

                total_transactions += 1

                if edge["fraud"] == 1:
                    fraud_transactions += 1

            if total_transactions == 0:

                average_amount = 0
                min_transaction = 0

            else:

                average_amount = (
                                         sent_amount + received_amount
                                 ) / total_transactions

            features.append([

                sent_amount,

                received_amount,

                average_amount,

                max_transaction,

                min_transaction,

                total_transactions,

                fraud_transactions,

                G.in_degree(node),

                G.out_degree(node),

                G.degree(node)

            ])

            labels.append(
                1 if fraud_transactions > 0 else 0
            )

    x = torch.tensor(features, dtype=torch.float)
    y = torch.tensor(labels, dtype=torch.long)

    # -----------------------------
    # Train / Validation / Test Split
    # -----------------------------
    num_nodes = len(G.nodes())

    random.seed(RANDOM_SEED)

    indices = list(range(num_nodes))
    random.shuffle(indices)

    train_size = int(TRAIN_RATIO * num_nodes)
    val_size = int(VALIDATION_RATIO * num_nodes)

    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    train_mask[train_indices] = True
    val_mask[val_indices] = True
    test_mask[test_indices] = True

    # -----------------------------
    # Build PyG Data Object
    # -----------------------------
    data = Data(
        x=x,
        edge_index=edge_index,
        y=y
    )

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask

    return data