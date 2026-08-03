import torch
import torch.nn.functional as F

from torch_geometric.nn import GATConv

from app.model.config import (
    INPUT_FEATURES,
    HIDDEN_CHANNELS,
    OUTPUT_CLASSES,
    DROPOUT,
    ATTENTION_HEADS
)


class GAT(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.gat1 = GATConv(
            INPUT_FEATURES,
            HIDDEN_CHANNELS,
            heads=ATTENTION_HEADS,
            dropout=DROPOUT
        )

        self.gat2 = GATConv(
            HIDDEN_CHANNELS * ATTENTION_HEADS,
            OUTPUT_CLASSES,
            heads=1,
            concat=False,
            dropout=DROPOUT
        )

    def forward(self, data):

        x = data.x
        edge_index = data.edge_index

        x = self.gat1(x, edge_index)

        x = F.elu(x)

        x = F.dropout(
            x,
            p=DROPOUT,
            training=self.training
        )

        x = self.gat2(x, edge_index)

        return x