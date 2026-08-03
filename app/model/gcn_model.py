import torch
import torch.nn.functional as F

from torch_geometric.nn import GCNConv

from app.model.config import (
    INPUT_FEATURES,
    HIDDEN_CHANNELS,
    OUTPUT_CLASSES
)


class GCN(torch.nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = GCNConv(
            INPUT_FEATURES,
            HIDDEN_CHANNELS
        )

        self.conv2 = GCNConv(
            HIDDEN_CHANNELS,
            OUTPUT_CLASSES
        )

    def forward(self, data):

        x = data.x
        edge_index = data.edge_index

        x = self.conv1(x, edge_index)

        x = F.relu(x)

        x = F.dropout(
            x,
            p=0.5,
            training=self.training
        )

        x = self.conv2(
            x,
            edge_index
        )

        return x