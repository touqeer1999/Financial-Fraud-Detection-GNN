import torch
import torch.nn.functional as F

from app.graph.pyg_dataset_v2 import load_graph_data
from app.model.gcn_model import GCN
from app.model.config import (
    LEARNING_RATE,
    EPOCHS,
    WEIGHT_DECAY,
    GCN_MODEL_PATH
)

data = load_graph_data()

model = GCN()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("GCN Training Started...\n")

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    out = model(data)

    loss = F.cross_entropy(
        out[data.train_mask],
        data.y[data.train_mask]
    )

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:

        pred = out.argmax(dim=1)

        acc = (
            pred[data.train_mask]
            ==
            data.y[data.train_mask]
        ).float().mean()

        print(
            f"Epoch {epoch:03d} | "
            f"Loss = {loss:.4f} | "
            f"Train Accuracy = {acc:.4f}"
        )

torch.save(
    model.state_dict(),
    GCN_MODEL_PATH
)

print("\nTraining Completed!")

print("GCN Model Saved Successfully!")