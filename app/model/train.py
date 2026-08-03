import torch

from app.graph.pyg_dataset import load_graph_data
from app.model.gcn_model import GCN
from app.model.config import (
    LEARNING_RATE,
    EPOCHS,
    MODEL_PATH
)

# Load graph data
data = load_graph_data()

# Create model
model = GCN()

# Optimizer
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Loss Function
criterion = torch.nn.CrossEntropyLoss()

print("Training Started...\n")

for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    output = model(data)

    loss = criterion(
        output[data.train_mask],
        data.y[data.train_mask]
    )

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:

        print(
            f"Epoch {epoch:03d} | Loss = {loss.item():.4f}"
        )

print("\nTraining Completed!")

import os

os.makedirs("saved_model", exist_ok=True)

torch.save(
    model.state_dict(),
    MODEL_PATH
)
pred = output.argmax(dim=1)

correct = (
    pred[data.train_mask]
    == data.y[data.train_mask]
).sum()

accuracy = int(correct) / int(data.train_mask.sum())

print(
    f"Epoch {epoch:03d} | "
    f"Loss = {loss.item():.4f} | "
    f"Train Accuracy = {accuracy:.4f}"
)