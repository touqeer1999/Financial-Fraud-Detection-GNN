import torch
import torch.nn.functional as F

from app.graph.pyg_dataset import load_graph_data
from app.model.gat_model import GAT

from app.model.config import (
    LEARNING_RATE,
    WEIGHT_DECAY,
    EPOCHS,
    MODEL_PATH
)

# -----------------------------
# Load Graph Data
# -----------------------------
data = load_graph_data()

# -----------------------------
# Create Model
# -----------------------------
model = GAT()

# -----------------------------
# Optimizer
# -----------------------------
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("GAT Training Started...\n")

# -----------------------------
# Training Loop
# -----------------------------
for epoch in range(EPOCHS):

    model.train()

    optimizer.zero_grad()

    output = model(data)

    loss = F.cross_entropy(
        output[data.train_mask],
        data.y[data.train_mask]
    )

    loss.backward()

    optimizer.step()

    if epoch % 10 == 0:
        print(
            f"Epoch {epoch:03d} | Loss = {loss.item():.4f}"
        )

# -----------------------------
# Calculate Training Accuracy
# -----------------------------
model.eval()

with torch.no_grad():

    prediction = model(data).argmax(dim=1)

    train_correct = (
        prediction[data.train_mask]
        ==
        data.y[data.train_mask]
    ).sum()

    train_accuracy = (
        int(train_correct)
        /
        int(data.train_mask.sum())
    )

print("\nTraining Completed!")

print(
    f"Final Train Accuracy = {train_accuracy:.4f}"
)

# -----------------------------
# Save Model
# -----------------------------
torch.save(
    model.state_dict(),
    "saved_model/fraud_gat_model.pt"
)

print(
    "\nGAT Model Saved Successfully!"
)