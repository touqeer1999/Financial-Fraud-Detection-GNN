import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from app.graph.pyg_dataset_v2 import load_graph_data
from app.model.gcn_model import GCN
from app.model.config import GCN_MODEL_PATH


# -----------------------------
# Load Dataset
# -----------------------------

data = load_graph_data()

# -----------------------------
# Load Model
# -----------------------------

model = GCN()

model.load_state_dict(
    torch.load(GCN_MODEL_PATH)
)

model.eval()

# -----------------------------
# Prediction
# -----------------------------

with torch.no_grad():

    out = model(data)

    pred = out.argmax(dim=1)

# -----------------------------
# Test Data
# -----------------------------

y_true = data.y[data.test_mask].cpu()

y_pred = pred[data.test_mask].cpu()

# -----------------------------
# Metrics
# -----------------------------

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

# -----------------------------
# Results
# -----------------------------

print("\n========== GCN MODEL EVALUATION ==========\n")

print(f"Accuracy : {accuracy:.4f}")

print(f"Precision: {precision:.4f}")

print(f"Recall   : {recall:.4f}")

print(f"F1 Score : {f1:.4f}")

print("\nConfusion Matrix\n")

print(confusion_matrix(
    y_true,
    y_pred
))

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))