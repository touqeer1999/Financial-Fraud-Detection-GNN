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
from app.model.gat_model import GAT
from app.model.config import GAT_MODEL_PATH

data = load_graph_data()

model = GAT()

model.load_state_dict(
    torch.load(GAT_MODEL_PATH)
)

model.eval()

with torch.no_grad():

    out = model(data)

    pred = out.argmax(dim=1)

y_true = data.y[data.test_mask].cpu()

y_pred = pred[data.test_mask].cpu()

print("\n========== GAT MODEL EVALUATION ==========\n")

print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")

print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")

print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")

print(f"F1 Score : {f1_score(y_true, y_pred, zero_division=0):.4f}")

print("\nConfusion Matrix\n")

print(confusion_matrix(y_true, y_pred))

print("\nClassification Report\n")

print(classification_report(
    y_true,
    y_pred,
    zero_division=0
))