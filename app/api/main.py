from fastapi import FastAPI
import torch

from app.graph.pyg_dataset_v2 import load_graph_data
from app.model.gat_model import GAT
from app.model.config import GAT_MODEL_PATH

from app.database.customer_service import (
    get_customer,
    get_customer_index
)

from app.database.transaction_service import (
    get_transactions
)

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------

app = FastAPI(
    title="Financial Fraud Detection API",
    version="1.0"
)

# --------------------------------------------------
# Load Dataset
# --------------------------------------------------

data = load_graph_data()

# --------------------------------------------------
# Load Trained GAT Model
# --------------------------------------------------

model = GAT()

model.load_state_dict(
    torch.load(
        GAT_MODEL_PATH,
        map_location=torch.device("cpu")
    )
)

model.eval()

# --------------------------------------------------
# Home
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "Financial Fraud Detection API",
        "model": "Graph Attention Network (GAT)",
        "status": "Running"
    }


# --------------------------------------------------
# Predict Fraud
# --------------------------------------------------

@app.get("/predict/{customer_id}")
def predict(customer_id: str):

    customer = get_customer(customer_id)

    if customer is None:
        return {
            "error": "Customer not found"
        }

    customer_index = get_customer_index(customer_id)

    with torch.no_grad():

        output = model(data)

        probabilities = torch.softmax(
            output,
            dim=1
        )

        fraud_probability = probabilities[
            customer_index,
            1
        ].item()

        prediction = torch.argmax(
            probabilities,
            dim=1
        )

        predicted_class = int(
            prediction[customer_index]
        )

    return {

        "customer": customer,

        "prediction":
            "Fraud"
            if predicted_class == 1
            else "Normal",

        "fraud_probability":
            round(fraud_probability, 4)

    }


# --------------------------------------------------
# Customer Details
# --------------------------------------------------

@app.get("/customer/{customer_id}")
def customer(customer_id: str):

    customer = get_customer(customer_id)

    if customer is None:

        return {
            "error": "Customer not found"
        }

    return customer


# --------------------------------------------------
# Customer Transactions
# --------------------------------------------------

@app.get("/transactions/{customer_id}")
def transactions(customer_id: str):

    transactions = get_transactions(customer_id)

    return {
        "transactions": transactions
    }