# 💳 Financial Fraud Detection using Graph Neural Networks (GCN & GAT)

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-red)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch-Geometric-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![Docker](https://img.shields.io/badge/Docker-Container-blue)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-Database-blue)
![Neo4j](https://img.shields.io/badge/Neo4j-Graph_Database-brightgreen)

---
<p align="center">
  <img src="images/banner.png" alt="Financial Fraud Detection Banner" width="100%">
</p>


## 📌 Project Overview

This project implements an **AI-powered Financial Fraud Detection System** using **Graph Neural Networks (GCN & GAT)**.

Instead of analyzing each transaction independently, the system models customers as nodes in a financial transaction graph, enabling fraud detection by learning relationships between connected customers.

The project includes:

- Synthetic financial transaction generation
- Graph construction using NetworkX
- Feature engineering
- Graph Neural Network training (GCN & GAT)
- FastAPI REST API
- PostgreSQL database integration
- Neo4j graph visualization
- Streamlit interactive dashboard
- Docker containerization

---

# 🏗 System Architecture

```
                Synthetic Data
                      │
                      ▼
          Customer & Transaction Data
                      │
                      ▼
             Feature Engineering
                      │
                      ▼
              NetworkX Graph
                      │
                      ▼
          PyTorch Geometric Dataset
                      │
          ┌───────────┴───────────┐
          ▼                       ▼
       GCN Model             GAT Model
          │                       │
          └───────────┬───────────┘
                      ▼
               Fraud Prediction
                      │
          ┌───────────┴────────────┐
          ▼                        ▼
      PostgreSQL              Neo4j Graph
          │                        │
          └───────────┬────────────┘
                      ▼
             FastAPI REST API
                      │
                      ▼
            Streamlit Dashboard
```

---

# 🚀 Features

- Generate synthetic financial datasets
- Build customer transaction graphs
- Graph feature engineering
- Train Graph Convolution Network (GCN)
- Train Graph Attention Network (GAT)
- Fraud prediction API
- Customer lookup
- Transaction lookup
- PostgreSQL integration
- Neo4j visualization
- Interactive Streamlit dashboard
- Docker deployment

---

# 🛠 Technology Stack

| Category | Technology |
|----------|------------|
| Programming | Python |
| ML Framework | PyTorch |
| Graph ML | PyTorch Geometric |
| Graph Library | NetworkX |
| API | FastAPI |
| Dashboard | Streamlit |
| Database | PostgreSQL |
| Graph Database | Neo4j |
| Deployment | Docker |
| Version Control | Git & GitHub |

---

# 📂 Project Structure

```
Financial-Fraud-Detection-GNN
│
├── app
│   ├── api
│   ├── dashboard
│   ├── database
│   ├── data_generator
│   ├── features
│   ├── graph
│   ├── model
│   └── neo4j
│
├── data
├── saved_model
├── tests
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md
```

---

# 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|-------|---------:|----------:|-------:|---------:|
| GCN | 55% | 0.50 | 0.29 | 0.37 |
| **GAT** | **80%** | **0.93** | **0.60** | **0.73** |

The **Graph Attention Network (GAT)** achieved the best performance and was selected for deployment.

---

# ⚙ Installation

## Clone Repository

```bash
git clone https://github.com/touqeer1999/Financial-Fraud-Detection-GNN.git
cd Financial-Fraud-Detection-GNN
```

## Create Virtual Environment

```bash
python -m venv .venv
```

Activate

### Windows

```bash
.venv\Scripts\activate
```

### macOS/Linux

```bash
source .venv/bin/activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# 🐳 Docker

Build and run

```bash
docker compose up --build
```

FastAPI

```
http://localhost:8000/docs
```

Streamlit

```
http://localhost:8501
```

---

# 📡 REST API

| Endpoint | Description |
|-----------|-------------|
| GET / | API Status |
| GET /customer/{id} | Customer Information |
| GET /predict/{id} | Fraud Prediction |
| GET /transactions/{id} | Customer Transactions |

---

# 📷 Dashboard

<p align="center">
  <img src="images/dashboard.png" alt="Financial Fraud Detection Banner" width="100%">
</p>
<p align="center">
  <img src="images/Customer info.png" alt="Financial Fraud Detection Banner" width="100%">
</p>
<p align="center">
  <img src="images/Customer_detction.png" alt="Financial Fraud Detection Banner" width="100%">
</p>
<p align="center">
  <img src="images/swagger.png" alt="Financial Fraud Detection Banner" width="100%">
</p>
<p align="center">
  <img src="images/transaction.png" alt="Financial Fraud Detection Banner" width="100%">
</p>
<p align="center">
  <img src="images/visualisation.png" alt="Financial Fraud Detection Banner" width="100%">
</p>


# 🔮 Future Improvements

- Real-time Fraud Detection
- GraphSAGE implementation
- Explainable AI (SHAP)
- Kafka Streaming
- Cloud Deployment (AWS/Azure)
- User Authentication
- CI/CD Pipeline using GitHub Actions

---

# 👨‍💻 Author

**Touqeer Shariff**

GitHub:

https://github.com/touqeer1999

---

## ⭐ Support

If you found this project useful, please consider giving it a ⭐ on GitHub.