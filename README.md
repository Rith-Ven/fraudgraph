# FraudGraph

An AI-powered financial fraud detection and risk monitoring
platform that leverages Graph Neural Networks (GNNs) to analyze
relationships between financial transactions.

FraudGraph combines graph-based machine learning, temporal
data processing, RESTful APIs, persistent storage, and
interactive network visualization into an end-to-end
financial technology application.

## Dashboard

### Risk Overview

![Risk Overview](docs/screenshots/risk_overview.png)

### Transaction Explorer

![Transaction Explorer](docs/screenshots/transaction_explorer.png)

### Network Investigation

![Network Investigation](docs/screenshots/network_investigation.png)

## Features

- Two-layer Graph Convolutional Network (GCN)
- Temporal transaction graph construction
- Account, device, and merchant relationship modeling
- Bounded historical neighbor aggregation
- Synthetic financial transaction and fraud simulation
- Class-weighted neural network training
- Early stopping and validation-based threshold selection
- Comparison against three traditional ML baselines
- Single and batch transaction ingestion
- SQLite transaction persistence
- Interactive financial risk monitoring dashboard
- Two-hop transaction network investigation
- Docker Compose deployment
- Automated testing and GitHub Actions CI

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.12 |
| Deep Learning | PyTorch, PyTorch Geometric |
| Machine Learning | scikit-learn |
| Graph Processing | NetworkX |
| Backend | FastAPI, Uvicorn, Pydantic |
| Database | SQLite |
| Frontend | Streamlit, Plotly |
| Data Processing | NumPy, pandas |
| Testing | Pytest, HTTPX |
| Infrastructure | Docker, Docker Compose |
| CI | GitHub Actions |

## System Architecture

```mermaid
flowchart TD
    A[Transaction Simulator] --> B[FastAPI Ingestion API]
    B --> C[Input Validation]
    C --> D[Historical Transaction Retrieval]
    D --> E[Temporal Graph Construction]
    E --> F[Graph Feature Extraction]
    F --> G[Trained GCN Inference]
    G --> H[Risk Scoring]
    H --> I[(SQLite Database)]
    I --> B
    B --> J[Streamlit Dashboard]
    J --> K[Network Investigation]
```

## Graph Neural Network

Each transaction is represented as a node. Directed edges
connect earlier transactions to later transactions that
share an account, device, or merchant.

Chronological edges restrict message passing to historical
transaction information.

Each transaction has nine numerical input features, including
transaction-level information and graph-derived statistics.

### Model Architecture

- Input: 9 features
- Graph convolutional layer: 32 hidden features
- ReLU activation
- Dropout: 0.3
- Graph convolutional layer: 32 hidden features
- Skip connections and feature concatenation
- Linear binary classifier
- Sigmoid risk scoring during inference

Trainable parameters: 1,450.

The model uses weighted binary cross-entropy, Adam
optimization, and validation average precision for
early stopping.

## Dataset

FraudGraph uses reproducible synthetic financial transactions,
including simulated coordinated fraud activity.

| Statistic | Value |
|---|---:|
| Total transactions | 9,000 |
| Legitimate transactions | 8,266 |
| Fraudulent transactions | 734 |
| Fraud rate | 8.16% |
| Training transactions | 6,000 |
| Validation transactions | 1,500 |
| Test transactions | 1,500 |
| Total graph edges across splits | 55,494 |

Training, validation, and testing graphs contain independent
account, merchant, and device identifiers to reduce data leakage.

## Model Evaluation

### Held-Out Test Dataset

| Model | Average Precision | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 0.1088 | 0.6171 |
| Random Forest | 0.0822 | 0.5271 |
| Graph Random Forest | 0.0943 | 0.5439 |
| Graph Neural Network | **0.1105** | **0.6322** |

The GNN achieved a 1.51% relative improvement in average
precision over the strongest baseline on the independent
test dataset.

Although the GNN showed stronger improvement during validation,
the test results indicate limited generalization and room
for further model development.

## Performance Benchmarks

### Graph Construction and GNN Inference

| Nodes | Edges | Graph Build | Inference |
|---:|---:|---:|---:|
| 1,000 | 5,753 | 18.87 ms | 8.33 ms |
| 6,000 | 37,298 | 100.12 ms | 47.71 ms |
| 10,000 | 62,537 | 170.02 ms | 81.11 ms |

Inference measurements include graph feature preparation,
normalization, and neural network execution.

### Transaction Processing

| Batch Size | Transactions/sec | Avg. Request Latency |
|---:|---:|---:|
| 1 | 148.77 | 6.72 ms |
| 100 | 12,413.01 | 8.05 ms |
| 500 | 31,334.86 | 15.95 ms |

Batch processing achieved a **210.63x throughput improvement**
over individual transaction processing in a controlled
500-transaction experiment.

Benchmarks were executed locally on a CPU using independent
temporary SQLite databases and FastAPI's in-process TestClient.
These measurements do not represent production network throughput.

## Project Structure

```text
fraudgraph/
├── app/
│   ├── api/
│   │   └── schemas.py
│   ├── data/
│   │   └── generator.py
│   ├── graph/
│   │   └── builder.py
│   ├── models/
│   │   ├── baseline.py
│   │   ├── evaluation.py
│   │   └── gnn.py
│   ├── services/
│   │   └── inference.py
│   ├── database.py
│   └── main.py
├── scripts/
│   ├── generate_data.py
│   ├── build_graph.py
│   ├── train_baseline.py
│   ├── train_gnn.py
│   ├── evaluate_models.py
│   ├── replay_transactions.py
│   └── benchmark.py
├── tests/
├── .github/workflows/
│   └── ci.yml
├── dashboard.py
├── Dockerfile
├── compose.yaml
├── requirements.txt
└── README.md
```

## Installation

Python 3.12 is recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Linux systems without a supported GPU, install the
CPU-compatible PyTorch build before the remaining dependencies:

```bash
python -m pip install torch==2.9.1 \
  --index-url https://download.pytorch.org/whl/cpu

python -m pip install -r requirements.txt
```

### Generate Data and Train Models

```bash
python -m scripts.generate_data
python -m scripts.build_graph
python -m scripts.train_baseline
python -m scripts.train_gnn
python -m scripts.evaluate_models
```

Generated datasets and trained model artifacts are excluded
from version control and can be recreated using these scripts.

### Run Locally

Start the API:

```bash
uvicorn app.main:app --reload
```

In another terminal, start the dashboard:

```bash
python -m streamlit run dashboard.py
```

API documentation: http://localhost:8000/docs

Dashboard: http://localhost:8501

### Run with Docker

Generate and train the models before starting Docker.
The trained GNN checkpoint is mounted into the API container.

```bash
docker compose build api
docker compose up -d
```

Stop the containers:

```bash
docker compose down
```

### Replay Transactions

```bash
python -m scripts.replay_transactions \
  --transactions 500 \
  --batch-size 100 \
  --delay 0.2
```

### Run Benchmarks

```bash
python -m scripts.benchmark
```

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health |
| POST | /transactions | Score one transaction |
| POST | /transactions/batch | Score a transaction batch |
| GET | /transactions | Retrieve transaction history |
| GET | /summary | Risk monitoring statistics |

## Testing

```bash
python -m pytest tests/ -v
```

The project includes 40 automated tests covering:

- Synthetic data generation
- Graph construction and chronological edge validation
- Bounded graph neighborhood size
- Prevention of label leakage
- Baseline model evaluation
- GNN forward passes and backpropagation
- Deterministic inference
- Temporal prediction consistency
- API input validation
- Duplicate transaction prevention
- Transaction persistence
- Batch ingestion
- Historical graph context

GitHub Actions automatically executes the test suite on
pushes and pull requests.

## Limitations and Future Improvements

- Train and evaluate using real-world labeled financial datasets.
- Improve precision and reduce false positives.
- Develop calibrated fraud probability estimates.
- Implement incremental graph updates for larger histories.
- Explore heterogeneous and relation-aware GNN architectures.
- Integrate asynchronous message queues.
- Add authentication, authorization, and audit logging.

FraudGraph is an educational research and software engineering
project. It is not intended for production banking decisions.