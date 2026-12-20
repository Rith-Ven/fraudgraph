import numpy as np
import pytest

from fastapi.testclient import TestClient

from app.main import create_app


class MockInferenceService:

    threshold = 0.5

    def score_graph(self, graph):

        return np.array([
            min(
                0.2 + 0.4 * graph.in_degree(node),
                1.0,
            )
            for node in graph.nodes()
        ])


@pytest.fixture
def client(tmp_path):

    app = create_app(
        db_path=str(tmp_path / "test.db"),
        inference_service=MockInferenceService(),
    )

    with TestClient(app) as test_client:

        yield test_client


@pytest.fixture
def transaction():

    return {
        "transaction_id": "TX001",
        "account_id": "ACC001",
        "merchant_id": "MER001",
        "device_id": "DEV001",
        "amount": 125.50,
        "timestamp": "2026-12-19T12:00:00Z",
    }


def test_health(client):

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_submit_transaction(client, transaction):

    response = client.post(
        "/transactions",
        json=transaction,
    )

    assert response.status_code == 201
    assert "risk_score" in response.json()


def test_invalid_amount(client, transaction):

    transaction["amount"] = -100

    response = client.post(
        "/transactions",
        json=transaction,
    )

    assert response.status_code == 422


def test_duplicate_transaction(client, transaction):

    client.post("/transactions", json=transaction)

    response = client.post(
        "/transactions",
        json=transaction,
    )

    assert response.status_code == 409


def test_transaction_persistence(client, transaction):

    client.post("/transactions", json=transaction)

    response = client.get("/transactions")

    assert len(response.json()) == 1

    assert (
        response.json()[0]["transaction_id"] == "TX001"
    )


def test_historical_graph_context(client, transaction):

    first = client.post(
        "/transactions",
        json=transaction,
    ).json()

    second = client.post(
        "/transactions",
        json={
            **transaction,
            "transaction_id": "TX002",
            "timestamp": "2026-12-19T12:01:00Z",
        },
    ).json()

    assert second["risk_score"] > first["risk_score"]


def test_out_of_order_transaction(client, transaction):

    client.post("/transactions", json=transaction)

    response = client.post(
        "/transactions",
        json={
            **transaction,
            "transaction_id": "TX002",
            "timestamp": "2026-12-19T11:00:00Z",
        },
    )

    assert response.status_code == 409


def test_batch_submission(client, transaction):

    second = {
        **transaction,
        "transaction_id": "TX002",
        "timestamp": "2026-12-19T12:01:00Z",
    }

    response = client.post(
        "/transactions/batch",
        json={
            "transactions": [
                transaction,
                second,
            ]
        },
    )

    assert response.status_code == 201
    assert response.json()["processed"] == 2


def test_summary(client, transaction):

    client.post("/transactions", json=transaction)

    response = client.get("/summary")

    assert response.status_code == 200

    assert (
        response.json()["total_transactions"] == 1
    )