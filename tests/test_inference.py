import numpy as np
import pytest
import torch

from app.data.generator import generate_transactions
from app.graph.builder import build_transaction_graph
from app.models.gnn import FraudGCN
from app.services.inference import FraudInferenceService


@pytest.fixture
def service(tmp_path):

    model = FraudGCN()

    checkpoint = tmp_path / "model.pt"

    torch.save(
        {
            "state_dict": model.state_dict(),
            "in_channels": 9,
            "hidden_channels": 32,
            "dropout": 0.3,
            "mean": torch.zeros(9),
            "std": torch.ones(9),
            "threshold": 0.5,
        },
        checkpoint,
    )

    return FraudInferenceService(str(checkpoint))


@pytest.fixture
def graph():

    df = generate_transactions(n_transactions=100)

    return build_transaction_graph(df)


def test_missing_model():

    with pytest.raises(FileNotFoundError):

        FraudInferenceService("nonexistent.pt")


def test_inference_output_shape(service, graph):

    scores = service.score_graph(graph)

    assert scores.shape == (100,)


def test_inference_score_range(service, graph):

    scores = service.score_graph(graph)

    assert np.isfinite(scores).all()
    assert (scores >= 0).all()
    assert (scores <= 1).all()


def test_deterministic_inference(service, graph):

    first = service.score_graph(graph)
    second = service.score_graph(graph)

    np.testing.assert_allclose(first, second)


def test_binary_classification(service, graph):

    predictions = service.classify_graph(graph)

    assert set(predictions).issubset({0, 1})