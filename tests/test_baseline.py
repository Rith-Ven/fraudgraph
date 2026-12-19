import numpy as np
import pytest

from app.data.generator import generate_transactions

from app.graph.builder import build_transaction_graph

from app.models.baseline import (
    create_baseline_models,
    extract_graph_features,
)

from app.models.evaluation import (
    evaluate_model,
    find_best_threshold,
)


def test_model_creation():

    models = create_baseline_models()

    assert len(models) == 3


def test_graph_feature_shape():

    df = generate_transactions(n_transactions=100)
    graph = build_transaction_graph(df)

    features = extract_graph_features(graph)

    assert features.shape == (100, 9)


def test_graph_features_are_finite():

    df = generate_transactions(n_transactions=100)
    graph = build_transaction_graph(df)

    features = extract_graph_features(graph)

    assert np.isfinite(features).all()


def test_perfect_predictions():

    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = evaluate_model(labels, probabilities)

    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0


def test_threshold_selection():

    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.2, 0.3, 0.4])

    threshold = find_best_threshold(
        labels,
        probabilities,
    )

    assert threshold == pytest.approx(0.3)